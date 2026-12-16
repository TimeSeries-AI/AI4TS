"""Time-Series.AI account CLI tests against a loopback device server."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from json import dumps, loads
from threading import Thread

import pytest
import requests
import tomlkit
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.home_config import set_account_token

TOKEN = "test-account-token"
EMAIL = "account@example.test"
USER_CODE = "ABCD-EFGH"
VERIFY = "https://dashboard.example.test/device"
GRANT = {
    "device_code": "test-device-code",
    "user_code": USER_CODE,
    "verification_uri": VERIFY,
    "verification_uri_complete": f"{VERIFY}?user_code={USER_CODE}",
    "expires_in": 600,
    "interval": 5,
}
POLL = {
    "client_id": "ai4ts",
    "device_code": GRANT["device_code"],
    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
}


def run(*args):
    return CliRunner().invoke(cli, args)


@pytest.fixture(autouse=True)
def shared_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for name in ("TIMESERIES_AI_HOME", "AI4TS_HOME", "TIMESERIESAI_API_KEY", "TIMESERIESAI_ACCOUNT_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / ".timeseries_ai"


@pytest.fixture
def clock(monkeypatch):
    delays = []
    monkeypatch.setattr("ai4ts.client.sleep", delays.append)
    monkeypatch.setattr("ai4ts.client.monotonic", lambda: sum(delays, 0.0))
    return delays


@pytest.fixture(params=("stub", "loopback"))
def account_api(monkeypatch, request):
    polls, seen, grant = deque(), [], dict(GRANT)

    def reply(method, path, body, auth):
        seen.append((method, path, body, auth))
        if path == "/v1/device/code":
            return 200, grant
        if path == "/v1/device/token":
            if not polls:
                return 200, {"access_token": TOKEN, "token_type": "Bearer"}
            status, code = 400, polls.popleft()
        elif method == "DELETE" and path == "/v1/tokens/current" and auth == f"Bearer {TOKEN}":
            return 204, None
        elif path == "/v1/me" and auth == f"Bearer {TOKEN}":
            return 200, {"email": EMAIL, "mfa_enabled": True, "display_name": None, "updates_opt_in": False}
        else:
            status, code = 401, "invalid_api_token"
        return status, {"error": {"code": code, "message": "Fake message", "fix": None}}

    if request.param == "stub":
        base_url = "http://127.0.0.1:8080"
        monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", base_url)

        def respond(method, url, *, json, headers, timeout, allow_redirects, **kwargs):
            assert url.startswith(base_url) and timeout > 0 and allow_redirects is False
            status, payload = reply(method, url[len(base_url) :], json, (headers or {}).get("Authorization"))
            response = requests.Response()
            response.status_code = status
            response._content = b"" if payload is None else dumps(payload).encode("utf-8")
            response._content_consumed = True
            return response

        monkeypatch.setattr(requests, "request", respond)
        yield base_url, grant, polls, seen
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status, payload = reply(
                self.command, self.path, loads(body) if body else None, self.headers.get("Authorization")
            )
            self.send_response(status)
            if payload is None:
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(dumps(payload).encode("utf-8"))

        do_GET = do_POST = do_DELETE = respond

    try:
        server = HTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError as error:
        pytest.skip(f"Loopback bind unavailable: {error}")
    with server:
        base_url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", base_url)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            yield base_url, grant, polls, seen
        finally:
            server.shutdown()
            worker.join(timeout=5)


@pytest.mark.parametrize("open_browser", [True, False])
def test_login_pending_slow_down_and_whoami(account_api, clock, shared_home, monkeypatch, open_browser):
    base_url, _, polls, seen = account_api
    polls.extend(["authorization_pending", "slow_down", "authorization_pending"])
    opened = []

    def failed_open(url):
        opened.append(url)
        raise RuntimeError("browser unavailable")

    monkeypatch.setattr("ai4ts.cli.account.webbrowser.open", failed_open)
    assert run("config", "set", "api_key", "test-model-key").exit_code == 0
    result = run("login", *([] if open_browser else ["--no-browser"]))
    assert result.exit_code == 0, result.output
    assert VERIFY in result.output and USER_CODE in result.output
    assert TOKEN not in result.output and GRANT["device_code"] not in result.output
    assert opened == ([GRANT["verification_uri_complete"]] if open_browser else [])
    assert clock == [5, 5, 10, 10]
    assert (
        seen
        == [("POST", "/v1/device/code", {"client_id": "ai4ts"}, None)] + [("POST", "/v1/device/token", POLL, None)] * 4
    )

    result = run("whoami")
    assert result.exit_code == 0 and EMAIL in result.output and "enabled" in result.output
    result = run("whoami", "--json")
    assert result.exit_code == 0 and not result.stderr
    response = loads(result.stdout)
    assert response["schema"] == "tsa-cli/1" and response["status"] == "ok"
    # The machine response carries the MFA state only: the email identifies the user (round 8b privacy).
    assert response["data"] == {"mfa_enabled": True} and EMAIL not in result.stdout
    assert seen[-2:] == [("GET", "/v1/me", None, f"Bearer {TOKEN}")] * 2

    monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", "http://localhost")
    result = run("whoami")
    assert result.exit_code == 1 and "ai4ts-cli login" in result.output
    assert len(seen) == 7
    for _ in range(2):
        result = run("logout")
        assert result.exit_code == 0 and TOKEN not in result.output
    # Logout revokes at the API that issued the token, once; the second logout has nothing to revoke.
    assert seen[7:] == [("DELETE", "/v1/tokens/current", None, f"Bearer {TOKEN}")]
    assert dict(tomlkit.parse((shared_home / "credentials").read_text())) == {"api_key": "test-model-key"}
    monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", base_url)
    assert "ai4ts-cli login" in run("whoami").output
    assert len(seen) == 8


def test_logout_revokes_the_token_on_the_server(account_api, clock, shared_home):
    _, _, _, seen = account_api
    assert run("login", "--no-browser").exit_code == 0
    result = run("logout")
    assert result.exit_code == 0 and "revoked" in result.output and TOKEN not in result.output
    assert seen[-1] == ("DELETE", "/v1/tokens/current", None, f"Bearer {TOKEN}")
    assert "ai4ts-cli login" in run("whoami").output


def test_logout_still_signs_out_locally_when_the_server_is_unreachable(account_api, clock, shared_home, monkeypatch):
    assert run("login", "--no-browser").exit_code == 0

    def unreachable(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "request", unreachable)
    result = run("logout")
    assert result.exit_code == 0 and "could not be reached" in result.output
    assert "account_token" not in (shared_home / "credentials").read_text()


@pytest.mark.parametrize(("code", "reason"), [("expired_token", "expired"), ("access_denied", "denied")])
def test_login_stops_on_terminal_poll_error(account_api, clock, shared_home, code, reason):
    _, _, polls, seen = account_api
    polls.append(code)
    result = run("login", "--no-browser")
    assert result.exit_code == 1 and reason in result.output and "ai4ts-cli login" in result.output
    assert clock == [5] and len(seen) == 2
    assert not (shared_home / "credentials").exists()


def test_login_respects_grant_lifetime(account_api, clock):
    _, grant, polls, seen = account_api
    grant["expires_in"] = 8
    polls.append("authorization_pending")
    result = run("login", "--no-browser")
    assert result.exit_code == 1 and "expired" in result.output
    assert clock == [5, 3] and len(seen) == 2


@pytest.mark.parametrize("account_api", ["stub"], indirect=True)
@pytest.mark.parametrize("field,value", [("interval", 0), ("expires_in", 10**350), ("verification_uri", "file:///tmp")])
def test_login_rejects_invalid_grant_before_showing_code(account_api, clock, field, value):
    _, grant, _, seen = account_api
    grant[field] = value
    result = run("login", "--no-browser")
    assert result.exit_code == 1 and "invalid device grant" in result.output
    assert "ai4ts-cli login" in result.output and USER_CODE not in result.output
    assert not clock and len(seen) == 1


def test_login_interrupt_keeps_previous_token(account_api, shared_home, monkeypatch):
    base_url, _, _, seen = account_api
    set_account_token("previous-token", base_url)
    credentials = shared_home / "credentials"
    original = credentials.read_bytes()

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr("ai4ts.client.sleep", interrupt)
    result = run("login", "--no-browser")
    assert result.exit_code == 130 and "cancelled" in result.output.lower()
    assert "Traceback" not in result.output and len(seen) == 1
    assert credentials.read_bytes() == original


def test_whoami_json_bad_token(account_api):
    base_url, _, _, seen = account_api
    set_account_token("bad-token", base_url)
    result = run("whoami", "--json")
    assert result.exit_code == 1 and not result.stderr
    record = loads(result.stdout)
    assert record["schema"] == "tsa-cli/1" and record["status"] == "error"
    assert record["diagnostics"][0]["category"] == "ENVIRONMENT"
    assert "ai4ts-cli login" in record["diagnostics"][0]["message"] and "bad-token" not in result.output
    assert seen == [("GET", "/v1/me", None, "Bearer bad-token")]
    human = run("whoami")
    assert human.exit_code == 1 and "ai4ts-cli login" in human.output and "bad-token" not in human.output


@pytest.mark.parametrize(
    ("error_type", "reason"), [(requests.Timeout, "timed out"), (requests.ConnectionError, "reach")]
)
def test_network_errors_are_actionable_and_redacted(monkeypatch, error_type, reason):
    def fail(*args, **kwargs):
        raise error_type("do-not-echo")

    monkeypatch.setattr(requests, "request", fail)
    result = run("login", "--no-browser")
    assert result.exit_code == 1 and reason in result.output and "ai4ts-cli login" in result.output
    assert "do-not-echo" not in result.output and "Traceback" not in result.output
    machine = run("login", "--no-browser", "--json")
    assert machine.exit_code == 1
    assert loads(machine.stdout)["diagnostics"][0]["category"] == "ENVIRONMENT"
    assert "do-not-echo" not in machine.output
