"""Exercise the real service, account, settings and version producers through a loopback transport."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from click.testing import CliRunner

from ai4ts.cli import agent_contract, cli
from ai4ts.tsa_cli_core import load_child

GOLDEN = Path(__file__).with_name("golden")
HOST = "http://127.0.0.1:8127"
# Every credential, identifier, code, address and remote text the fixture hands the producers. It must never appear in
# a response, a captured stream or a log.
PRIVATE = "private-7f3a9c"
CASES = {
    "learn": ("service learn", "ok", "input.csv --output out"),
    "learn-temporary": ("service learn", "ok", "input.csv"),
    "learn-parent": ("service learn", "ok", "input.csv --output out/../out"),
    "learn-replaced": ("service learn", "ok", "input.csv --output out"),
    "learn-existing": ("service learn", "error", "input.csv --output out"),
    "learn-http-error": ("service learn", "error", "input.csv --output out"),
    "learn-init-media-error": ("service learn", "error", "input.csv --output out"),
    "learn-no-session": ("service learn", "error", "input.csv --output out"),
    "impute": ("service impute", "ok", "input.csv"),
    "impute-no-result": ("service impute", "error", "input.csv"),
    "forecast": ("service forecast", "ok", "input.csv --steps 2"),
    "forecast-http-error": ("service forecast", "error", "input.csv --steps 2"),
    "classify": ("service classify", "ok", "input.csv"),
    "classify-http-error": ("service classify", "error", "input.csv"),
    "detect": ("service detect", "ok", "input.csv"),
    "detect-http-error": ("service detect", "error", "input.csv"),
    "cluster": ("service cluster", "ok", "input.csv --n-clusters 2"),
    "cluster-http-error": ("service cluster", "error", "input.csv --n-clusters 2"),
    "clean": ("service clean", "ok", "input.csv"),
    "clean-http-error": ("service clean", "error", "input.csv"),
    "persist": ("service persist", "ok", "--alias saved"),
    "persist-accepted": ("service persist", "ok", "--alias saved"),
    "persist-http-error": ("service persist", "error", "--alias saved"),
    "restore": ("service restore", "ok", PRIVATE),
    "restore-http-error": ("service restore", "error", PRIVATE),
    "config-set": ("config set", "ok", f"account_base_url {HOST}"),
    "config-set-invalid": ("config set", "error", f"account_base_url ftp://{PRIVATE}.invalid"),
    "config-set-key": ("config set-key", "ok", PRIVATE),
    "config-set-key-locked": ("config set-key", "error", PRIVATE),
    "config-set-url": ("config set-url", "ok", HOST),
    "config-set-url-locked": ("config set-url", "error", HOST),
    "config-show": ("config show", "ok", ""),
    "config-show-defaults": ("config show", "ok", ""),
    "config-show-malformed": ("config show", "error", ""),
    "login": ("login", "ok", "--no-browser"),
    "login-no-terminal": ("login", "error", "--no-browser"),
    "login-rate-limited": ("login", "error", "--no-browser"),
    "logout": ("logout", "ok", ""),
    "logout-unauthorized": ("logout", "ok", ""),
    "logout-unconfirmed": ("logout", "ok", ""),
    "logout-signed-out": ("logout", "ok", ""),
    "logout-malformed": ("logout", "ok", ""),
    "logout-locked": ("logout", "error", ""),
    "whoami": ("whoami", "ok", ""),
    "whoami-bad-profile": ("whoami", "error", ""),
    "version": ("version", "ok", ""),
}
GOLDEN_CASES = {
    "learn",
    "learn-http-error",
    "detect",
    "persist-accepted",
    "config-show",
    "config-set-invalid",
    "login-no-terminal",
    "logout-unconfirmed",
    "whoami",
    "version",
}
TRANSPORTS = ("in-process", "subprocess", "compact")
EXPECTED = {
    "learn": {"operation": "learn", "http_status": 200},
    "learn-temporary": {"operation": "learn", "http_status": 200},
    "learn-parent": {"operation": "learn", "http_status": 200},
    "learn-replaced": {"operation": "learn", "http_status": 200},
    "impute": {"operation": "impute", "result_kind": "object"},
    "forecast": {"operation": "forecast", "result_kind": "array"},
    "classify": {"operation": "classify", "result_kind": "scalar"},
    "detect": {"operation": "detect", "result_kind": "table"},
    "cluster": {"operation": "cluster", "result_kind": "object"},
    "clean": {"operation": "clean", "result_kind": "object"},
    "persist": {"operation": "persist", "http_status": 200},
    "persist-accepted": {"operation": "persist", "http_status": 202},
    "restore": {"operation": "restore", "http_status": 200},
    "config-set": {"setting": "account_base_url", "saved": True},
    "config-set-key": {"setting": "api_key", "saved": True},
    "config-set-url": {"setting": "base_url", "saved": True},
    "config-show": {"api_key_configured": True, "default_service_url": False, "default_account_url": False},
    "config-show-defaults": {"api_key_configured": False, "default_service_url": True, "default_account_url": True},
    "login": {"signed_in": True},
    "logout": {"signed_out": True, "revocation": "acknowledged"},
    "logout-unauthorized": {"signed_out": True, "revocation": "unauthorized"},
    "logout-unconfirmed": {"signed_out": True, "revocation": "unconfirmed"},
    "logout-signed-out": {"signed_out": True, "revocation": "not_attempted"},
    "logout-malformed": {"signed_out": True, "revocation": "not_attempted"},
    "whoami": {"mfa_enabled": True},
}
WARNINGS = {"learn-replaced": "STATE", "logout-unconfirmed": "ENVIRONMENT", "logout-malformed": "STATE"}
# Logs each case lists: (name, access, base).
LOGS = {
    "learn": [("training.log", "written", "cwd")],
    "learn-temporary": [("training.log", "written", "absolute")],
    "learn-parent": [("training.log", "written", "absolute")],
    "learn-http-error": [("training.log", "left", "cwd")],
    "learn-init-media-error": [("training.log", "left", "cwd")],
    "learn-no-session": [("training.log", "left", "cwd")],
    "clean": [("service.log", "written", "absolute")],
}
STATE = {"requests": []}


class _Terminal(io.StringIO):
    def close(self):
        """The user's terminal stays open for the test to read."""


def _install(case, patch):
    """Route every request of CASE to the loopback fixture; PATCH is a pytest MonkeyPatch."""
    import pandas as pd
    import requests

    from ai4ts import client
    from ai4ts.cli import account, service_payloads

    STATE["requests"] = []
    terminal = None if case == "login-no-terminal" else _Terminal()
    STATE["terminal"] = terminal
    patch.setattr(account, "_private_channel", lambda: terminal)
    patch.setattr(client, "sleep", lambda _: None)

    if case == "learn-replaced":
        # Windows permits replacement after close, before the CLI checks the file identity.
        present = service_payloads.present

        def replace_then_present(response):
            Path("out/training.log").rename("out/original.log")
            Path("out/training.log").write_bytes(b"replacement\n")
            return present(response)

        patch.setattr(service_payloads, "present", replace_then_present)

    def send(_session, request, **_kwargs):
        url = urlsplit(request.url)
        assert f"{url.scheme}://{url.netloc}" == HOST, "only the loopback fixture is reachable"
        route = url.path
        STATE["requests"].append(route)
        response = requests.Response()
        response.status_code, response.url = 200, request.url
        body = {}
        if route == "/v1/device/code":
            response.status_code = 429 if case == "login-rate-limited" else 200
            body = {
                "interval": 1,
                "expires_in": 30,
                "device_code": PRIVATE,
                "user_code": PRIVATE,
                "verification_uri": HOST,
            }
        elif route == "/v1/device/token":
            body = {"access_token": PRIVATE, "token_type": "Bearer"}
        elif route == "/v1/me":
            body = {"email": f"{PRIVATE}@example.invalid", "mfa_enabled": 1 if case == "whoami-bad-profile" else True}
        elif route == "/v1/tokens/current":
            response.status_code = {"logout-unauthorized": 401, "logout-unconfirmed": 503}.get(case, 204)
        else:
            leaf = route.rsplit("/", 1)[-1]
            content = b""
            if leaf == "init_chat":
                if case == "learn-init-media-error":
                    response.status_code = 415
                session = {} if case == "learn-no-session" else {"chat_session_id": PRIVATE, "max_file_size_in_mb": 1}
                content = f"JSON:{json.dumps(session)}\n".encode()
            else:
                response.status_code = {"learn-http-error": 415, "detect-http-error": 401, "persist-accepted": 202}.get(
                    case, 503 if case.endswith("-http-error") else 200
                )
                result = {
                    "forecast": [1.0, 2.0],
                    "classify": 1,
                    "cluster": {},
                }.get(case, {"values": [PRIVATE]})
                if leaf in ("learn", "clean"):
                    content += f"TEXT:{PRIVATE} progress\n".encode()  # remote text, never published
                if case != "impute-no-result" and response.status_code == 200:
                    content += f"JSON:{json.dumps(result)}\n".encode()
                if case == "persist-accepted":
                    content = json.dumps(
                        {"session_id": PRIVATE, "msg": "queued"}
                    ).encode()  # a 2xx body the client logs
                if case == "detect":
                    content = pd.DataFrame({"flag": [0, 1]}).to_parquet()
                    response.headers["Content-Type"] = "application/octet-stream"
            response._content, response._content_consumed = content, True
            return response
        response._content, response._content_consumed = json.dumps(body).encode(), True
        return response

    patch.setattr(requests.Session, "send", send)


def _setup(case, tmp_path, monkeypatch):
    from ai4ts import home_config

    command, _, options = CASES[case]
    for name in ("TIMESERIESAI_API_KEY", "TIMESERIESAI_BASE_URL", "TIMESERIESAI_ACCOUNT_BASE_URL", "AI4TS_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("TIMESERIESAI_HOME", str(tmp_path / "shared"))
    if case != "config-show-defaults":
        monkeypatch.setenv("TIMESERIESAI_BASE_URL", HOST)
        monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", HOST)
    if command.startswith("service ") or case == "config-show":
        monkeypatch.setenv("TIMESERIESAI_API_KEY", PRIVATE)
    shared = tmp_path / "shared"
    shared.mkdir()
    Path("input.csv").write_text("value\n1\n2\n")
    if "--output out" in options:
        Path("out").mkdir()
    if case == "learn-existing":
        Path("out/training.log").write_text("an earlier run\n")
    if command in ("logout", "whoami") and case not in ("logout-signed-out", "logout-malformed"):
        home_config.set_account_token(PRIVATE, HOST)
    if case == "logout-malformed":
        (shared / "credentials").write_text(f'account_token = 5\naccount_token_base_url = "{HOST}"\n')
        (shared / "credentials").chmod(0o600)
    if case == "config-show-malformed":
        monkeypatch.delenv("TIMESERIESAI_BASE_URL")
        (shared / "config.toml").write_text("]")
    if case in ("config-set-key-locked", "config-set-url-locked", "logout-locked"):
        (shared / ".settings.lock").unlink(missing_ok=True)  # a lock that cannot be taken: removal fails
        (shared / ".settings.lock").mkdir()
    args = command.split()
    if command.startswith("service ") and command not in ("service learn", "service restore"):
        args[1:1] = ["--session-id", PRIVATE]
    return [*args, *options.split(), "--json"]


def _invoke(case, transport, tmp_path, monkeypatch):
    status = CASES[case][1]
    args = _setup(case, tmp_path, monkeypatch)
    if transport == "subprocess":
        script = (
            "import pytest; from test_service_payloads import _install; "
            f"_install({case!r}, pytest.MonkeyPatch()); from ai4ts.cli import cli; cli.main()"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, *args],
            check=False,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(GOLDEN.parent), *sys.path])},
            timeout=300,
        )
        stdout, stderr, code = result.stdout, result.stderr, result.returncode
    else:
        _install(case, monkeypatch)
        if transport == "compact":
            monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
        result = CliRunner().invoke(cli, args)
        stdout, stderr, code = result.stdout_bytes, result.stderr_bytes, result.exit_code
    assert PRIVATE.encode() not in stdout and PRIVATE.encode() not in stderr  # nothing private in any stream
    if transport == "compact":
        assert json.loads(stdout)["complete"] is False and json.loads(stdout)["data"] == {}
    response = load_child(stdout)
    assert (code, response["status"]) == (int(status == "error"), status), response
    assert response["payloads"] == 1
    assert PRIVATE not in json.dumps(response)
    return response


def _verify(case, response, tmp_path, transport):
    command, outcome, _ = CASES[case]
    # Pop only from a local mapping: the golden must compare the entire verified payload.
    data = response["data"].copy()
    logs = data.pop("artifacts", [])
    assert "stage" not in data and "unstable" not in data
    assert [(Path(row["path"]["path"]).name, row["access"], row["path"]["base"]) for row in logs] == LOGS.get(case, [])
    for row in logs:
        path = Path(row["path"]["path"])
        assert row["role"] == "worker_log" and row["exists"] and not row["usable"] and "sha256" not in row
        assert PRIVATE not in path.read_text()  # fixed progress events, never the remote text
        if case == "learn-parent":
            assert row["path"]["path"] == os.path.abspath("out/training.log")
    if outcome == "error":
        assert data == {}
    else:
        expected = dict(EXPECTED.get(case, {}))
        if command == "config show":
            assert data.pop("home") == {"path": str(tmp_path / "shared"), "base": "absolute"}
            assert data.pop("ai4ts_home") == {"path": str(tmp_path / "shared" / "ai4ts"), "base": "absolute"}
        if command == "version":
            from ai4ts.version import __version__

            expected = {"version": __version__}
        assert data == expected
    warnings = [item["category"] for item in response["diagnostics"] if item["severity"] == "warning"]
    assert warnings == ([WARNINGS[case]] if case in WARNINGS else [])
    errors = [item for item in response["diagnostics"] if item["severity"] == "error"]
    assert len(errors) == (outcome == "error")
    if case in ("learn-http-error", "learn-init-media-error"):
        from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

        kind = "file" if case == "learn-http-error" else "other"
        assert_produced(
            response, REGISTRY, "SERVICE_MEDIA_UNSUPPORTED", kind, details={"request_kind": kind, "http_status": 415}
        )
        assert not response["next_steps"] and "fix_commands" not in errors[0]
        assert ("ai4ts-cli data inspect FILE --json" in errors[0]["fix"]) == (kind == "file")
        assert errors[0]["requires_approval"] is True
        if transport != "subprocess":
            assert len(STATE["requests"]) == (2 if kind == "file" else 1)
    if case == "learn-existing":
        assert Path("out/training.log").read_text() == "an earlier run\n"  # never attributed, never changed
    if case == "login" and transport != "subprocess":
        assert PRIVATE in STATE["terminal"].getvalue()  # the code went to the user's terminal only
    if case == "login-no-terminal" and transport != "subprocess":
        assert STATE["requests"] == []  # refused before any grant was requested
        assert errors[0]["fix"].startswith("Run ai4ts-cli login without --json")
    if case == "logout-unconfirmed":
        assert response["diagnostics"][0]["fix"] == "Revoke the token at https://dash.time-series.ai/account."


def _normalize(response):
    response = json.loads(json.dumps(response).replace(os.getcwd(), "<cwd>"))
    for row in response["data"].get("artifacts", []):
        if row["path"]["base"] == "absolute":
            row["path"]["path"] = "<temporary>/" + Path(row["path"]["path"]).name
    for key in ("home", "ai4ts_home"):
        if key in response["data"]:
            response["data"][key]["path"] = "<home>"
    if "version" in response["data"]:
        response["data"]["version"] = "<package>"
    return response


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_service_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    with witness(case, transport):
        response = _invoke(case, transport, tmp_path, monkeypatch)
    _verify(case, response, tmp_path, transport)
    if case in GOLDEN_CASES:
        golden = GOLDEN / f"service-{case}.json"
        normalized = _normalize(response)
        if os.environ.get("AI4TS_WRITE_GOLDEN") and transport == "in-process":
            golden.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n")
        from golden_index import assert_golden

        assert_golden(golden, normalized)


@pytest.mark.parametrize(
    "args",
    [
        ["config", "set", PRIVATE, "value"],  # an invalid choice echoed by Click: the message is replaced
        ["service", PRIVATE],  # a group's unknown command, echoed by Click
        ["config", PRIVATE],
        ["service", "forecast", "input.csv", "--steps", PRIVATE],
        ["login", "--unknown-option"],
        ["version", "--help"],
    ],
)
def test_controls_are_unmarked_and_private(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    Path("input.csv").write_text("value\n1\n")
    result = CliRunner().invoke(cli, [*args, "--json"])
    response = load_child(result.stdout)
    assert "payloads" not in response and PRIVATE not in result.stdout
    assert result.exit_code == (0 if "--help" in args else 2)
