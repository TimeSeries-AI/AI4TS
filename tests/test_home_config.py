"""Shared home and account configuration tests."""

import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import tomlkit
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.cli.config_utils import load_config
from ai4ts.client import TimeSeriesAI
from ai4ts.home_config import get_account_base_url, get_account_token, set_account_token, set_api_key


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))
    for name in (
        "XDG_STATE_HOME",
        "TIMESERIESAI_HOME",
        "AI4TS_HOME",
        "TIMESERIESAI_API_KEY",
        "TIMESERIESAI_BASE_URL",
        "TIMESERIESAI_ACCOUNT_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return path


def run_config(*args):
    result = CliRunner().invoke(cli, ["config", *args])
    assert result.exit_code == 0, result.output
    return result.output


def test_read_empty_home(home):
    assert not load_config()
    with pytest.raises(ValueError, match="API key"):
        TimeSeriesAI()
    client = TimeSeriesAI("argument-key")
    with client.http_session:
        assert client.base_url == "https://dash.time-series.ai"
    show = run_config("show")
    assert str(home / ".timeseries_ai" / "config.toml") in show
    assert str(home / ".timeseries_ai" / "credentials") in show
    assert str(home / ".timeseries_ai" / "ai4ts" / "config.toml") in show
    assert not list(home.iterdir())


def test_overrides_and_resolution(home, tmp_path, monkeypatch):
    shared, product = tmp_path / "shared", tmp_path / "product"
    monkeypatch.setenv("TIMESERIESAI_HOME", str(shared))
    monkeypatch.setenv("AI4TS_HOME", str(product))
    assert "file-key-123456" not in run_config("set", "api_key", "file-key-123456")
    assert not (shared / "config.toml").exists()
    assert tomlkit.parse((shared / "credentials").read_text())["api_key"] == "file-key-123456"
    if os.name == "posix":
        assert stat.S_IMODE((shared / "credentials").stat().st_mode) == 0o600
    config = shared / "config.toml"
    config.write_text('# Shared settings\naccount = "account-name"\n')
    run_config("set", "base_url", "https://file.example/path/")
    assert config.read_text().startswith('# Shared settings\naccount = "account-name"\n')
    assert "api_key" not in load_config()
    saved = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in (config, shared / "credentials")}

    for env_key, env_url in [(None, None), ("environment-key", "https://env.example/")]:
        if env_key:
            monkeypatch.setenv("TIMESERIESAI_API_KEY", env_key)
            monkeypatch.setenv("TIMESERIESAI_BASE_URL", env_url)
        client = TimeSeriesAI()
        with client.http_session:
            assert client.api_key == (env_key or "file-key-123456")
            assert client.base_url == (env_url or "https://file.example/path/").rstrip("/")
        shown = run_config("show")
        assert client.base_url in shown
        assert client.api_key not in shown
        for path in (config, shared / "credentials", product / "config.toml"):
            assert str(path) in shown
    client = TimeSeriesAI("argument-key", base_url="https://argument.example/")
    with client.http_session:
        assert client.api_key == "argument-key"
        assert client.base_url == "https://argument.example"
    for path, original in saved.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == original
    assert not list(home.iterdir())
    assert not product.exists()


@pytest.mark.parametrize(("setting", "name"), [("api_key", "credentials"), ("base_url", "config.toml")])
def test_atomic_updates(home, monkeypatch, setting, name):
    run_config("set", setting, "first")
    target = home / ".timeseries_ai" / name
    replace = os.replace
    attempts = []

    def observe(source, destination):
        source = Path(source)
        assert source != target and source.parent == target.parent
        assert Path(destination) == target
        assert tomlkit.parse(target.read_text())[setting] == "first"
        assert tomlkit.parse(source.read_text())[setting] == "second"
        attempts.append(source)
        if len(attempts) == 1:
            raise OSError("replacement failed")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", observe)
        failure = CliRunner().invoke(cli, ["config", "set", setting, "second"])
        assert failure.exit_code == 1 and "replacement failed" in failure.output
        assert tomlkit.parse(target.read_text())[setting] == "first"
        run_config("set", setting, "second")
    assert len(attempts) == 2 and all(not source.exists() for source in attempts)
    assert tomlkit.parse(target.read_text())[setting] == "second"
    if name == "credentials" and os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.parametrize("symlink", [False, True])
def test_notice_once_on_human_use_only(home, symlink):
    legacy = home / ".ai4ts"
    new_home = home / ".timeseries_ai"
    agentictsa = new_home / "agentictsa"
    agentictsa.mkdir(parents=True)
    sentinel = agentictsa / "owned-by-agentictsa"
    sentinel.touch()
    if symlink:
        legacy.symlink_to(agentictsa, target_is_directory=True)
    else:
        legacy.mkdir()
        (legacy / "config.json").write_text('{"api_key": "old-key"}')
    subprocess.run([sys.executable, "-c", "import ai4ts; import ai4ts.cli; import ai4ts.client"], check=True)
    assert legacy.exists()
    assert not load_config()
    marker = home / ".local/state/ai4ts/retired-home-notified"
    machine = CliRunner().invoke(cli, ["config", "show", "--json"])
    assert machine.exit_code == 0 and "retired" not in machine.stderr and not marker.exists()
    first = CliRunner().invoke(cli, ["--help"])
    assert first.exit_code == 0 and "~/.ai4ts is retired." in first.stderr
    assert ("not its target" in first.stderr) == symlink
    assert "retired" not in run_config("show")
    assert marker.read_bytes() == b""
    if os.name == "posix":
        assert stat.S_IMODE(marker.stat().st_mode) == 0o600
        assert stat.S_IMODE(marker.parent.stat().st_mode) == 0o700
    assert legacy.is_symlink() == symlink
    if not symlink:
        assert (legacy / "config.json").read_text() == '{"api_key": "old-key"}'
    assert sentinel.is_file()
    assert list(new_home.iterdir()) == [agentictsa]


def test_invalid_config_is_unchanged(home):
    config = home / ".timeseries_ai" / "config.toml"
    config.parent.mkdir()
    config.write_text("[broken")
    for args in (["show"], ["set", "base_url", "https://new.example"]):
        result = CliRunner().invoke(cli, ["config", *args])
        assert result.exit_code == 1 and str(config) in result.output
        assert config.read_text() == "[broken"


def test_account_url_resolution(home, monkeypatch):
    assert get_account_base_url() == "https://api.time-series.ai"
    run_config("set", "base_url", "https://model.example")
    run_config("set", "account_base_url", "https://account.example/endpoint/")
    assert get_account_base_url() == "https://account.example/endpoint"
    for url in ("http://localhost:8080", "http://127.0.0.1:8010"):
        monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", url)
        assert get_account_base_url() == url
        assert url in run_config("show")
    client = TimeSeriesAI("test-model-key")
    with client.http_session:
        assert client.base_url == "https://model.example"


@pytest.mark.parametrize(
    "url",
    [
        "http://account.example",
        "http://localhost.example",
        "http://127.0.0.2",
        "http://[::1]",
        "http://localhost@elsewhere.example",
        "https://user:password@account.example",
        "https://account.example?x=1",
        "https://account.example/#fragment",
        "https://account.example:99999",
        "https://account.example\\other.example",
        "https://account.example\t",
        "https:///missing-host",
        "ftp://localhost",
    ],
)
def test_reject_invalid_account_url(home, monkeypatch, url):
    result = CliRunner().invoke(cli, ["config", "set", "account_base_url", url])
    assert result.exit_code == 1
    assert "HTTPS" in result.output and "ai4ts-cli config set account_base_url" in result.output
    assert not (home / ".timeseries_ai" / "config.toml").exists()
    monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", url)
    with pytest.raises(ValueError, match="HTTPS"):
        get_account_base_url()


def test_account_credential_updates_are_private_and_atomic(home, monkeypatch):
    path = home / ".timeseries_ai" / "credentials"
    set_account_token(None)
    assert not path.parent.exists()
    run_config("set", "api_key", "test-model-key")
    path.write_text(path.read_text() + 'other_client = "test-value"\n')
    original = path.read_bytes()
    origin = "https://api.time-series.ai"

    def observe(source, destination):
        assert path.read_bytes() == original
        assert Path(source).parent == path.parent and Path(destination) == path
        assert tomlkit.parse(Path(source).read_text())["account_token"] == "test-account-token"
        if os.name == "posix":
            assert stat.S_IMODE(Path(source).stat().st_mode) == 0o600
        raise OSError("replacement failed")

    def unexpected_chmod(*args):
        pytest.fail("The credentials file must be created with mode 0600.")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", observe)
        patch.setattr(os, "fchmod", unexpected_chmod, raising=False)
        with pytest.raises(OSError, match="replacement failed"):
            set_account_token("test-account-token", origin)
    assert path.read_bytes() == original
    assert not list(path.parent.glob("tmp*"))
    set_account_token("test-account-token", origin)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    run_config("set", "api_key", "updated-model-key")
    assert get_account_token(origin) == "test-account-token"
    with pytest.raises(ValueError, match="ai4ts-cli login"):
        get_account_token("http://localhost")
    set_account_token(None)
    assert get_account_token(origin) is None
    assert dict(tomlkit.parse(path.read_text())) == {"api_key": "updated-model-key", "other_client": "test-value"}


def test_concurrent_model_key_and_account_token_updates(home):
    ready = Barrier(2)
    origin = "https://api.time-series.ai"

    def update(setter, *values):
        ready.wait(timeout=5)
        setter(*values)

    with ThreadPoolExecutor(max_workers=2) as pool:
        model = pool.submit(update, set_api_key, "test-model-key")
        account = pool.submit(update, set_account_token, "test-account-token", origin)
        model.result()
        account.result()
    path = home / ".timeseries_ai" / "credentials"
    assert tomlkit.parse(path.read_text())["api_key"] == "test-model-key"
    assert get_account_token(origin) == "test-account-token"


def test_client_preserves_dangling_legacy_link(home, monkeypatch):
    legacy = home / ".ai4ts"
    legacy.symlink_to(home / "missing", target_is_directory=True)
    shared = home / "account"
    monkeypatch.setenv("TIMESERIESAI_HOME", str(shared))
    client = TimeSeriesAI("argument-key", base_url="https://argument.example")
    client.http_session.close()
    assert legacy.is_symlink()
    assert list(home.iterdir()) == [legacy]
    assert "not its target" in run_config("show")
    assert legacy.is_symlink() and not legacy.exists()


def test_missing_retired_entry_under_another_home_spelling(home, monkeypatch):
    from ai4ts.home_config import _avoids_retired_home

    alias = home.parent / "alias"
    alias.mkdir()
    original = Path.samefile
    monkeypatch.setattr(Path, "samefile", lambda self, other: original(home if self == alias else self, other))
    assert not _avoids_retired_home(alias / ".ai4ts" / "new")


def test_notice_fallback_never_opens_a_dangling_marker(home, monkeypatch):
    from ai4ts.cli.lifecycle import _claim_notice

    marker = home / ".local/state/ai4ts/retired-home-notified"
    marker.parent.mkdir(parents=True)
    marker.symlink_to(home / "absent")
    monkeypatch.setattr(os, "supports_dir_fd", set())
    monkeypatch.setattr(os, "open", lambda *args: pytest.fail("opened a dangling marker"))
    assert not _claim_notice()


def test_legacy_overlap_is_rejected(home, monkeypatch):
    legacy = home / ".ai4ts"
    legacy.mkdir()
    config = legacy / "config.toml"
    config.write_text('base_url = "https://file.example"\n')
    monkeypatch.setenv("TIMESERIESAI_HOME", str(legacy))
    result = CliRunner().invoke(cli, ["config", "show"])
    assert result.exit_code == 1 and "TIMESERIESAI_HOME" in result.output
    assert config.is_file()


@pytest.mark.parametrize("entry", ["credentials", "config.toml", ".settings.lock"])
def test_settings_symlink_cannot_reach_the_retired_home(home, entry, monkeypatch):
    import json

    from ai4ts import client

    old = home / ".ai4ts"
    old.mkdir()
    sentinel = old / "private"
    sentinel.write_text('api_key = "private-value"\n')
    shared = home / ".timeseries_ai"
    shared.mkdir()
    (shared / entry).symlink_to(sentinel)
    before = sentinel.read_bytes(), sentinel.stat().st_mtime_ns
    monkeypatch.setattr(client, "_account_request", lambda *a, **k: pytest.fail("Unexpected sign-in"))
    monkeypatch.setattr(client.requests, "request", lambda *a, **k: pytest.fail("Unexpected revocation"))
    runner = CliRunner()
    assert runner.invoke(cli, ["--help"]).exit_code == 0
    assert not (home / ".local").exists()
    args = ["config", "set-url" if entry == "config.toml" else "set-key", "private-replacement"]
    for command in (args, ["config", "show"]):
        result = runner.invoke(cli, [*command, "--json"])
        assert result.exit_code == 1, result.output
        doc = json.loads(result.stdout)
        assert doc["command"] == " ".join(command[:2]) and doc["data"] == {}
        error = doc["diagnostics"][0]
        assert error["category"] == "ENVIRONMENT" and error["requires_approval"]
        assert "TIMESERIESAI_HOME" in error["fix"] and "private" not in result.output
    if entry != "config.toml":
        with pytest.raises(ValueError, match="retired"):
            client.login_account(None)
        with pytest.raises(ValueError, match="retired"):
            client.account_revocation()
    assert (sentinel.read_bytes(), sentinel.stat().st_mtime_ns) == before
    assert (shared / entry).is_symlink()


@pytest.mark.parametrize("env", ["TIMESERIESAI_HOME", "AI4TS_HOME"])
@pytest.mark.parametrize("alias", ["missing", "ancestor", "link", "traverse"])
def test_conflicting_home_is_scoped(home, env, alias, monkeypatch):
    old = home / ".ai4ts"
    configured = old / "new"
    if alias == "ancestor":
        (home / "alias").symlink_to(home, target_is_directory=True)
        configured = home / "alias/.ai4ts/new"
    elif alias == "link":
        old.symlink_to(home / "target", target_is_directory=True)
        (home / "alias").symlink_to(old, target_is_directory=True)
        configured = home / "alias/new"
    elif alias == "traverse":
        configured = old / "../elsewhere"
    monkeypatch.setenv(env, str(configured))
    with TimeSeriesAI("explicit", base_url="https://service.example").http_session:
        pass
    runner = CliRunner()
    assert runner.invoke(cli, ["version"]).exit_code == 0
    source = home / "input.csv"
    source.write_text("value\n1\n")
    assert runner.invoke(cli, ["data", "inspect", str(source)]).exit_code == 0
    assert not (home / ".local").exists()
    monkeypatch.setenv("TIMESERIESAI_API_KEY", "private-key")
    monkeypatch.setenv("TIMESERIESAI_BASE_URL", "https://service.example")
    monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", "https://account.example")
    result = runner.invoke(cli, ["config", "show", "--json"])
    assert result.exit_code == 1 and "TIMESERIESAI_HOME" in result.stdout
    if env == "TIMESERIESAI_HOME":
        with pytest.raises(ValueError, match="retired"):
            set_api_key("private-key")
    assert not old.exists() and not (home / "elsewhere").exists()


@pytest.mark.parametrize("command", [["service", "restore", "private"], ["whoami"], ["logout"]])
def test_settings_failure_preserves_the_actual_leaf(home, command, monkeypatch):
    import json

    from ai4ts import client

    monkeypatch.setattr(client.requests, "request", lambda *a, **k: pytest.fail("Unexpected request"))
    monkeypatch.setenv("TIMESERIESAI_HOME", str(home / ".ai4ts"))
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*command, *mode])
        assert result.exit_code == 1 and "TIMESERIESAI_HOME" in result.output
        assert "private" not in result.output and "set-key" not in result.output
        if mode:
            response = json.loads(result.stdout)
            assert response["command"] == " ".join(command[:2]) and response["payloads"] == 1
            assert response["diagnostics"][0]["requires_approval"] is True


def test_retired_link_does_not_retire_its_independent_target(home, monkeypatch):
    target = home / "current"
    target.mkdir()
    (home / ".ai4ts").symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("TIMESERIESAI_HOME", str(target))
    set_api_key("test-key")
    assert "not its target" in run_config("show")
    assert (home / ".ai4ts").is_symlink() and (target / "credentials").is_file()


def test_explicit_and_implicit_json_never_claim_a_notice(home, monkeypatch):
    import json

    old = home / ".ai4ts"
    old.write_bytes(b"private")
    state = home / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    runner = CliRunner()
    source = home / "x.csv"
    source.write_text("x\n1\n")
    for args in (
        ["--json", "version"],
        ["version", "--json"],
        ["--help", "--json"],
        ["version", "--detail-output", str(home / "detail")],
        ["version", "--detail-output"],
        ["data", "inspect", str(source), "--record-output", str(home / "record")],
        ["data", "--json", "no-command"],
        ["analyze", "capabilities"],
        ["data", "plan-summary"],
        ["data", "plan-summary", "--plan", str(home / "absent")],
    ):
        result = runner.invoke(cli, args)
        json.loads(result.stdout)
        assert "retired" not in result.stderr and not state.exists(), args
    marker = state / "ai4ts/retired-home-notified"
    result = runner.invoke(cli, ["config", "set-key", "--", "--json"])
    assert result.exit_code == 0 and "retired" in result.stderr and marker.read_bytes() == b""
    assert old.read_bytes() == b"private"


@pytest.mark.parametrize("fault", ["conflict", "relative", "link", "existing", "blocked"])
def test_notice_defers_when_marker_is_not_safe(home, monkeypatch, fault):
    old = home / ".ai4ts"
    old.mkdir()
    state = home / "state"
    marker = state / "ai4ts/retired-home-notified"
    if fault == "conflict":
        state.symlink_to(old, target_is_directory=True)
    elif fault == "relative":
        state = Path("relative")
    elif fault == "blocked":
        state.write_bytes(b"blocked")
    else:
        marker.parent.mkdir(parents=True)
        if fault == "link":
            marker.symlink_to(old / "link-target")
        else:
            marker.write_bytes(b"do not truncate")
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    result = CliRunner().invoke(cli, ["version"])
    assert result.exit_code == 0 and "retired" not in result.stderr
    assert not list(old.iterdir())
    if fault == "existing":
        assert marker.read_bytes() == b"do not truncate"
    if fault == "link":
        assert marker.is_symlink()
    monkeypatch.delenv("XDG_STATE_HOME")
    assert "retired" in run_config("show")


def test_simultaneous_human_invocations_only_one_notice(home):
    (home / ".ai4ts").mkdir()
    cmd = [sys.executable, "-c", "from ai4ts.cli import cli; cli.main()", "version"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda _: subprocess.run(cmd, capture_output=True, check=True, timeout=90), range(2)))
    assert runs[0].stdout == runs[1].stdout
    assert sum(run.stderr.count(b"~/.ai4ts is retired.") for run in runs) == 1
    assert "retired" not in run_config("show")


def test_resilient_parse_and_failed_notice_do_not_change_outcomes(home, monkeypatch):
    import click

    (home / ".ai4ts").mkdir()
    marker = home / ".local/state/ai4ts/retired-home-notified"
    with cli.make_context("ai4ts-cli", [], resilient_parsing=True):
        pass
    assert not marker.exists()
    original = click.echo

    def broken_stderr(message=None, **kwargs):
        if kwargs.get("err") and "retired" in str(message):
            raise BrokenPipeError
        return original(message, **kwargs)

    monkeypatch.setattr(click, "echo", broken_stderr)
    result = CliRunner().invoke(cli, ["version"])
    assert result.exit_code == 0 and "ai4ts v" in result.stdout and marker.is_file()
    assert "retired" not in run_config("show")


@pytest.mark.parametrize("args", [[], ["absent"], ["service", "--session-id", "--json", "absent"]])
def test_human_usage_including_flag_shaped_operands(home, args):
    (home / ".ai4ts").mkdir()
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2 and "retired" in result.stderr and not result.stdout
    assert "retired" not in run_config("show")


def test_unwritable_state_is_deferred(home, monkeypatch):
    import errno

    (home / ".ai4ts").mkdir()
    marker = home / ".local/state/ai4ts/retired-home-notified"
    original = os.open

    def denied(path, *args, **kwargs):
        if Path(path).name == marker.name:
            raise PermissionError(errno.EACCES, "denied")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", denied)
        assert "retired" not in run_config("show") and not marker.exists()
    assert "retired" in run_config("show") and marker.is_file()
