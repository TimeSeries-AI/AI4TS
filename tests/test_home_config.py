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
        "TIMESERIES_AI_HOME",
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
    monkeypatch.setenv("TIMESERIES_AI_HOME", str(shared))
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
def test_cleanup_on_first_use_and_never_on_import(home, symlink, caplog):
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
    if symlink:
        assert not load_config()
    else:
        assert CliRunner().invoke(cli, ["--help"]).exit_code == 0
    run_config("show")
    assert not legacy.exists() and not legacy.is_symlink()
    assert sentinel.is_file()
    assert list(new_home.iterdir()) == [agentictsa]
    assert sum(str(new_home) in message for message in caplog.messages) == 1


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


def test_client_first_use_unlinks_dangling_legacy_link(home, monkeypatch, caplog):
    legacy = home / ".ai4ts"
    legacy.symlink_to(home / "missing", target_is_directory=True)
    shared = home / "account"
    monkeypatch.setenv("TIMESERIES_AI_HOME", str(shared))
    client = TimeSeriesAI("argument-key", base_url="https://argument.example")
    client.http_session.close()
    assert not legacy.is_symlink()
    assert not list(home.iterdir())
    assert sum(str(shared) in message for message in caplog.messages) == 1


def test_legacy_overlap_is_rejected(home, monkeypatch):
    legacy = home / ".ai4ts"
    legacy.mkdir()
    config = legacy / "config.toml"
    config.write_text('base_url = "https://file.example"\n')
    monkeypatch.setenv("TIMESERIES_AI_HOME", str(legacy))
    result = CliRunner().invoke(cli, ["config", "show"])
    assert result.exit_code == 1 and "TIMESERIES_AI_HOME" in result.output
    assert config.is_file()
