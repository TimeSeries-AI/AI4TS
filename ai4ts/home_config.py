"""Paths and account settings shared by Time-Series.AI clients."""

# SPDX-License-Identifier: Apache-2.0

import logging
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import tomlkit
from tomlkit.exceptions import TOMLKitError

from .refusals import classified

DEFAULT_BASE_URL = "https://dash.time-series.ai"
DEFAULT_ACCOUNT_BASE_URL = "https://api.time-series.ai"


def _home_path(env_name, default):
    override = os.getenv(env_name)
    return Path(os.path.abspath(Path(override).expanduser())) if override else default


def timeseries_home() -> Path:
    return _home_path("TIMESERIES_AI_HOME", Path.home() / ".timeseries_ai")


def ai4ts_home() -> Path:
    return _home_path("AI4TS_HOME", timeseries_home() / "ai4ts")


def remove_legacy_home() -> None:
    legacy = Path.home() / ".ai4ts"
    symlink = legacy.is_symlink()
    if not symlink and not legacy.exists():
        return

    for path in (timeseries_home(), ai4ts_home()):
        overlaps = legacy == path or legacy in path.parents
        if not symlink:
            resolved_legacy, resolved_path = legacy.resolve(), path.resolve()
            overlaps = overlaps or resolved_legacy == resolved_path or resolved_legacy in resolved_path.parents
        if overlaps:
            raise classified(
                ValueError("Set TIMESERIES_AI_HOME and AI4TS_HOME outside the retired ~/.ai4ts directory."),
                "ENVIRONMENT",
            )

    try:
        if not symlink and legacy.is_dir():
            shutil.rmtree(legacy)
        else:
            legacy.unlink()
    except FileNotFoundError:
        return
    logging.getLogger(__name__).warning("Removed %s. Time-Series.AI now uses %s.", legacy, timeseries_home())


def _read_toml(path):
    try:
        return tomlkit.parse(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return tomlkit.document()
    except (TOMLKitError, UnicodeError):
        raise classified(ValueError(f"Expected UTF-8 TOML in {path}."), "ENVIRONMENT") from None


def _read_setting(path, name):
    value = _read_toml(path).get(name, "")
    if not isinstance(value, str):
        raise classified(ValueError(f"Expected a string for {name} in {path}."), "ENVIRONMENT")
    return value


def load_config():
    """Read the shared settings. A missing file gives an empty document."""
    remove_legacy_home()
    return _read_toml(timeseries_home() / "config.toml")


def get_api_key(api_key: str | None = None) -> str | None:
    remove_legacy_home()
    if api_key is not None:
        return api_key
    return os.getenv("TIMESERIESAI_API_KEY") or _read_setting(timeseries_home() / "credentials", "api_key") or None


def get_base_url(base_url: str | None = None) -> str:
    remove_legacy_home()
    url = (
        base_url
        or os.getenv("TIMESERIESAI_BASE_URL")
        or _read_setting(timeseries_home() / "config.toml", "base_url")
        or DEFAULT_BASE_URL
    )
    return url.rstrip("/")


def parse_web_url(url):
    """Parse a credential-free HTTPS URL or a local development HTTP URL."""
    if any(not char.isprintable() or char.isspace() or char == "\\" for char in url):
        raise ValueError("Invalid characters in URL.")
    parsed = urlsplit(url)
    if not parsed.hostname or parsed.username is not None or parsed.port == 0:
        raise ValueError("Invalid URL authority.")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1")):
        raise ValueError("Use HTTPS or loopback HTTP.")
    return parsed


def _normalize_account_base_url(url):
    try:
        parse_web_url(url)
        if "?" in url or "#" in url:
            raise ValueError
    except ValueError:
        raise ValueError(
            "The account API URL needs HTTPS or HTTP on localhost or 127.0.0.1, with no user info, query or fragment. "
            "Use ai4ts-cli config set account_base_url URL or correct TIMESERIESAI_ACCOUNT_BASE_URL."
        ) from None
    return url.rstrip("/")


def get_account_base_url() -> str:
    remove_legacy_home()
    try:
        return _normalize_account_base_url(
            os.getenv("TIMESERIESAI_ACCOUNT_BASE_URL")
            or _read_setting(timeseries_home() / "config.toml", "account_base_url")
            or DEFAULT_ACCOUNT_BASE_URL
        )
    except ValueError as error:
        raise classified(error, "ENVIRONMENT")


def get_saved_account_token() -> tuple[str | None, str | None]:
    """Return the saved account token and the API URL that issued it."""
    remove_legacy_home()
    document = _read_toml(timeseries_home() / "credentials")
    token, base_url = document.get("account_token"), document.get("account_token_base_url")
    if not isinstance(token, str) or not isinstance(base_url, str):
        return None, None
    return token, base_url


def get_account_token(base_url: str) -> str | None:
    remove_legacy_home()
    document = _read_toml(timeseries_home() / "credentials")
    token = document.get("account_token")
    if token is None:
        return None
    if not isinstance(token, str) or document.get("account_token_base_url") != base_url:
        error = classified(
            ValueError("The stored account token does not match this API URL. Run ai4ts-cli login for this URL."),
            "ENVIRONMENT",
        )
        error.vetted = True  # fixed text, safe to publish in machine mode
        raise error
    return token


def account_token_saved() -> bool:
    """Whether the credentials hold an account token entry at all, valid or not."""
    remove_legacy_home()
    return "account_token" in _read_toml(timeseries_home() / "credentials")


def _write_toml(path, document):
    content = tomlkit.dumps(document)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)  # noqa: SIM115 - delete=False needs the name before the with block below closes the file
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _update_toml(path, **values):
    if not path.exists() and all(value is None for value in values.values()):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lock a stable inode so writers serialize even when the TOML file is replaced.
    fd = os.open(path.parent / ".settings.lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "rb"):
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            from fcntl import LOCK_EX, flock

            flock(fd, LOCK_EX)
        document = _read_toml(path)
        if all(value is None and key not in document for key, value in values.items()):
            return
        for key, value in values.items():
            if value is None:
                document.pop(key, None)
            else:
                document[key] = value
        _write_toml(path, document)


def set_api_key(api_key: str) -> None:
    remove_legacy_home()
    _update_toml(timeseries_home() / "credentials", api_key=api_key)


def set_account_token(token: str | None, base_url: str | None = None) -> None:
    remove_legacy_home()
    issuer = _normalize_account_base_url(base_url or get_account_base_url()) if token is not None else None
    _update_toml(timeseries_home() / "credentials", account_token=token, account_token_base_url=issuer)


def set_base_url(base_url: str) -> None:
    remove_legacy_home()
    _update_toml(timeseries_home() / "config.toml", base_url=base_url)


def set_account_base_url(base_url: str) -> None:
    remove_legacy_home()
    _update_toml(timeseries_home() / "config.toml", account_base_url=_normalize_account_base_url(base_url))
