"""Paths and account settings shared by Time-Series.AI clients."""

# SPDX-License-Identifier: Apache-2.0

import os
import stat
from collections import deque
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
    return _home_path("TIMESERIESAI_HOME", Path.home() / ".timeseries_ai")


def ai4ts_home() -> Path:
    return _home_path("AI4TS_HOME", timeseries_home() / "ai4ts")


def _avoids_retired_home(path: Path) -> bool:
    """Walk components without descending into the retired entry, even through another symlink.

    The retired entry itself may be a link. Compare its lstat identity, not that of its target, so a
    current home independently pointing to that target is still usable. Check missing descendants too.
    """
    home = Path.home().resolve()
    retired = home / ".ai4ts"
    try:
        identity = retired.lstat()
    except FileNotFoundError:
        identity = None
    path = path.absolute()
    current = Path(path.anchor)
    pending = deque(path.parts[1:])
    hops = 0
    while pending:
        name = pending.popleft()
        if name == "..":
            current = current.parent
            continue
        entry = current / name
        # Windows readlink can spell the same home with a device prefix even before .ai4ts exists.
        if entry == retired or (
            Path(name) == Path(".ai4ts") and current.exists() and home.exists() and current.samefile(home)
        ):
            return False
        try:
            info = entry.lstat()
        except FileNotFoundError:
            current = entry
            continue
        if identity and os.path.samestat(info, identity):
            return False
        if stat.S_ISLNK(info.st_mode):
            hops += 1
            if hops > 40:
                return False
            target = entry.readlink()
            if target.is_absolute():
                current = Path(target.anchor)
                target = target.relative_to(target.anchor)
            pending.extendleft(reversed(target.parts))
        else:
            current = entry
    return True


def _validate_home_paths(path=None, *, writing=False):
    """Guard just the settings in use, or both reported homes for config show and the optional notice."""
    try:
        shared = timeseries_home()
        paths = (
            [path]
            if path is not None
            else [
                shared / "config.toml",
                shared / "credentials",
                shared / ".settings.lock",
                ai4ts_home() / "config.toml",
            ]
        )
        if writing:
            paths.append(shared / ".settings.lock")
        # A lexical abspath normalization can erase a traversal via a link followed by "..".
        for key in ("TIMESERIESAI_HOME", "AI4TS_HOME") if path is None else ("TIMESERIESAI_HOME",):
            if override := os.getenv(key):
                paths.append(Path(override).expanduser())
        if all(_avoids_retired_home(candidate) for candidate in paths):
            return
    except (OSError, RuntimeError, ValueError):
        pass  # An unresolved alias is not proof that settings are safe.
    error = classified(
        ValueError("The settings location cannot be verified outside the retired ~/.ai4ts path."), "ENVIRONMENT"
    )
    error.home_conflict = True
    error.fix = "Set TIMESERIESAI_HOME and AI4TS_HOME outside ~/.ai4ts and check the settings links."
    error.requires_approval = True
    raise error


def _preflight_credentials():
    """Before granting or revoking a token, check where it will be saved or removed."""
    _validate_home_paths(timeseries_home() / "credentials", writing=True)


def _read_toml(path):
    _validate_home_paths(path)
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
    return _read_toml(timeseries_home() / "config.toml")


def get_api_key(api_key: str | None = None) -> str | None:
    if api_key is not None:
        return api_key
    return os.getenv("TIMESERIESAI_API_KEY") or _read_setting(timeseries_home() / "credentials", "api_key") or None


def get_base_url(base_url: str | None = None) -> str:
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
    document = _read_toml(timeseries_home() / "credentials")
    token, base_url = document.get("account_token"), document.get("account_token_base_url")
    if not isinstance(token, str) or not isinstance(base_url, str):
        return None, None
    return token, base_url


def get_account_token(base_url: str) -> str | None:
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
    _validate_home_paths(path, writing=True)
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
    _update_toml(timeseries_home() / "credentials", api_key=api_key)


def set_account_token(token: str | None, base_url: str | None = None) -> None:
    issuer = _normalize_account_base_url(base_url or get_account_base_url()) if token is not None else None
    _update_toml(timeseries_home() / "credentials", account_token=token, account_token_base_url=issuer)


def set_base_url(base_url: str) -> None:
    _update_toml(timeseries_home() / "config.toml", base_url=base_url)


def set_account_base_url(base_url: str) -> None:
    _update_toml(timeseries_home() / "config.toml", account_base_url=_normalize_account_base_url(base_url))
