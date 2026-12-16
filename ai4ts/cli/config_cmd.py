"""Configuration management commands for the AI4TS CLI."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..home_config import (
    DEFAULT_ACCOUNT_BASE_URL,
    DEFAULT_BASE_URL,
    _validate_home_paths,
    ai4ts_home,
    get_account_base_url,
    set_account_base_url,
    set_api_key,
    set_base_url,
    timeseries_home,
)
from ..refusals import classified
from .agent_contract import CommandError, machine_requested, publish
from .config_utils import get_api_key, get_base_url
from .query_payloads import _path
from .service_payloads import check_home_conflict, vetted


def _settings_error(error, message, fix):
    """With --json, a fixed message: the settings' own errors can name files or values."""
    category = "ENVIRONMENT" if isinstance(error, OSError) else getattr(error, "category", None) or "INPUT"
    return vetted(CommandError(message, category=category, fix=fix))


@click.group()
def config():
    """Manage shared Time-Series.AI account settings.

    TIMESERIES_AI_HOME overrides ~/.timeseries_ai. AI4TS_HOME overrides
    its ai4ts subdirectory.
    """


@config.command("show")
def config_show():
    """Display effective account settings and configuration paths."""
    try:
        _validate_home_paths()
        home, product = timeseries_home(), ai4ts_home()
        key, url = get_api_key(), get_base_url()
        account_url = get_account_base_url()
    except (OSError, ValueError, RuntimeError) as error:
        check_home_conflict(error)
        if machine_requested():
            fix = "Check the shared settings files and the TIMESERIES_AI_HOME, AI4TS_HOME and endpoint variables."
            raise _settings_error(error, "The effective settings could not be read.", fix) from error
        if isinstance(error, OSError):
            raise classified(click.ClickException(str(error)), "ENVIRONMENT") from error
        raise click.ClickException(str(error)) from error

    if machine_requested() and not (str(home).isprintable() and str(product).isprintable()):
        message = "A settings directory contains characters that cannot be shown."
        fix = "Set TIMESERIES_AI_HOME and AI4TS_HOME to printable directories."
        raise vetted(CommandError(message, category="ENVIRONMENT", fix=fix))
    # Whether each endpoint is the default, never its text: a URL can carry private parts.
    if publish(
        {
            "home": _path(home),
            "ai4ts_home": _path(product),
            "api_key_configured": bool(key),
            "default_service_url": url == DEFAULT_BASE_URL,
            "default_account_url": account_url == DEFAULT_ACCOUNT_BASE_URL,
        }
    ):
        return
    click.echo(f"Time-Series.AI home: {home}")
    click.echo(f"  Shared config: {home / 'config.toml'}")
    click.echo(f"  Credentials:   {home / 'credentials'}")
    click.echo(f"  AI4TS home:    {product}")
    click.echo(f"  AI4TS config:  {product / 'config.toml'}")
    click.echo(f"  API key:       {'****' if key else '(not set)'}")
    click.echo(f"  Base URL:      {url}")
    click.echo(f"  Account API:   {account_url}")


def _set_account_value(setting, value):
    human = not machine_requested()
    try:
        if setting == "api_key":
            set_api_key(value)
            if human:
                click.echo(f"API key saved to {timeseries_home() / 'credentials'}")
        elif setting == "account_base_url":
            set_account_base_url(value)
            if human:
                click.echo(f"Account API URL saved to {timeseries_home() / 'config.toml'}")
        else:
            set_base_url(value)
            if human:
                click.echo(f"Base URL saved to {timeseries_home() / 'config.toml'}")
    except (OSError, ValueError, RuntimeError) as error:
        check_home_conflict(error)
        if not human:
            fix = "Use an HTTPS or loopback HTTP URL for an endpoint, and a writable shared settings directory."
            raise _settings_error(error, f"The {setting} setting could not be saved.", fix) from error
        if isinstance(error, OSError):
            raise classified(click.ClickException(str(error)), "ENVIRONMENT") from error
        raise click.ClickException(str(error)) from error
    publish({"setting": setting, "saved": True})


@config.command("set")
@click.argument("setting", type=click.Choice(["api_key", "base_url", "account_base_url"]))
@click.argument("value")
def config_set(setting, value):
    """Save a model API key, model URL, or account API URL."""
    _set_account_value(setting, value)


@config.command("set-key")
@click.argument("key")
def config_set_key(key):
    """Save the API key for authentication."""
    _set_account_value("api_key", key)


@config.command("set-url")
@click.argument("url")
def config_set_url(url):
    """Save the base URL for the API server."""
    _set_account_value("base_url", url)
