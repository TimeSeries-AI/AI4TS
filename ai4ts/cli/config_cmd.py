"""Configuration management commands for the AI4TS CLI."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..home_config import (
    ai4ts_home,
    get_account_base_url,
    set_account_base_url,
    set_api_key,
    set_base_url,
    timeseries_home,
)
from ..refusals import classified
from .agent_contract import publish
from .config_utils import get_api_key, get_base_url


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
        home, product = timeseries_home(), ai4ts_home()
        key, url = get_api_key(), get_base_url()
        account_url = get_account_base_url()
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, OSError):
            raise classified(click.ClickException(str(error)), "ENVIRONMENT") from error
        raise click.ClickException(str(error)) from error

    if publish(
        {
            "home": str(home),
            "ai4ts_home": str(product),
            "api_key_configured": bool(key),
            "base_url": url,
            "account_base_url": account_url,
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
    try:
        if setting == "api_key":
            set_api_key(value)
            click.echo(f"API key saved to {timeseries_home() / 'credentials'}")
        elif setting == "account_base_url":
            set_account_base_url(value)
            click.echo(f"Account API URL saved to {timeseries_home() / 'config.toml'}")
        else:
            set_base_url(value)
            click.echo(f"Base URL saved to {timeseries_home() / 'config.toml'}")
    except (OSError, ValueError, RuntimeError) as error:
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
