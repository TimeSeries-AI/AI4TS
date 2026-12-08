"""Time-Series.AI account commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import webbrowser
from contextlib import contextmanager

import click

from ..home_config import parse_web_url, set_account_token
from ..tsa_cli_core import fallback_category
from .agent_contract import CommandError, publish
from .json_output import OptionalJsonCommand, emit_json_result, json_option, summary_requested


@contextmanager
def _account_errors(command):
    try:
        yield
    except (OSError, ValueError, RuntimeError) as error:
        message = str(error)
        if "ai4ts-cli " not in message:
            message = f"{message} Check the shared settings with ai4ts-cli config show, then retry ai4ts-cli {command}."
        raise CommandError(message, category=getattr(error, "category", fallback_category(error))) from error


@click.command()
@click.option("--no-browser", is_flag=True, help="Print the verification URL without opening a browser.")
def login(no_browser):
    """Sign in to your Time-Series.AI account."""

    def show_verification(uri, user_code, complete):
        click.echo(f"Open {uri} and enter code {user_code}.")
        if not no_browser and isinstance(complete, str):
            try:
                parse_web_url(complete)
                webbrowser.open(complete)
            except Exception:  # noqa: BLE001, S110 - opening a browser is optional; the sign-in URL is already printed
                pass

    try:
        with _account_errors("login"):
            from ..client import login_account

            login_account(show_verification)
    except KeyboardInterrupt:
        click.echo("Sign-in cancelled.", err=True)
        raise click.exceptions.Exit(130) from None
    if not publish({"signed_in": True}):
        click.echo("Signed in to Time-Series.AI.")


@click.command()
def logout():
    """Revoke the account token and remove it from this machine."""
    from ..client import revoke_account_token

    with _account_errors("logout"):
        revoked = revoke_account_token()
        set_account_token(None)
    if publish({"signed_out": True, "token_revoked": revoked}):
        return
    if revoked:
        click.echo("Signed out. The token is revoked.")
    else:
        click.echo(
            "Signed out on this machine, but the server could not be reached. "
            "Revoke the token in your account settings at https://dash.time-series.ai/account."
        )


@click.command(cls=OptionalJsonCommand)
@json_option
def whoami():
    """Show your Time-Series.AI account email and MFA state."""
    from ..client import get_account_profile

    with _account_errors("whoami"):
        profile = get_account_profile()
    if summary_requested():
        emit_json_result(lambda: dict(status="success", **profile))
    else:
        click.echo(f"Email: {profile['email']}")
        click.echo(f"MFA: {'enabled' if profile['mfa_enabled'] else 'disabled'}")
