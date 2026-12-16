"""Time-Series.AI account commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import webbrowser
from contextlib import contextmanager

import click

from ..home_config import parse_web_url, set_account_token
from ..tsa_cli_core import fallback_category
from .agent_contract import CommandError, machine_requested, publish, warn
from .json_output import OptionalJsonCommand, emit_json_result, json_option, summary_requested
from .service_payloads import check_home_conflict, vetted

ACCOUNT_PAGE = "https://dash.time-series.ai/account"


@contextmanager
def _account_errors(command):
    try:
        yield
    except (OSError, ValueError, RuntimeError) as error:
        check_home_conflict(error)
        category = getattr(error, "category", fallback_category(error))
        retry = f"Check the shared settings with ai4ts-cli config show, then retry ai4ts-cli {command}."
        if machine_requested() and not getattr(error, "vetted", False):
            # Settings errors can name files or values; the account API's own errors are fixed text.
            message = "The account settings could not be used."
            raise vetted(CommandError(message, category=category, fix=retry)) from error
        message = str(error)
        if "ai4ts-cli " not in message:
            message = f"{message} {retry}"
        failure = CommandError(message, category=category)
        failure.vetted = getattr(error, "vetted", False)
        raise failure from error


def _private_channel():
    """The user's own terminal, never the captured output streams; None when there is none."""
    try:
        return open("/dev/tty", "w", encoding="utf-8")
    except OSError:
        return None


@click.command()
@click.option("--no-browser", is_flag=True, help="Print the verification URL without opening a browser.")
def login(no_browser):
    """Sign in to your Time-Series.AI account."""

    # The code authorizes this account: with --json, show it only on the user's terminal (Gate A decision 4).
    channel = _private_channel() if machine_requested() else None
    if machine_requested() and channel is None:
        message = "Sign-in with --json needs the user's terminal to show the verification code."
        fix = "Run ai4ts-cli login without --json in a terminal, then retry the command."
        raise vetted(CommandError(message, category="ENVIRONMENT", fix=fix))

    def show_verification(uri, user_code, complete):
        click.echo(f"Open {uri} and enter code {user_code}.", file=channel)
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
    finally:
        if channel is not None:
            channel.close()
    if not publish({"signed_in": True}):
        click.echo("Signed in to Time-Series.AI.")


@click.command()
def logout():
    """Revoke the account token and remove it from this machine."""
    from ..client import account_revocation

    with _account_errors("logout"):
        revocation, malformed = account_revocation()
        set_account_token(None)
    revoked = revocation != "unconfirmed"
    if machine_requested():
        if malformed:
            message = "The saved account token was malformed; it was removed without contacting the server."
            warn(vetted(CommandError(message, category="STATE")))
        if not revoked:
            message = "Signed out on this machine, but the server did not confirm the token revocation."
            warn(vetted(CommandError(message, category="ENVIRONMENT", fix=f"Revoke the token at {ACCOUNT_PAGE}.")))
    if publish({"signed_out": True, "revocation": revocation}):
        return
    if revoked:
        click.echo("Signed out. The token is revoked.")
    else:
        click.echo(
            "Signed out on this machine, but the server could not be reached. "
            f"Revoke the token in your account settings at {ACCOUNT_PAGE}."
        )


@click.command(cls=OptionalJsonCommand)
@json_option
def whoami():
    """Show your Time-Series.AI account email and MFA state."""
    from ..client import get_account_profile

    with _account_errors("whoami"):
        profile = get_account_profile()
    if summary_requested():
        # The email identifies the user: it never enters the machine summary or its detail file.
        emit_json_result(lambda: {"status": "success", "mfa_enabled": profile["mfa_enabled"]})
    else:
        click.echo(f"Email: {profile['email']}")
        click.echo(f"MFA: {'enabled' if profile['mfa_enabled'] else 'disabled'}")
