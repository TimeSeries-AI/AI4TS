"""Present the service, account, settings and version commands for tsa-cli/1 (round 8 §5.1: no stage).

These commands handle credentials, remote sessions and remote results. Their data is an allow-list of local facts
built from what the command published and the logs it created; their diagnostics carry only messages vetted where
they were raised, so no exception text, argument, URL, identifier or remote string reaches the response.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
import re
from pathlib import Path

from .query_payloads import _path

SERVICE = tuple(
    f"service {name}"
    for name in ("learn", "impute", "forecast", "classify", "detect", "cluster", "clean", "persist", "restore")
)
COMMANDS = (
    *SERVICE,
    "config set",
    "config set-key",
    "config set-url",
    "config show",
    "login",
    "logout",
    "whoami",
    "version",
)
# The public facts each leaf may publish on ok (design §5.1 and the approved matrix).
FACTS = {
    **{command: ("operation", "result_kind", "http_status") for command in SERVICE},
    "config set": ("setting", "saved"),
    "config set-key": ("setting", "saved"),
    "config set-url": ("setting", "saved"),
    "config show": ("home", "ai4ts_home", "api_key_configured", "default_service_url", "default_account_url"),
    "login": ("signed_in",),
    "logout": ("signed_out", "revocation"),
    "whoami": ("mfa_enabled",),
    "version": ("version",),
}
# One progress line per remote event, never the remote text (Gate A decision 4).
PROGRESS_EVENT = "progress event received"
GENERIC = {
    "USAGE": "The command line is not valid for this command. Read its --help.",
    "INPUT": "The command could not use its input.",
    "ENVIRONMENT": "The local settings, the network or the service could not be used.",
    "STATE": "The local state does not allow this operation.",
    "INTERNAL": "The command failed.",
}
_OPTION = re.compile(r"[A-Za-z0-9_ ,'/-]{1,128}")


def vetted(error):
    """Mark ERROR's message and fix as fixed text, safe to publish in machine mode."""
    error.vetted = True
    return error


def check_home_conflict(error):
    """Surface the fixed home diagnostic before falling back to a command-specific generic error."""
    from ..refusals import shown
    from .agent_contract import CommandError, machine_requested

    if getattr(error, "home_conflict", False):
        message = str(error) if machine_requested() else shown(error)
        raise vetted(CommandError(message, category="ENVIRONMENT", fix=error.fix, requires_approval=True)) from error


def result_kind(result):
    """The representation a task returned, from its decoded value (never its text)."""
    import pandas as pd

    if isinstance(result, dict):
        return "object"
    if isinstance(result, list):
        return "array"
    if isinstance(result, pd.DataFrame):
        return "table"
    return "scalar"


def remember_log(path, stream):
    """Bind a log this invocation created exclusively: its path and the identity of the file it opened."""
    from .agent_contract import _active

    if (response := _active.get()) is not None:
        response.evidence.setdefault("logs", []).append((Path(path), os.fstat(stream.fileno())))


def _log_rows(logs, error, response):
    from .agent_contract import CommandError, diagnostic

    rows, missing = [], False
    for path, opened in logs:
        shown = _path(path)
        try:
            same = os.path.samestat(os.stat(path), opened) and os.path.samestat(os.stat(shown["path"]), opened)
        except OSError:
            same = False
        if not same:
            missing = True  # removed, replaced or no longer at the shown location: never listed
            continue
        row = {"role": "worker_log", "access": "left" if error else "written", "path": shown}
        rows.append(dict(row, exists=True, usable=False))
    if missing:
        message = "A log this command wrote was removed or replaced; it is not listed."
        response.diagnostics.append(diagnostic(vetted(CommandError(message, category="STATE")), severity="warning"))
    return rows


def present(response):
    """Replace RESPONSE's data with its allow-listed facts; on error, a service leaf keeps only its logs."""
    error = any(item.get("severity") == "error" for item in response.diagnostics)
    out = {}
    if response.command in SERVICE and (rows := _log_rows(response.evidence.get("logs", ()), error, response)):
        out["artifacts"] = rows
    if not error:
        out.update((key, response.data[key]) for key in FACTS[response.command] if key in response.data)
    response.data = out


def sanitize(response):
    """Keep a diagnostic's text only when it was vetted where it was raised or comes from a registered reason."""
    safe = response.evidence.get("vetted", set())
    for item in response.diagnostics:
        if not isinstance(item, dict) or item.get("reason"):
            continue  # a registered reason: fixed definition, fix and bounded details
        if item.get("message") not in safe:
            item["message"] = GENERIC.get(item.get("category"), GENERIC["INTERNAL"])
            item.pop("fix", None)
            item.pop("fix_commands", None)
            item.pop("details", None)
        if "target" in item and not (isinstance(item["target"], str) and _OPTION.fullmatch(item["target"])):
            item.pop("target")
        item.pop("cause", None)
