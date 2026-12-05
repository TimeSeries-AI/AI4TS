"""Render an explicit machine request once at the CLI boundary."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import re
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass, field

import click

from .guidance import REMEDIES
from .summaries import MAX_STDOUT_BYTES, _write_detail, encode

TOOL = "ai4ts-cli"
CODE_PATTERN = re.compile(r"(?:AI4TS|PYPOTS|AGENTICTSA)_[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
_active = ContextVar("ai4ts_cli_response", default=None)


class CommandError(click.ClickException):
    """An actionable CLI failure with a stable code."""

    def __init__(self, message, *, code="AI4TS_INPUT", target=None, fix=None):
        super().__init__(message)
        self.code = code
        self.target = target
        self.fix = fix


@dataclass
class Response:
    command: str = TOOL
    status: str = "ok"
    data: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)

    def render(self):
        return encode({"schema": "tsa-cli/1", "tool": TOOL, **vars(self)})


def machine_requested():
    return _active.get() is not None


def note_command(ctx):
    if (response := _active.get()) is not None:
        response.command = ctx.command_path.removeprefix(ctx.find_root().command_path).strip() or TOOL


def _owned_code(error):
    code = getattr(error, "code", None)
    return code if isinstance(code, str) and CODE_PATTERN.fullmatch(code) else None


def _diagnostic(error, *, severity="error", code=None, fallback=None):
    if isinstance(error, click.ClickException):
        message = error.format_message()
    else:
        message = str(error) or type(error).__name__
    target = getattr(error, "target", None)
    if isinstance(error, click.BadParameter):
        target = error.param_hint or (error.param.get_error_hint(error.ctx) if error.param else None)
        if isinstance(target, (list, tuple)):
            target = ", ".join(target)
        if target:
            target = target.strip("'")
    fix = getattr(error, "fix", None) or next((value for key, value in REMEDIES.items() if key in message), fallback)
    diagnostic = {"severity": severity, "code": code or _code(error), "message": message}
    if target:
        diagnostic["target"] = target
    if fix:
        diagnostic["fix"] = fix
    if error.__cause__ is not None and _owned_code(error.__cause__):
        diagnostic["cause"] = _diagnostic(error.__cause__)
    return diagnostic


def _code(error):
    if isinstance(error, click.UsageError):
        return "AI4TS_USAGE"
    if code := _owned_code(error):
        return code
    if isinstance(error, FileExistsError):
        return "AI4TS_STATE"
    if isinstance(error, (ValueError, OSError, click.ClickException)):
        return "AI4TS_INPUT"
    return "AI4TS_INTERNAL"


def publish(data, *, stage=None, error=None):
    """Collect data from a command without writing to stdout here."""
    response = _active.get()
    if response is None:
        return False
    note_command(click.get_current_context())
    response.data = dict(data)
    if stage in {"needs_clarification", "needs_preparation"}:
        response.status = "needs_input"
    elif error is not None or stage in {"blocked", "failed", "partial", "error"}:
        response.status = "error"

    notes = []
    for step in response.data.pop("next_steps", ()):
        match = re.search(r"`((?:ai4ts-cli|pypots-cli|agentictsa) [^`]+)`", step) if isinstance(step, str) else None
        if match:
            response.next_steps.append({"command": match[1], "why": step.replace(match[0], "the command")})
        elif isinstance(step, str) and step.startswith(("ai4ts-cli ", "pypots-cli ", "agentictsa ")):
            response.next_steps.append({"command": step, "why": "Continue with the indicated operation."})
        else:
            notes.append(step)
    if notes:
        response.data["next_step_notes"] = notes

    help_fix = f"Run {TOOL} {response.command} --help for supported inputs."
    if error is not None:
        response.diagnostics.append(_diagnostic(error, fallback=help_fix))
    if error is None:
        for message in response.data.get("errors", ()):
            response.diagnostics.append(_diagnostic(CommandError(message), fallback=help_fix))
    if response.status == "error" and not response.diagnostics:
        response.diagnostics.append(
            _diagnostic(
                CommandError(f"The operation ended with status {stage}.", code="AI4TS_STATE"), fallback=help_fix
            )
        )
    questions = (response.data.get("column_account") or {}).get("questions", ())
    for severity, key in (("warning", "unresolved"), ("info", "notices")):
        for message in response.data.get(key, ()):
            response.diagnostics.append(
                _diagnostic(
                    CommandError(str(message)),
                    severity=severity,
                    fallback=help_fix if key == "unresolved" and message not in questions else None,
                )
            )
    return True


class ContractContext(click.Context):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        note_command(self)


def add_json_options(command):
    """Make the contract available throughout this Click tree."""
    command.context_class = ContractContext
    if not any("--json" in getattr(param, "opts", ()) for param in command.params):
        command.params.append(
            click.Option(["--json"], is_flag=True, expose_value=False, help="Emit one JSON response.")
        )
    if isinstance(command, click.Group):
        for child in command.commands.values():
            add_json_options(child)


class ContractGroup(click.Group):
    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        options = args[: args.index("--")] if "--" in args else args
        if "--json" not in options and not any(arg.split("=", 1)[0] == "--detail-output" for arg in options):
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)

        response = Response()
        token = _active.set(response)
        exit_code = 0
        try:
            with redirect_stdout(sys.stderr):
                try:
                    result = super().main(args, prog_name, complete_var, False, **extra)
                    if type(result) is int and result:
                        response.status = "error"
                        response.diagnostics.append(_diagnostic(CommandError("The command did not complete.")))
                except Exception as error:  # noqa: BLE001 - CLI boundary reports one failure document
                    if getattr(error, "ctx", None) is not None:
                        note_command(error.ctx)
                    response.status = "error"
                    response.diagnostics.append(
                        _diagnostic(error, fallback=f"Run {TOOL} {response.command} --help for supported inputs.")
                    )
                    exit_code = 2 if isinstance(error, click.UsageError) else 1
            payload = response.render()
            if len(payload.encode("utf-8")) >= MAX_STDOUT_BYTES:
                detail = _write_detail(
                    {"data": response.data, "diagnostics": response.diagnostics, "next_steps": response.next_steps}
                )
                response.data = {
                    **{key: response.data[key] for key in ("summary_schema", "status") if key in response.data},
                    "artifacts": {"detail": detail},
                    "truncated": ["summary"],
                }
                response.diagnostics = [
                    {**item, "message": item["message"][:384], **({"fix": item["fix"][:256]} if "fix" in item else {})}
                    for item in response.diagnostics[:1]
                ]
                response.next_steps = []
                payload = response.render()
        finally:
            _active.reset(token)
        click.echo(payload)
        if not exit_code and response.status == "error":
            exit_code = 2 if response.diagnostics and response.diagnostics[0]["code"] == "AI4TS_USAGE" else 1
        if standalone_mode:
            raise SystemExit(exit_code)
        return exit_code
