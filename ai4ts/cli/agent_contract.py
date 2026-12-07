"""Render an explicit machine request once at the CLI boundary."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import re
import shlex
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import click

from .. import decisions
from .. import tsa_cli_core as core
from . import answers
from .summaries import MAX_STDOUT_BYTES

TOOL = "ai4ts-cli"
# Payload keys that a compact response keeps until round 8 declares summary fields.
SUMMARY_KEYS = ("summary_schema", "stage", "status", "artifacts", "truncated")
COMMAND = re.compile(r"`((?:ai4ts-cli|pypots-cli|agentictsa) [^`]+)`")
# A token such as NEW_RESULT_DIR or USER stands for a value only the user knows: such text is a note, not a step.
PLACEHOLDER = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|USER")
_active = ContextVar("ai4ts_cli_response", default=None)


class CommandError(click.ClickException):
    """An actionable CLI failure that states its contract fields."""

    def __init__(
        self,
        message,
        *,
        category="INPUT",
        reason=None,
        target=None,
        protects=None,
        fix=None,
        requires_approval=None,
        fix_commands=None,
        details=None,
    ):
        super().__init__(message)
        self.category = category
        self.reason = reason
        self.target = target
        self.protects = protects
        self.fix = fix
        self.requires_approval = requires_approval
        self.fix_commands = fix_commands
        self.details = details
        self.exit_code = 2 if category == "USAGE" else 1


@dataclass
class Response:
    command: str = TOOL
    data: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    questions: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)
    detail_output: str = None
    argv: list = field(default_factory=list)


def machine_requested():
    return _active.get() is not None


def note_command(ctx):
    if (response := _active.get()) is not None:
        response.command = ctx.command_path.removeprefix(ctx.find_root().command_path).strip() or TOOL


def diagnostic(error, *, severity="error"):
    """Convert an exception at the CLI boundary, keeping Click's message and option name."""
    if type(error) is click.ClickException and core.carries_contract(error.__cause__):
        # A command re-raised a stated refusal as Click text: report the refusal itself.
        return core.from_error(error.__cause__, TOOL, severity=severity)
    category, target, message = None, None, None
    if isinstance(error, click.ClickException):
        message = error.format_message()
        if isinstance(error, click.UsageError):
            category = "USAGE"
        elif not isinstance(error, CommandError):
            category = "INPUT"
    if isinstance(error, click.BadParameter):
        target = error.param_hint or (error.param.get_error_hint(error.ctx) if error.param else None)
        if isinstance(target, (list, tuple)):
            target = ", ".join(target)
        target = target.strip("'") if target else None
    return core.from_error(error, TOOL, message=message, target=target, category=category, severity=severity)


def _step(text):
    """A command written in prose becomes a step only when it names no placeholder."""
    match = COMMAND.search(text)
    command = match[1] if match else text if text.startswith((f"{TOOL} ", "pypots-cli ", "agentictsa ")) else None
    if not command:
        return None
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if any(PLACEHOLDER.fullmatch(part.split("=", 1)[-1]) for part in argv):
        return None
    why = text.replace(match[0], "the command") if match else "Continue with the indicated operation."
    # shortcut: steps recovered from prose need approval until producers emit typed steps (round 7, semantics phase).
    return core.step(argv, requires_approval=True, why=why)


def _preparation(step=None):
    """The refusal of a plan that waits for a time grid; its recovery is the temporal plan command, into a fresh output."""
    commands = [{"command": step["command"], "argv": step["argv"], "requires_approval": False}] if step else None
    fields = core.reason_fields(
        core.load_registry(Path(__file__).resolve().parents[1] / "reasons.json"),
        "TIME_GRID_PREPARATION_REQUIRED",
        variant="prepare",
    )
    return core.diagnostic(
        message="This plan needs the source on an explicit time grid first.",
        fix_commands=commands,
        **fields,
    )


def publish(data, *, stage=None, error=None, entries=None, observe=False):
    """Collect data from a command without writing to stdout here.

    ENTRIES is the full result whose diagnostics and questions are reported; DATA may be a bounded summary of it.
    OBSERVE marks a command that only displays a saved plan: its recorded entries stay in data as observations.
    """
    response = _active.get()
    if response is None:
        return False
    note_command(click.get_current_context())
    response.data = dict(data)
    # data.stage: the command's own lifecycle position (an open enum), independent of the response status.
    if isinstance(stage, str):
        response.data.setdefault("stage", stage)
    notes = []
    for text in response.data.pop("next_steps", ()):
        step = _step(text) if isinstance(text, str) else None
        if step:
            response.next_steps.append(step)
        else:
            notes.append({"text": str(text)})
    if notes:
        response.data["notes"] = notes

    # A plan or result that is not ready stores its structured entries; its texts are display only.
    full = entries if isinstance(entries, dict) else data
    response.data.pop("diagnostics", None)
    response.data.pop("questions", None)
    if isinstance(cut := response.data.get("truncated"), list):
        # The entries are reported whole from the full result; only data fields can be cut.
        response.data["truncated"] = [key for key in cut if key not in ("diagnostics", "questions")]
    stored, asked = full.get("diagnostics") or [], full.get("questions") or []
    if error is not None:
        response.diagnostics.append(diagnostic(error))
    if observe:
        if recorded := {key: value for key, value in (("diagnostics", stored), ("questions", asked)) if value}:
            response.data.setdefault("recorded", recorded)
        _observations(response)
        return True
    if error is None and stored:
        response.diagnostics.extend(stored)
    elif error is None:
        for message in full.get("errors") or ():
            response.diagnostics.append(diagnostic(CommandError(message)))
    if stage == "needs_preparation":
        plan = next((step for step in response.next_steps if step["argv"][1:4] == ["data", "temporal", "plan"]), None)
        if plan:
            response.next_steps.remove(plan)
        response.diagnostics.append(_preparation(plan))
    failed = error is not None or stage in {"blocked", "failed", "partial", "error"}
    if failed and not any(item["severity"] == "error" for item in response.diagnostics):
        response.diagnostics.append(
            diagnostic(CommandError(f"The operation ended with status {stage}.", category="STATE"))
        )
    # Questions this invocation asked; unresolved texts are display only and never become questions.
    if isinstance(account := response.data.get("column_account"), dict) and "decisions" in account:
        response.data["column_account"] = {key: value for key, value in account.items() if key != "decisions"}
    ctx = click.get_current_context()
    for item in decisions.merge(asked):
        response.questions.append(answers.resolve(item, decisions.full(item), ctx, response.argv))
    _observations(response)
    return True


def _observations(response):
    for message in response.data.get("notices", ()):
        response.diagnostics.append(diagnostic(CommandError(str(message), category="STATE"), severity="info"))
    return True


def _settle(response):
    """An error response carries no next steps: they become the primary error's recovery path, or notes."""
    if not response.next_steps or not any(item["severity"] == "error" for item in response.diagnostics):
        return
    primary = core.primary_error(response.diagnostics)
    # The migrated fingerprint producers own their reviewed recovery. Retain
    # legacy step promotion for other groups until their producers migrate.
    registry = core.load_registry(Path(__file__).resolve().parents[1] / "reasons.json")
    entry = registry["reasons"].get(primary.get("reason"), {})
    owned = (
        "fix_commands" in primary
        or bool(
            {"fingerprints_bindings", "splits_leakage", "dependence", "reader_refusals"}.intersection(
                entry.get("groups", ())
            )
        )
        or (
            primary.get("reason") == "RESOURCE_LIMIT_EXCEEDED"
            and primary.get("details", {}).get("stride_search") == "found"
        )
        or primary.get("details", {}).get("limit") == "post_training_forecast_steps"
    )
    if primary["category"] != "INTERNAL" and not owned and primary["origin"] == TOOL:
        primary["fix_commands"] = [
            {key: step[key] for key in ("command", "argv", "requires_approval")} for step in response.next_steps
        ]
        primary["requires_approval"] = True
    else:
        response.data.setdefault("notes", []).extend({"text": step["command"]} for step in response.next_steps)
    response.next_steps = []


def _detail_option(ctx, param, value):
    if value and (response := _active.get()) is not None:
        response.detail_output = value


class ContractContext(click.Context):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        note_command(self)

    def invoke(self, callback, *args, **kwargs):
        response = _active.get()
        if response is not None and response.detail_output and callback is getattr(self.command, "callback", None):
            outputs = [value for name, value in self.params.items() if "output" in name and isinstance(value, str)]
            outputs.append(self.meta.get("record_output"))
            if problem := core.detail_path_problem(response.detail_output, outputs):
                category, reason, message = problem
                raise core.registered_error(
                    CommandError(message, category=category, target="--detail-output"),
                    {"origin": TOOL, "reasons": {}},
                    reason,
                    variant="fresh",
                )
        return super().invoke(callback, *args, **kwargs)


def add_json_options(command):
    """Make the contract, with --json and --detail-output, available throughout this Click tree."""
    command.context_class = ContractContext
    names = {opt for param in command.params for opt in getattr(param, "opts", ())}
    if "--json" not in names:
        command.params.append(
            click.Option(["--json"], is_flag=True, expose_value=False, help="Emit one JSON response.")
        )
    if "--detail-output" not in names:
        command.params.append(
            click.Option(
                ["--detail-output"],
                type=click.Path(dir_okay=False),
                expose_value=False,
                callback=_detail_option,
                help="Also write the full JSON response to this new file.",
            )
        )
    if isinstance(command, click.Group):
        for child in command.commands.values():
            add_json_options(child)


def machine_options(options):
    """Options that request the machine contract; a record or detail file implies JSON."""
    return any(arg.split("=", 1)[0] in ("--json", "--detail-output", "--record-output") for arg in options)


def _detail_requested(options):
    for index, arg in enumerate(options):
        if arg == "--detail-output" and index + 1 < len(options):
            return options[index + 1]
        if arg.startswith("--detail-output="):
            return arg.split("=", 1)[1]
    return None


class ContractGroup(click.Group):
    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        options = args[: args.index("--")] if "--" in args else args
        detail_output = _detail_requested(options)
        if not machine_options(options):
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)

        response = Response(detail_output=detail_output, argv=args)
        token = _active.set(response)
        try:
            with redirect_stdout(sys.stderr), decisions.collecting():
                try:
                    result = super().main(args, prog_name, complete_var, False, **extra)
                    if type(result) is int and result:
                        response.diagnostics.append(
                            diagnostic(CommandError("The command did not complete.", category="INTERNAL"))
                        )
                except Exception as error:  # noqa: BLE001 - CLI boundary reports one failure document
                    if getattr(error, "ctx", None) is not None:
                        note_command(error.ctx)
                    response.diagnostics.append(diagnostic(error))
            _settle(response)
            document = core.build(
                TOOL,
                response.command,
                data=response.data,
                diagnostics=response.diagnostics,
                questions=response.questions,
                next_steps=response.next_steps,
            )
            payload, exit_code = core.render(
                document,
                bound=MAX_STDOUT_BYTES,
                detail_output=response.detail_output,
                keep=SUMMARY_KEYS,
                prefix=f"{TOOL}-",
            )
        finally:
            _active.reset(token)
        # UTF-8 bytes whatever the console encoding, so the byte bound and the digest hold.
        click.echo(payload.encode("utf-8"))
        if standalone_mode:
            raise SystemExit(exit_code)
        return exit_code
