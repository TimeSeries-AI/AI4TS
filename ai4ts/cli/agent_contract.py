"""Render an explicit machine request once at the CLI boundary."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import redirect_stdout, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import click

from .. import decisions
from .. import tsa_cli_core as core
from ..refusals import refusal
from . import answers, next_steps
from .argv import option_spans
from .summaries import MAX_STDOUT_BYTES

TOOL = "ai4ts-cli"
# Payload keys that a compact response of an undeclared command keeps; a declared one keeps its stage (round 8 §10).
SUMMARY_KEYS = ("summary_schema", "stage", "status", "artifacts", "truncated")
PAYLOADS = Path(core.__file__).with_name("payloads.json")
_active = ContextVar("ai4ts_cli_response", default=None)
# These refusals offer different sources, modes, layouts or readings. The choice is not a syntax repair.
_LIVE_ALTERNATIVES = frozenset(
    {
        "ARRAY_SHAPE_INVALID",
        "COMPOSITION_OPTIONS_INVALID",
        "SOURCE_COLUMNS_MISSING",
        "SOURCE_FORMAT_UNSUPPORTED",
        "TABLE_ROLE_COLUMNS_UNSUPPORTED",
    }
)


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
    producer_diagnostics: list = field(default_factory=list)
    leaf_context: click.Context | None = None
    detail_output: str = None
    argv: list = field(default_factory=list)
    ran: bool = False  # a leaf command's callback was invoked
    broken: bool = False  # collecting the response failed
    evidence: dict = field(default_factory=dict)  # facts this invocation proved, kept for an error too

    def collect_step(self, ctx, argv, why, requires_approval):
        if ctx is not None and ctx is self.leaf_context:
            self.next_steps.append((argv, why, requires_approval))


def machine_requested():
    return _active.get() is not None


def detail_destination():
    """Return the destination reserved by this machine invocation, if any."""
    return response.detail_output if (response := _active.get()) is not None else None


def note_command(ctx):
    # The parsed command is the response's identity: contexts a leaf creates (ctx.invoke, ctx.forward) never change it.
    if (response := _active.get()) is not None and not response.ran:
        response.command = ctx.command_path.removeprefix(ctx.find_root().command_path).strip() or TOOL


def _usage_fix(entry, path):
    fix = (
        f"Correct what the message names and rerun; {TOOL}{path} --help lists the commands and options. "
        "Ask the user before changing a value they chose."
    )
    entry.update(fix=fix if len(fix.encode()) <= 256 else fix.replace(TOOL + path, TOOL), requires_approval=False)


def diagnostic(error, *, severity="error"):
    """Convert an exception at the CLI boundary, keeping Click's message and option name."""
    if type(error) is click.ClickException and core.carries_contract(error.__cause__):
        # A command re-raised a stated refusal as Click text: report the refusal itself.
        return core.from_error(error.__cause__, TOOL, severity=severity)
    category, target, message = None, None, None
    if isinstance(error, click.ClickException):
        message = error.format_message()
        if getattr(error, "category", None) not in core.CATEGORIES:
            if isinstance(error, click.UsageError):
                category = "USAGE"
            elif not isinstance(error, CommandError):
                category = "INPUT"
    if isinstance(error, click.BadParameter):
        target = error.param_hint or (error.param.get_error_hint(error.ctx) if error.param else None)
        if isinstance(target, (list, tuple)):
            target = ", ".join(target)
        target = target.strip("'") if target else None
    entry = core.from_error(error, TOOL, message=message, target=target, category=category, severity=severity)
    if (
        isinstance(error, click.UsageError)
        and entry["category"] == "USAGE"
        and not entry.get("reason")
        and not entry.get("fix")
    ):
        ctx = error.ctx or click.get_current_context(silent=True)
        path = ctx.command_path.removeprefix(ctx.find_root().command_path) if ctx else ""
        _usage_fix(entry, path)
    if getattr(error, "vetted", False) and (response := _active.get()) is not None:
        response.evidence.setdefault("vetted", set()).add(entry.get("message"))  # fixed text, safe to publish
    return entry


def warn(error):
    """Report ERROR as a warning of this invocation, in machine mode."""
    if (response := _active.get()) is not None:
        response.diagnostics.append(diagnostic(error, severity="warning"))


def report(entry):
    """Stage an explicit diagnostic from the outer producer, separate from saved result entries."""
    if (response := _active.get()) is not None:
        ctx = click.get_current_context(silent=True)
        if ctx is not None and ctx is response.leaf_context:
            response.producer_diagnostics.append(entry)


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
    # Legacy display or saved advice never becomes a machine action or a display note.
    response.data.pop("next_steps", None)
    if isinstance(response.data.get("next_step"), str):
        # A structured saved preparation remains a fact; a display string does not.
        response.data.pop("next_step")
    pending, response.producer_diagnostics = response.producer_diagnostics, []

    # A plan or result that is not ready stores its structured entries; its texts are display only.
    full = entries if isinstance(entries, dict) else data
    response.data.pop("diagnostics", None)
    response.data.pop("questions", None)
    if isinstance(cut := response.data.get("truncated"), list):
        # The entries are reported whole from the full result; only data fields can be cut.
        response.data["truncated"] = [key for key in cut if key not in ("diagnostics", "questions")]
    stored, asked = full.get("diagnostics") or [], full.get("questions") or []
    ctx = click.get_current_context()
    if error is None and response.command == "data time-basis" and "time_scan_error" in ctx.meta:
        # The saved preview still contains the original question. It no longer applies to this source.
        error, asked = ctx.meta["time_scan_error"], ()
        response.data["status"] = "blocked"
    if error is None and "plan_source_error" in ctx.meta:
        # The plan's source changed before its columns were read: their questions no longer apply.
        error, asked = ctx.meta["plan_source_error"], ()
    # What the command found while collecting a result's evidence; the result's own questions no longer apply.
    if found := ctx.meta.get("result_errors", ()):
        asked = ()
    if error is not None:
        response.diagnostics.append(diagnostic(error))
    if observe:
        if recorded := {key: value for key, value in (("diagnostics", stored), ("questions", asked)) if value}:
            response.data.setdefault("recorded", recorded)
        _observations(response)
        _present(response, ctx)
        return True
    if error is None and stored:
        response.diagnostics.extend(stored)
    response.diagnostics.extend(diagnostic(item) for item in found)
    if error is None and not found:
        response.diagnostics.extend(pending)
    failed = (
        error is not None
        or bool(full.get("errors"))
        or stage in {"blocked", "failed", "partial", "error", "needs_preparation"}
    )
    if failed and not any(item["severity"] == "error" for item in response.diagnostics):
        response.diagnostics.append(
            diagnostic(CommandError(f"The operation ended with status {stage}.", category="INTERNAL"))
        )
    # Questions this invocation asked; unresolved texts are display only and never become questions.
    if isinstance(account := response.data.get("column_account"), dict) and "decisions" in account:
        response.data["column_account"] = {key: value for key, value in account.items() if key != "decisions"}
    for item in decisions.merge(asked):
        response.questions.append(answers.resolve(item, decisions.full(item), ctx, response.argv))
    _observations(response)
    _present(response, ctx)
    return True


def _present(response, ctx):
    """Shape an active family's data before projection (round 8 §4.4)."""
    from . import analyze_payloads, plan_payloads, query_payloads, result_payloads

    if response.command in ("data profile", "data time-basis", "data convert"):
        present = query_payloads.query_data
    elif response.command in plan_payloads.COMMANDS:
        present = plan_payloads.plan_data
    elif response.command in result_payloads.COMMANDS:
        present = result_payloads.result_data
    elif response.command in analyze_payloads.COMMANDS:
        present = analyze_payloads.analyze_data
    else:
        return
    if _control(response):
        return
    try:
        next_steps.check_notes(response.data)
        known_errors = len(ctx.meta.get("result_errors", ()))
        response.data = present(response.command, response.data, ctx)
        if response.command == "data plan":
            from .plan_steps import check_written_plan

            if refusal := check_written_plan(ctx):
                response.diagnostics = [
                    refusal,
                    *(item for item in response.diagnostics if item.get("reason") != "TIME_GRID_PREPARATION_REQUIRED"),
                ]
                response.data = {}
                response.questions.clear()
                return
        if late := ctx.meta.get("result_errors", ())[known_errors:]:
            response.diagnostics.extend(diagnostic(item) for item in late)
            response.questions.clear()
    except Exception:  # noqa: BLE001 - a presentation failure must never retry a completed write
        response.broken = True


def _observations(response):
    for message in response.data.get("notices", ()):
        response.diagnostics.append(diagnostic(CommandError(str(message), category="STATE"), severity="info"))
    return True


def _settle(response, tree):
    """Only a primary local refusal owns an executable fix; only ok offers a continuation."""
    primary = core.primary_error(response.diagnostics)
    competing_time_basis = response.command == "data time-basis" and (
        response.questions or sum(item["severity"] == "error" for item in response.diagnostics) > 1
    )
    diagnostics = []
    for entry in response.diagnostics:
        diagnostic = dict(entry)
        alternative = (
            diagnostic["origin"] == TOOL
            and diagnostic["severity"] == "error"
            and (
                diagnostic.get("reason") in _LIVE_ALTERNATIVES
                or diagnostic.get("reason") == "RESOURCE_LIMIT_EXCEEDED"
                and (diagnostic.get("details") or {}).get("stride_search") == "found"
            )
            and diagnostic.get("fix")
        )
        if alternative:
            diagnostic["requires_approval"] = True
            diagnostic.pop("fix_commands", None)
        elif "fix_commands" in diagnostic:
            if entry is not primary or diagnostic["origin"] != TOOL or competing_time_basis:
                diagnostic.pop("fix_commands")
            else:
                for fix in diagnostic["fix_commands"]:
                    if type(fix.get("requires_approval")) is not bool:
                        raise ValueError("A recovery requires explicit approval semantics.")
                    next_steps.validate_route(tree, fix["argv"], require_json=True)
        diagnostics.append(diagnostic)
    response.diagnostics = diagnostics
    if primary or response.questions or _control(response):
        return []
    if len(response.next_steps) > 1:
        raise ValueError("A producer offered multiple continuations.")
    steps = []
    for argv, why, approval in response.next_steps:
        step = next_steps.step_vector(argv, why, approval)
        next_steps.validate_route(tree, step["argv"], require_json=True)
        steps.append(step)
    return steps


def _finish(response, tree=None):
    """Settle the response and finish it in the core (round 8 §2): any failure after collection is the fallback."""
    try:
        if response.broken:
            raise RuntimeError("the response could not be collected")
        from . import service_payloads

        if response.command in service_payloads.COMMANDS and not _control(response):
            # Errors never reach publish: these commands are shaped here, for every outcome (round 8 §5.1).
            service_payloads.present(response)
        if response.command in (*service_payloads.COMMANDS, "service", "config"):
            service_payloads.sanitize(response)  # a group's usage error can echo a key or session ID
            for entry in response.diagnostics:
                if entry.get("category") == "USAGE" and not entry.get("reason"):
                    _usage_fix(entry, " " + response.command)
        steps = _settle(response, tree)
        next_steps.check_notes(response.data)
        document = core.finish(
            TOOL,
            response.command,
            core.load_registry(PAYLOADS),
            data=response.data,
            diagnostics=response.diagnostics,
            questions=response.questions,
            next_steps=steps,
            control=_control(response),
        )
    except Exception:  # noqa: BLE001 - one valid document whatever the failure
        document = core.internal_response(TOOL, response.command or TOOL)
    if document["diagnostics"][:1] and document["diagnostics"][0].get("reason") == "RESPONSE_CONSTRUCTION_FAILED":
        _explain(response)
    return document


def _control(response):
    """Help, a root or group without a leaf, or a usage error (round 8 §2): never projected and never marked."""
    usage = any(isinstance(item, dict) and item.get("category") == "USAGE" for item in response.diagnostics)
    return not response.ran or usage


def _explain(response):
    """The original reasons on stderr, for a person: best effort, never part of the contract, never fatal."""
    with suppress(Exception):
        for item in response.diagnostics:
            reason = item.get("reason") if isinstance(item, dict) else None
            if isinstance(reason, str) and len(reason) <= 64 and core.REASON.fullmatch(reason):
                print(f"{TOOL}: {reason}", file=sys.stderr)


def _detail_option(ctx, param, value):
    if value and (response := _active.get()) is not None:
        response.detail_output = value


class ContractContext(click.Context):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        note_command(self)

    def invoke(self, callback, *args, **kwargs):
        response = _active.get()
        leaf = callback is getattr(self.command, "callback", None) and not isinstance(self.command, click.Group)
        if response is not None and leaf and not response.ran:
            response.leaf_context = self
            response.ran = True  # the parsed command reached its leaf: not a control response
        record = self.meta.get("record_output")
        if leaf and record and Path(record).exists():
            raise refusal(
                CommandError(f"The record {record} already exists.", target="--record-output"),
                "OUTPUT_OCCUPIED",
                variant="record",
                details={"output_kind": "record"},
            )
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


def _transport(command, args):
    """Find actual transport options without treating a flag-shaped operand as an option."""
    values = {}
    for param, words, operands in option_spans(command, args):
        name = words[0].partition("=")[0]
        if name in {"--json", "--detail-output", "--record-output"}:
            # Explicit unsupported transport switches still get a machine usage error, but never open a path.
            values[name] = operands[0] if param is not None and operands else None
    return values


def machine_options(command, args):
    """Options that request the machine contract; a record or detail file implies JSON."""
    return bool(_transport(command, args))


class ContractGroup(click.Group):
    def main(self, args=None, prog_name=None, complete_var=None, standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        transport = _transport(self, args)
        detail_output = transport.get("--detail-output")
        if not transport:
            return super().main(args, prog_name, complete_var, standalone_mode, **extra)

        response = Response(detail_output=detail_output, argv=args)
        token = _active.set(response)
        step_token = next_steps._collector.set(response.collect_step)
        try:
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
            except Exception:  # noqa: BLE001 - a failure while collecting is a construction failure (round 8 §2)
                response.broken = True
            document = _finish(response, self)
            payload, exit_code = core.render(
                document,
                bound=MAX_STDOUT_BYTES,
                detail_output=response.detail_output,
                keep=("stage",) if "payloads" in document else SUMMARY_KEYS,
                prefix=f"{TOOL}-",
            )
        finally:
            next_steps._collector.reset(step_token)
            _active.reset(token)
        # UTF-8 bytes whatever the console encoding, so the byte bound and the digest hold.
        click.echo(payload.encode("utf-8"))
        if standalone_mode:
            raise SystemExit(exit_code)
        return exit_code
