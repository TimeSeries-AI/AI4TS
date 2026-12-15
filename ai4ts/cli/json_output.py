"""JSON result and exit-code handling shared by data and analysis CLI commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
import sys
import warnings
from pathlib import Path

import click

from ..refusals import shown
from ..tsa_cli_core import step
from .agent_contract import machine_options, machine_requested, publish
from .guidance import presentation, temporal_preparation_argv
from .summaries import encode, inspection_argv, next_steps, summarize


def _set_json(ctx, param, value):
    if value:
        ctx.meta["json_summary"] = True


json_option = click.option(
    "--json", is_flag=True, expose_value=False, callback=_set_json, help="Return a bounded JSON summary"
)


def _set_record(ctx, param, value):
    if value:
        ctx.meta["record_output"] = value
        ctx.meta["json_summary"] = True


record_option = click.option(
    "--record-output",
    type=click.Path(dir_okay=False),
    expose_value=False,
    callback=_set_record,
    help="Write the command's full result record to this new file",
)


def summary_requested():
    return machine_requested() or click.get_current_context().meta.get("json_summary", False)


@contextlib.contextmanager
def cli_diagnostics(*, redirect_stdout=False):
    stdout = contextlib.redirect_stdout(sys.stderr) if redirect_stdout else contextlib.nullcontext()
    with stdout, warnings.catch_warnings():
        seen = set()

        def showwarning(message, category, filename, lineno, file=None, line=None):
            key = (category, str(message))
            if key not in seen:
                seen.add(key)
                sys.stderr.write(warnings.formatwarning(message, category, filename, lineno, line))

        warnings.showwarning = showwarning
        yield


def render_legacy(result, human, command):
    """Keep the legacy JSON document on pipes and show concise facts on terminals."""
    if not human:
        return encode(result)
    lines = [f"Status: {result['status']}"]
    for key in ("plan", "preview", "result", "analysis", "report", "data", "rows", "entity_count"):
        if result.get(key) is not None:
            lines.append(f"  {key}: {result[key]}")
    if isinstance(result.get("methods"), dict):
        lines.extend(f"  {name}: {facts['dependency_status']}" for name, facts in result["methods"].items())
    if isinstance(result.get("entities"), list):
        lines.append(f"  entities: {len(result['entities'])}")
    if result.get("semantic_version"):
        lines.append(f"  semantic version: {result['semantic_version']}")
    if producer := result.get("producer"):
        facts = " ".join(
            f"{key}={producer[key]}" for key in ("package_version", "pandas", "numpy", "code_sha256") if key in producer
        )
        lines.append(f"  producer: {facts}")
    steps = next_steps(result, command)
    for key in ("error", "errors", "unresolved", "notices", "next_steps"):
        items = steps if key == "next_steps" else result.get(key) or []
        if isinstance(items, str):
            items = [items]
        for item in items[:4]:
            lines.append(f"  {key}: {' '.join(str(item).splitlines())[:500]}")
        if len(items) > 4:
            lines.append(f"  {key}: … ({len(items) - 4} more)")
    for diagnostic in result.get("diagnostics", ()):
        if diagnostic.get("reason") == "RESOURCE_LIMIT_EXCEEDED" and diagnostic.get("fix"):
            lines.append(f"  fix: {diagnostic['fix']}")
    if not steps and command[-1:] in (["inspect"], ["capabilities"], ["time-basis"]):
        lines.append("Use --json for details.")
    return "\n".join(lines)


# Statuses whose machine response is an error; human output exits 1 for them too, and 0 otherwise.
FAILED = {"blocked", "failed", "partial", "error", "needs_preparation"}


def emit_json_result(action, *, project=None, files=None, observe=False, usage=False, response_diagnostics=None):
    """Render one command result; OBSERVE marks a command that only displays a saved plan or result.

    USAGE marks a rejected invocation, which exits 2 as in machine mode.
    """
    ctx = click.get_current_context()
    bounded = summary_requested()
    human = not bounded and sys.stdout.isatty()
    command = ctx.command_path.split()[1:]
    log_run = not bounded and command[-1:] == ["run"]
    if log_run:
        click.echo(f"Running {' '.join(command[:-1])} worker…", err=True)
    failure = None
    try:
        with cli_diagnostics(redirect_stdout=True):
            result = action()
            if bounded:
                payload = summarize(
                    result,
                    command,
                    project,
                    ctx.meta.get("record_output"),
                    files,
                    ctx.params,
                    uncut=machine_requested(),
                )
            else:
                payload = render_legacy(presentation(result, ctx.params, summary=human), human, command)
        # The same outcome in both modes; exit 2 is reserved for usage errors.
        code = 2 if usage else 1 if result["status"] in FAILED and not observe else 0
    except Exception as error:  # noqa: BLE001 - report unexpected command failures as a failed JSON summary
        failure = error
        result = {"status": "failed", "error": f"{type(error).__name__}: {shown(error)}"}
        code = 2 if getattr(error, "exit_code", None) == 2 else 1  # as the machine response's category decides
        if bounded:
            payload = summarize(result, command, params=ctx.params, uncut=machine_requested())
        else:
            payload = render_legacy(presentation(result, ctx.params), human, command)
    if machine_requested():
        # Structured entries come from the full result: the bounded summary may truncate them.
        entries = dict(result, diagnostics=response_diagnostics) if response_diagnostics and failure is None else result
        preparation = None
        steps = []
        if result["status"] == "needs_preparation":
            if argv := temporal_preparation_argv(result.get("next_step"), ctx.params):
                preparation = step(argv, requires_approval=False)
        elif (
            result["status"] not in FAILED
            and not result.get("next_steps")
            and (argv := inspection_argv(result, command))
        ):
            steps.append(step(argv, requires_approval=True, why="Continue with the indicated operation."))
        publish(
            json.loads(payload),
            stage=result["status"],
            error=failure,
            entries=entries,
            observe=observe,
            steps=steps,
            preparation=preparation,
        )
        return
    click.echo(payload)
    if log_run:
        config = (
            ("compute.stdout.log", result.get("analysis"))
            if command[0] == "analyze"
            else ("worker.stdout.log", result.get("result") or result.get("partial_evidence"))
        )
        name, root = config
        if root and (log := Path(root) / name).is_file():
            click.echo(f"Worker log: {log}", err=True)
    if code:
        raise click.exceptions.Exit(code)


class JsonCommand(click.Command):
    """Keep option parsing and callback failures in the command's JSON contract."""

    def parse_args(self, ctx, args):
        options = args[: args.index("--")] if "--" in args else args
        if machine_options(options):
            ctx.meta["json_summary"] = True
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as error:
            if machine_requested() or not self.json_errors(ctx):
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message}, usage=True)

    def json_errors(self, ctx):
        return True

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except click.ClickException as error:
            if machine_requested() or not summary_requested():
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message}, usage=isinstance(error, click.UsageError))


class OptionalJsonCommand(JsonCommand):
    """Keep legacy Click parsing for commands with text output."""

    def json_errors(self, ctx):
        return ctx.meta.get("json_summary", False)


class JsonCommandGroup(click.Group):
    """Keep parsing failures in the command JSON contract."""

    command_class = JsonCommand

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except click.ClickException as error:
            if machine_requested():
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message}, usage=isinstance(error, click.UsageError))
