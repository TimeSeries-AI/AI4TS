"""JSON result and exit-code handling shared by data and analysis CLI commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
import sys
import warnings
from pathlib import Path

import click

from .agent_contract import machine_requested, publish
from .guidance import presentation
from .summaries import encode, next_steps, summarize


def _set_json(ctx, param, value):
    if value:
        ctx.meta["json_summary"] = True


json_option = click.option(
    "--json", is_flag=True, expose_value=False, callback=_set_json, help="Return a bounded JSON summary"
)


def _set_detail(ctx, param, value):
    if value:
        ctx.meta["detail_output"] = value
        ctx.meta["json_summary"] = True


detail_option = click.option(
    "--detail-output",
    type=click.Path(dir_okay=False),
    expose_value=False,
    callback=_set_detail,
    help="Write full JSON detail to a new file and emit a JSON summary",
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
    if not steps and command[-1:] in (["inspect"], ["capabilities"], ["time-basis"]):
        lines.append("Use --json for details.")
    return "\n".join(lines)


def emit_json_result(action, *, project=None, files=None, keep_plan_exit=False):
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
                payload = summarize(result, command, project, ctx.meta.get("detail_output"), files, ctx.params)
            else:
                payload = render_legacy(presentation(result, ctx.params, summary=human), human, command)
        status = result["status"]
        code = (
            0
            if keep_plan_exit or status in ("ready", "success")
            else 2
            if status in ("needs_clarification", "needs_preparation", "partial")
            else 1
        )
    except Exception as error:  # noqa: BLE001 - report unexpected command failures as a failed JSON summary
        failure = error
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        code = 1
        if bounded:
            payload = summarize(result, command, params=ctx.params)
        else:
            payload = render_legacy(presentation(result, ctx.params), human, command)
    if machine_requested():
        publish(json.loads(payload), stage=result["status"], error=failure)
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
        if "--json" in options or any(arg.split("=", 1)[0] == "--detail-output" for arg in options):
            ctx.meta["json_summary"] = True
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as error:
            if machine_requested() or not self.json_errors(ctx):
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message})

    def json_errors(self, ctx):
        return True

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except click.ClickException as error:
            if machine_requested() or not summary_requested():
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message})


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
            emit_json_result(lambda: {"status": "failed", "error": message})
