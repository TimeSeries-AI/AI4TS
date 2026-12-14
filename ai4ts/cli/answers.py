"""Turn a question's recorded actions into commands of the invocation that asked (tsa-cli/1 answers).

Commands in answers carry forward the invocation's declarations, name fresh outputs, and never contain a setting
that a choice sets. A question whose actions cannot be expressed as arguments keeps no answer: it is user-guided.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from pathlib import Path

import click

from .. import tsa_cli_core as core

TOOL = "ai4ts-cli"
RUN = {"compose": ("data", "compose"), "reshape plan": ("data", "reshape", "plan")}
# A command run for another command's source starts from that source and a fresh destination.
RUN_INPUT = {"compose": "sources", "reshape plan": "input_path"}
RUN_OUTPUT = {"compose": "composed", "reshape plan": "reshape-plan"}
INPUTS = ("input_path", "sources", "file")
# Declarations of the asking command carried into another command, by the target's parameter of the same meaning.
CARRY = {
    "compose": {"sample_id": "sample_id", "timezone": "timezone", "timestamp": "timestamp_column"},
    "reshape plan": {"sample_id": "sample_id", "timezone": "timezone", "timestamp": "timestamp"},
}
# The target cannot run without one of these: compose needs a time source.
NEEDS = {"compose": ("date_parts", "timestamp_column")}
OUTPUTS = ("output", "output_path", "record_output")
ACTIONS = {"args", "argv", "supply", "edit"}


class Unresolved(Exception):
    """An action cannot be expressed as arguments of the command it names."""


def fresh(value):
    """The first destination that does not exist: VALUE, then VALUE-2, VALUE-3, ... before any file suffix."""
    path = Path(value)
    if not path.exists():
        return str(value)
    suffix = path.suffix if path.is_file() else ""
    stem = path.name[: len(path.name) - len(suffix)]
    match = re.fullmatch(r"(.*)-(\d+)", stem)
    base, number = (match[1], int(match[2])) if match else (stem, 1)
    while True:
        number += 1
        candidate = path.with_name(f"{base}-{number}{suffix}")
        if not candidate.exists():
            return str(candidate)


def beside(params, name):
    """A new destination NAME next to the asking command's own output, or in the working directory."""
    output = next((params[key] for key in ("output", "output_path") if params.get(key)), None)
    return fresh(Path(output).parent / name if output else name)


def _param(command, name):
    for param in command.params:
        if param.name == name and isinstance(param, click.Option):
            return param
    raise Unresolved(name)


def _flag(param):
    return next((opt for opt in param.opts if opt.startswith("--") and "_" not in opt), param.opts[0])


def _args(command, settings):
    args = []
    for name, value in settings.items():
        if value is None:
            continue
        param = _param(command, name)
        if param.is_flag:
            args += [_flag(param)] if value is True else []
        else:
            args += [_flag(param), *map(str, value if isinstance(value, (list, tuple)) else [value])]
    return args


def _without(argv, command, names):
    """ARGV without the options NAMES of COMMAND, so that an answer never repeats a setting a choice makes.

    NAMES maps a parameter to the value being set, or is a collection of parameters. A repeatable option with
    several values (``--reading COLUMN RULE``) loses only the occurrence for the same first value; other
    repeatable options keep every occurrence, so declarations already made are carried forward.
    """
    keys = names if isinstance(names, dict) else dict.fromkeys(names)
    widths, only = {}, {}
    for param in command.params:
        if param.name not in keys or not isinstance(param, click.Option):
            continue
        if param.multiple and param.nargs == 1:
            continue
        value = keys[param.name]
        for opt in (*param.opts, *param.secondary_opts):
            widths[opt] = 0 if param.is_flag else param.nargs
            if param.multiple and isinstance(value, (list, tuple)) and value:
                only[opt] = str(value[0])
    kept, index = [], 0
    while index < len(argv):
        token = argv[index]
        name, inline, first = token.partition("=")
        if token == "--":
            kept += argv[index:]
            break
        if name in widths:
            # `--opt=A B` holds the first value inline and the others after it; `--opt A B` holds them all after it.
            width = widths[name] if inline else 1 + widths[name]
            values = [first, *argv[index + 1 : index + width]] if inline else argv[index + 1 : index + width]
            if name not in only or values[:1] == [only[name]]:
                index += max(width, 1)
                continue
        kept.append(token)
        index += 1
    return kept


def _invocation(command, argv):
    """The asking invocation with fresh outputs, without its detail file, and with --json."""
    outputs = {opt for param in command.params if param.name in OUTPUTS for opt in param.opts}
    kept, index = [TOOL], 0
    while index < len(argv):
        token = argv[index]
        name, _, inline = token.partition("=")
        width = 1 if inline else 2
        if name == "--detail-output":
            index += width
            continue
        if name in outputs and (inline or index + 1 < len(argv)):
            kept += [name, fresh(inline or argv[index + 1])]
            index += width
            continue
        kept.append(token)
        index += 1
    # One terminal --json, so that answers add their arguments before it.
    return [*(token for token in kept if token != "--json"), "--json"]


def _run(ctx, argv, name, settings, source_param=None):
    """The base command of NAME for this invocation, without what SETTINGS (parameter to value) declare again.

    SOURCE_PARAM names the parameter whose file the answer reads, such as "future"; by default, the invocation's input.
    """
    target = ctx.find_root().command
    for part in RUN[name]:
        if not isinstance(target, click.Group) or part not in target.commands:
            raise Unresolved(name)
        target = target.commands[part]
    if ctx.command is target:
        return target, _without(_invocation(target, argv), target, settings)
    source = (
        ctx.params.get(source_param)
        if source_param
        else next((ctx.params[key] for key in INPUTS if ctx.params.get(key)), None)
    )
    if not source:
        raise Unresolved("source")
    option = _flag(_param(target, RUN_INPUT[name]))
    sources = [source] if isinstance(source, (str, Path)) else list(source)
    if any(_derived(item) for item in sources):
        # A saved result keeps its sources, roles and units in its receipt; reading its data.csv as raw loses them.
        raise Unresolved("derived source")
    # Declarations already made stay made, unless the answer itself sets them (a choice may set a time source).
    carried = {
        mapped: ctx.params[asked]
        for asked, mapped in CARRY.get(name, {}).items()
        if ctx.params.get(asked)
        and mapped not in settings
        and not (mapped in NEEDS.get(name, ()) and _sets_any(name, settings))
    }
    if NEEDS.get(name) and not _sets_any(name, {**settings, **carried}):
        raise Unresolved("time source")
    return target, [
        TOOL,
        *RUN[name],
        *(part for item in sources for part in (option, str(item))),
        _flag(_param(target, "output")),
        beside(ctx.params, RUN_OUTPUT[name]),
        *(part for key, value in carried.items() for part in (_flag(_param(target, key)), str(value))),
        "--json",
    ]


def _derived(path):
    """Whether PATH is, or may be, the data.csv of a saved result: a receipt that cannot be read still counts."""
    source = Path(path).resolve()
    return source.name == "data.csv" and os.path.lexists(source.parent / "result.json")


def _sets_any(name, settings):
    return any(key in settings for key in NEEDS.get(name, ()))


def _with(base, extra):
    """BASE with EXTRA arguments before its final --json."""
    return [*base[:-1], *extra, base[-1]] if base and base[-1] == "--json" else [*base, *extra]


def _supply(command, name, value_type):
    return {"option": _flag(_param(command, name)), "value_type": value_type}


def _key(value):
    return json.dumps(value, sort_keys=True, default=str)


def resolve(question, full, ctx, argv):
    """QUESTION with an answer and per-choice actions for this invocation, or user-guided when they cannot be built."""
    if full is None:
        return question
    command = ctx.command
    try:
        actions = {_key(item.get("value")): item.get("action") for item in full.get("choices", ())}
        choices, settled = [], {}
        for item in question.get("choices", ()):
            shown = {key: item[key] for key in ("label", "evidence") if key in item}
            action = actions.get(_key(item.get("value"))) or {}
            settings = action.get("set", {})
            supply = action.get("supply")
            if "run" in action:
                try:
                    target, base = _run(
                        ctx,
                        argv,
                        action["run"],
                        {**settings, **({supply: None} if supply else {})},
                        action.get("input"),
                    )
                except Unresolved:
                    # No action: the user acts outside this invocation, for example from the original sources.
                    choices.append(core.choice(item["value"], **shown))
                    continue
                extra = {"supply": _supply(target, supply, action["value_type"])} if supply else {}
                choices.append(core.choice(item["value"], argv=_with(base, _args(target, settings)), **shown, **extra))
            elif settings:
                choices.append(core.choice(item["value"], args=_args(command, settings), **shown))
                settled.update(dict.fromkeys(settings))
            elif supply:
                choices.append(
                    core.choice(item["value"], supply=_supply(command, supply, action["value_type"]), **shown)
                )
                settled[supply] = None
            else:
                choices.append(core.choice(item["value"], **shown))
        if choices and not any(ACTIONS & choice.keys() for choice in choices):
            return question  # no choice runs anything: the user answers outside the tools
        spec = full.get("answer") or {}
        if choices:
            answer = core.answer("choose", _without(_invocation(command, argv), command, settled))
        elif "run" in spec:
            target, base = _run(
                ctx, argv, spec["run"], {**spec.get("set", {}), spec["supply"]: None}, spec.get("input")
            )
            answer = core.answer(
                "supply",
                _with(base, _args(target, spec.get("set", {}))),
                **_supply(target, spec["supply"], spec["value_type"]),
            )
        elif "supply" in spec:
            base = _without(_invocation(command, argv), command, [spec["supply"]])
            answer = core.answer("supply", base, **_supply(command, spec["supply"], spec["value_type"]))
        else:
            return question
    except Unresolved:
        return question
    return {**question, **({"choices": choices} if choices else {}), "answer": answer}
