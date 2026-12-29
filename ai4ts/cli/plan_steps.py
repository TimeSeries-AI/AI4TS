"""Live ingestion-plan handoffs. Neither stored suggestions nor rendered commands authorize an action."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from contextlib import suppress
from pathlib import Path
from stat import S_ISREG

import click

from .. import tsa_cli_core as core
from ..data_protocols.contracts.fingerprints import content_sha256
from ..refusals import refusal
from .agent_contract import detail_destination, diagnostic, report
from .answers import beside
from .next_steps import offer_step, option_value


def _source_option(plan, input_path, results):
    """The verified preview binds the resolved --result (including discovery), never just a path or kind."""
    from ..data_protocols.preparation.composition import SCHEMA as COMPOSITION
    from ..data_protocols.preparation.registry import file_sha256
    from ..data_protocols.temporal.time_basis import _derived
    from ..derived_sources import input_result, result_receipt

    preview = plan["time_preview"]
    binding = preview.get("derived_reference")
    parents = [(key, path) for key, path in results.items() if path is not None]
    source = plan["source"]
    if not parents:
        if not input_path or binding is not None or input_result(input_path):
            return None
        raw = Path(input_path)
        if (
            not raw.is_symlink()
            and raw.is_file()
            and raw.stat().st_size == source["bytes"]
            and file_sha256(raw) == source["sha256"]
        ):
            return option_value("--input", input_path)
        return None
    if len(parents) != 1 or not binding or binding["derived_sha256"] != source["sha256"]:
        return None
    key, path = parents[0]
    root = Path(path).absolute()
    if root.is_symlink() or root != Path(binding["path"]):
        return None
    # A composition and a temporal run use the same callback slot. Only the former can be a parent.
    if key == "temporal_result" and (result_receipt(root) or {}).get("schema") != COMPOSITION:
        return None
    # Bind the verifier to the preview's receipt AND replay its kind's original evidence (plans, sources, row maps).
    # Identical result.json/data.csv alone do not establish that the recommended leaf can reopen this parent.
    verified = _derived(root / "data.csv", plan["roles"], **{key: binding})
    if verified["reference"] == binding:
        return option_value("--result", path)
    return None


def _text(value):
    return isinstance(value, str) and bool(value) and "\0" not in value


def _columns(names):
    """The temporal planner splits on literal commas, without quoting or stripping."""
    return isinstance(names, list) and bool(names) and all(_text(name) and "," not in name for name in names)


def _options(choice, roles):
    """Encode only effective roles and the confirmed choice that the temporal leaf can read back exactly."""
    mode = choice.get("mode")
    if choice.get("operation") != "temporal" or mode not in ("normalize", "regularize", "aggregate"):
        return None
    grid = choice.get("grid") or {}
    if mode == "normalize":
        if grid:
            return None
    elif grid.get("mode", mode) != mode or not _text(grid.get("frequency")):
        return None

    features = roles.get("feature_cols")
    if not _text(roles.get("timestamp_col")) or not _columns(features):
        return None
    args = []
    for flag, value in (
        ("--sample-id", roles.get("sample_id_col")),
        ("--timestamp", roles["timestamp_col"]),
        ("--label", roles.get("label_col")),
        ("--features", ",".join(features)),
        ("--timezone", choice.get("timezone")),
        ("--frequency", grid.get("frequency")),
        ("--origin", grid.get("origin")),
    ):
        if value is not None:
            if not _text(value):
                return None
            args.extend(option_value(flag, value))
    reducers = grid.get("reducers")
    if mode == "aggregate":
        if not isinstance(reducers, dict) or set(reducers) != set(features):
            return None
        if any("=" in name or method not in ("mean", "sum", "last") for name, method in reducers.items()):
            return None
        args.extend(option_value("--reducers", ",".join(f"{name}={method}" for name, method in reducers.items())))
    elif reducers:
        return None
    if drops := grid.get("drop_columns"):
        if not _columns(drops):
            return None
        args.extend(option_value("--drop-columns", ",".join(drops)))
    return args


def _destination(output_path):
    """Choose a fresh sibling, not a dangling link or a path the pending detail file will occupy."""
    detail = detail_destination()
    target = Path(detail).resolve() if detail else None
    name = "temporal-plan"
    while True:
        path = Path(beside({"output_path": output_path}, name))
        if not path.exists() and not path.is_symlink() and not (target and target.is_relative_to(path.resolve())):
            return str(path)
        suffix = path.name.removeprefix("temporal-plan")
        name = f"temporal-plan-{int(suffix[1:]) + 1 if suffix else 2}"


def _preparation(plan, input_path, results, output_path):
    choice = plan["next_step"]
    options = _options(choice, plan["roles"])
    commands = None
    try:
        if options and (source := _source_option(plan, input_path, results)):
            argv = [
                "ai4ts-cli",
                "data",
                "temporal",
                "plan",
                "--mode",
                choice["mode"],
                *source,
                *options,
                *option_value("--output", _destination(output_path)),
                "--json",
            ]
            commands = [core.step(argv, requires_approval=False)]
    except (OSError, ValueError, RuntimeError):
        # Unavailable or changed evidence must not degrade to a raw input or an unverified destination.
        commands = None
    fields = core.reason_fields(
        core.load_registry(Path(__file__).resolve().parents[1] / "reasons.json"),
        "TIME_GRID_PREPARATION_REQUIRED",
        variant="prepare" if commands else "manual",
    )
    return core.diagnostic(
        message="This plan needs the source on an explicit time grid first.",
        fix_commands=commands,
        **fields,
    )


def _identity(path):
    stat = path.lstat()
    if not S_ISREG(stat.st_mode):
        raise ValueError("Expected a regular plan file.")
    return path.resolve(), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _remember_plan(plan, plan_file):
    path = Path(plan_file).absolute()
    try:
        identity = _identity(path)
    except (OSError, ValueError, RuntimeError):
        identity = None
    click.get_current_context().meta["written_ingestion_plan"] = path, identity, content_sha256(plan)


def check_written_plan(ctx):
    """Verify the plan handoff against the written object, not a later digest of whatever occupies its path."""
    from ..data_protocols.preparation.plan_files import read_ingestion_plan

    expected = ctx.meta.get("written_ingestion_plan")
    if expected is None:
        return None
    path, identity, fingerprint = expected
    # Unreadable, malformed or replaced plans all break the same producer binding.
    with suppress(OSError, ValueError, RuntimeError):
        if (
            identity is not None
            and _identity(path) == identity
            and content_sha256(read_ingestion_plan(path)) == fingerprint
            and _identity(path) == identity
        ):
            return None
    return diagnostic(
        refusal(
            ValueError("The newly written ingestion plan no longer matches the plan this invocation produced."),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            details={"plan_kind": "ingestion", "path": "plan.json", "check": "write_binding"},
        )
    )


def after_plan(plan, plan_file, input_path, results, output_path):
    """Called only after the live producer wrote its ingestion plan."""
    if plan["status"] in ("ready", "needs_preparation"):
        _remember_plan(plan, plan_file)
    if plan["status"] == "needs_preparation":
        report(_preparation(plan, input_path, results, output_path))
    elif plan["status"] == "ready":
        offer_step(
            ["ai4ts-cli", "data", "plan-summary", *option_value("--plan", plan_file), "--json"],
            why="Read the saved plan and its recorded decisions without reopening the source.",
            requires_approval=False,
        )
