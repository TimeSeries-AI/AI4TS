"""Read-only time preview and explicit time-axis declarations."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from shlex import join

import click

from ..refusals import refusal, stated
from .agent_contract import machine_requested
from .derived_input import derived_result_option, resolve_handoff, resolve_input
from .json_output import JsonCommand, emit_json_result, json_option, record_option, summary_requested
from .next_steps import option_value


def selection_from_options(
    *,
    kind=None,
    saved=None,
    reason=None,
    timezone=None,
    frequency=None,
    origin=None,
    mode=None,
    reducers=None,
    drop_columns=None,
    task=None,
):
    """Build a finite declaration from explicit options, or reuse it unchanged."""
    from ai4ts.data_protocols.temporal.sources import declaration

    if saved is not None:
        guidance = (
            "Pass a time selection declaration (kind, reason, impact_acknowledged and optional context) or the "
            "time_selection object saved by data plan, or drop --time-selection and supply --time-basis and "
            "--time-confirmation directly."
        )
        try:
            selection = declaration(saved)
        except (OSError, ValueError) as error:
            problem = ValueError(f"--time-selection requires a readable JSON object. {guidance}")
            if isinstance(error, OSError) and not isinstance(error, FileNotFoundError):
                raise refusal(
                    problem,
                    "FILE_INACCESSIBLE",
                    variant="restore_access",
                    details={"path": Path(saved).name} if isinstance(saved, (str, Path)) else {},
                ) from error
            raise refusal(
                problem,
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "time_selection", "check": "object"},
            ) from error
        # A declaration has no schema and a saved selection carries its own; any other schema is a mix-up.
        schema = selection.get("schema")
        if "schema" in selection and schema != "timeseries-time-selection-v1":
            if schema == "timeseries-time-preview-v1":
                actual = "a time preview (timeseries-time-preview-v1)"
            elif isinstance(schema, str):
                actual = f"schema {schema!r}"
            else:
                actual = "a JSON object with a non-string schema"
            raise refusal(
                ValueError(f"--time-selection received {actual}, not a time selection. {guidance}"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "time_selection", "check": "schema"},
            )
        if "schema" not in selection and "kind" not in selection:
            raise refusal(
                ValueError(f"--time-selection received a JSON object with no schema and no kind. {guidance}"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "time_selection", "check": "schema"},
            )
        options = {
            "--time-basis": kind,
            "--time-confirmation": reason,
            "--timezone": timezone,
            "--frequency": frequency,
            "--origin": origin,
            "--grid-mode": mode,
            "--reducers": reducers,
            "--drop-columns": drop_columns,
        }
        conflicts = [option for option, value in options.items() if value is not None]
        if conflicts:
            raise click.UsageError(
                f"Remove {', '.join(conflicts)} to reuse --time-selection. "
                "To change the choice, drop --time-selection and supply --time-basis and --time-confirmation."
            )
        return selection

    origin = "epoch" if origin is None else origin
    mode = "regularize" if mode is None else mode
    reducers = reducers_from_option(reducers)
    drop_columns = drop_columns.split(",") if drop_columns else None
    grid = None
    if kind == "regular_grid":
        grid = {
            "mode": mode,
            "frequency": frequency,
            "origin": origin,
            "reducers": reducers,
            "drop_columns": drop_columns,
        }
    elif (
        frequency is not None
        or reducers is not None
        or drop_columns is not None
        or origin != "epoch"
        or mode != "regularize"
    ):
        raise stated(
            ValueError("Grid options require an explicit regular_grid choice"),
            "Rerun with --time-basis regular_grid and the actual --time-confirmation.",
            requires_approval=False,
        )
    return {
        "kind": kind,
        "reason": reason,
        "impact_acknowledged": bool(reason),
        "timezone": timezone,
        "grid": grid,
        "context": {"task": task},
    }


def reducers_from_option(value):
    """Parse the same explicit unique feature=method pairs as temporal plan."""
    if value is None:
        return None
    pairs = [pair.split("=") for pair in value.split(",")]
    if any(len(pair) != 2 for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
        raise stated(
            ValueError("reducers must be unique feature=method pairs"),
            "Use --reducers FEATURE=mean,OTHER_FEATURE=last with distinct column names.",
            requires_approval=False,
        )
    return dict(pairs)


@click.command(
    name="time-basis",
    cls=JsonCommand,
    help="Preview one source's time facts and candidate grid; no data production",
)
@json_option
@record_option
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@click.option("--features", help="Comma-separated confirmed measurement columns")
@click.option("--label", help="Confirmed label column")
@click.option("--timezone", help="IANA timezone for naive timestamps")
@click.option("--frequency", help="Positive integer seconds/minutes/hours, e.g. 5min")
@click.option("--origin", default="epoch", help="Grid anchor as epoch or a timestamp with a UTC offset")
@click.option(
    "--grid-mode",
    "mode",
    type=click.Choice(["regularize", "aggregate"]),
    default="regularize",
    help="Place readings on a regular grid or aggregate them into intervals",
)
@click.option("--reducers", help="Explicit feature=mean|sum|last pairs, comma separated")
@click.option("--drop-columns", help="Comma-separated non-role metadata columns to exclude")
@derived_result_option("temporal_result", "reshape_result", "merge_result")
def time_basis(**args):
    """Show time structure and coverage for a candidate grid."""

    from ai4ts.data_protocols.temporal.time_basis import _PreviewScan, preview_time_basis

    scan = _PreviewScan() if machine_requested() else None
    results = {key: args[key] for key in ("temporal_result", "reshape_result", "merge_result")}
    supplied = [
        ("--" + flag.replace("_", "-"), args[flag])
        for flag in ("sample_id", "timestamp", "features", "label", "timezone")
        if args[flag] is not None
    ]

    def action():
        from ai4ts.data_protocols.contracts.fingerprints import content_sha256

        notices = resolve_handoff(args["input_path"], results)
        input_path = resolve_input(args["input_path"], **results)

        roles = {"feature_cols": args["features"].split(",")} if args["features"] is not None else None
        for flag, key in (
            ("sample_id", "sample_id_col"),
            ("timestamp", "timestamp_col"),
            ("label", "label_col"),
        ):
            if args[flag] is not None:
                roles = dict(roles or {}, **{key: args[flag]})
        value = preview_time_basis(
            input_path,
            roles,
            timezone=args["timezone"],
            frequency=args["frequency"],
            origin=args["origin"],
            mode=args["mode"],
            reducers=reducers_from_option(args["reducers"]),
            drop_columns=(args["drop_columns"].split(",") if args["drop_columns"] else None),
            _scan=scan,
            **results,
        )
        if scan is not None:
            meta = click.get_current_context().meta
            meta["time_scan_verified"] = scan.verified
            if scan.sha256 and not scan.verified and value["status"] != "blocked":
                meta["time_scan_error"] = refusal(
                    ValueError("Source changed during time preview"),
                    "SOURCE_CHANGED",
                    variant="during_read",
                    message="The source could not be verified after the time scan.",
                    details={"check": "during_read", "stage": "time-basis"},
                )
        account = value.get("source", {}).get("column_account")
        if account:
            notices = dict(notices, column_account=account)
            if value["status"] == "needs_clarification" and account["questions"]:
                value["unresolved"] = account["questions"]
                from ai4ts.decisions import merge

                value["questions"] = merge([*account.get("decisions", ()), *value.get("questions", ())])
        if notices:
            value.pop("sha256")
            value.update(notices)
            value["sha256"] = content_sha256(value)
        budget_blocked = value["status"] == "blocked" and any(
            entry.get("reason") == "RESOURCE_LIMIT_EXCEEDED" and "limit" in entry.get("details", {})
            for entry in value.get("diagnostics", ())
        )
        if summary_requested() and results["temporal_result"] and args["frequency"] and budget_blocked:
            retry = ["ai4ts-cli", "data", "time-basis", "--result", results["temporal_result"]]
            for name, operand in supplied:
                retry.extend([name, operand])
            # Preserve the historical display string and signature even when no live fix is safe.
            value.pop("sha256")
            retry.append("--json")
            value["next_steps"] = [join(retry)]
            value["sha256"] = content_sha256(value)
        return value

    def response_diagnostics(value):
        """Only the live response can offer a retry, after the record has been written."""
        from ..tsa_cli_core import step

        entries = value.get("diagnostics", [])
        parent = results["temporal_result"]
        if not parent or not args["frequency"] or not _retryable_grid(value, scan, parent):
            return entries
        argv = ["ai4ts-cli", "data", "time-basis", *option_value("--result", parent)]
        for name, operand in supplied:
            if not operand:
                return entries
            argv.extend(option_value(name, operand))
        # The scope-limit refusal requires approval even for this narrower preview.
        retry = step([*argv, "--json"], requires_approval=True)
        return [dict(entries[0], fix_commands=[retry])]

    emit_json_result(action, project=_time_summary, response_diagnostics=response_diagnostics)


def _retryable_grid(value, scan, parent):
    """Match the exact projection refusal and recheck the verified handoff, not its saved prose."""
    if (
        scan is None
        or not scan.verified
        or not scan.grid_limit
        or value["status"] != "blocked"
        or value.get("questions")
        or value.get("unresolved")
        or len(value["errors"]) != 1
        or len(value.get("diagnostics", ())) != 1
    ):
        return False
    entry = value["diagnostics"][0]
    reference = value.get("derived_reference", {})
    if (
        entry.get("reason") != "RESOURCE_LIMIT_EXCEEDED"
        or entry.get("details") != scan.grid_limit
        or entry.get("severity") != "error"
        or entry.get("origin") != "ai4ts-cli"
        or scan.sha256 != value.get("source", {}).get("sha256")
        or scan.sha256 != reference.get("derived_sha256")
        or str(Path(parent).absolute()) != reference.get("path")
    ):
        return False
    from ai4ts.data_protocols.temporal.results import temporal_context

    try:
        temporal_context(reference, Path(parent) / "data.csv")
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return False
    return True


def _support_summary(features):
    return {
        name: {**facts, "missing_rate": facts["missing"] / max(1, facts["finite"] + facts["missing"])}
        for name, facts in features.items()
    }


def _time_summary(value):
    entities = value["entities"]
    steps = {entity["regular_step_seconds"] for entity in entities}
    summary = dict(
        entity_count=len(entities),
        regular_step_seconds=next(iter(steps)) if len(steps) == 1 else None,
        duplicate_row_count=sum(len(entity["duplicate_rows"]) for entity in entities),
        reversed_row_count=sum(len(entity["reversed_rows"]) for entity in entities),
        **value,
    )
    if value.get("source"):
        summary["source"] = {key: value["source"][key] for key in ("sha256", "bytes", "rows")}
        if value["status"] == "needs_clarification":
            summary["source"]["candidates"] = value["source"]["candidates"]
    summary["entities"] = [
        {
            "entity": entity["entity"],
            "row_count": len(entity["rows"]),
            "interval_seconds": entity["interval_seconds"],
            "regular_step_seconds": entity["regular_step_seconds"],
            "missing_time_points": entity["missing_time_points"],
            "duplicate_row_count": len(entity["duplicate_rows"]),
            "reversed_row_count": len(entity["reversed_rows"]),
        }
        for entity in entities
    ]
    summary["finite_support"] = _support_summary(value["finite_support"])
    if value["grid"] is not None:
        summary["grid"] = dict(value["grid"], features=_support_summary(value["grid"]["features"]))
    if value.get("inherited_split"):
        del summary["inherited_split"]
        summary["inherited_split_available"] = True
    return summary
