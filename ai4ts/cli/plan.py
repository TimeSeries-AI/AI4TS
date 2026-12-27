"""Write source-bound ingestion plans without preparing model data."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path

import click

from ..refusals import refusal, shown, stated
from .agent_contract import machine_requested
from .derived_input import derived_result_option, resolve_handoff, resolve_input
from .json_output import (
    JsonCommand,
    OptionalJsonCommand,
    cli_diagnostics,
    emit_json_result,
    json_option,
    summary_requested,
)
from .time_basis import selection_from_options


class TimePlanCommand(OptionalJsonCommand):
    """Use JSON parsing failures only for the new opt-in time options."""

    def parse_args(self, ctx, args):
        flags = {
            "--time-basis",
            "--time-selection",
            "--time-confirmation",
            "--timezone",
            "--frequency",
            "--origin",
            "--grid-mode",
            "--reducers",
            "--drop-columns",
            "--result",
        }
        ctx.meta["time_plan"] = any(item.split("=", 1)[0] in flags for item in args)
        return super().parse_args(ctx, args)

    def json_errors(self, ctx):
        return super().json_errors(ctx) or ctx.meta["time_plan"]


@click.command(
    name="plan",
    cls=TimePlanCommand,
    help="Plan task data roles, splits, and windows without producing tensors",
)
@json_option
@click.option("--input", "input_path", type=click.Path(exists=True), help="Input CSV file path")
@click.option(
    "--output", "output_path", required=True, type=click.Path(), help="New directory for the plan and preview"
)
@click.option(
    "--task",
    required=True,
    type=click.Choice(
        ["imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation"]
    ),
    help="Select the task for data preparation",
)
@click.option("--sample-id", default=None, help="Confirmed entity column")
@click.option("--timestamp", default=None, help="Confirmed timestamp column")
@click.option("--features", default=None, help="Confirmed comma-separated ordered numeric features")
@click.option("--label", default=None, help="Confirmed label column")
@click.option(
    "--split-policy",
    type=click.Choice(["entity", "chronological", "row_order", "entity_chronological"]),
    help="Choose how to divide rows or entities into data splits; chronological cuts all series at the same times",
)
@click.option(
    "--untrained-series",
    type=click.Choice(["test-only", "leave-out"]),
    help="Use of series without a training window in a chronological forecasting plan of several series",
)
@click.option("--window-size", default=None, help="Positive observation count or exact duration, e.g. 24h")
@click.option("--window-stride", type=click.IntRange(min=1), help="Forecast start interval in observations (default 1)")
@click.option("--window-phase", type=click.Choice(["split", "aligned"]), help="Forecast start grid (default split)")
@click.option("--n-pred-steps", default=None, help="Forecast horizon in observations or an exact duration, e.g. 24h")
@click.option("--target-features", default=None, help="Comma-separated ordered forecast targets from --features")
@click.option(
    "--covariates", type=click.Path(exists=True, dir_okay=False), help="JSON declaration of forecast covariates"
)
@click.option(
    "--covariate",
    "covariate",
    type=(str, str),
    multiple=True,
    metavar="COLUMN RULE",
    help="Covariate declaration of COLUMN as a JSON rule with role and kind; repeatable",
)
@click.option(
    "--rows-are-time",
    is_flag=True,
    help="Declare that rows are in time order at a regular interval, without a clock",
)
@click.option("--n-clusters", type=int, default=None, help="Number of clusters (at least 2)")
@click.option(
    "--clustering-model",
    type=click.Choice(["VaDER", "CRLI"]),
    default="VaDER",
    help="Choose the clustering model for the plan (default VaDER)",
)
@click.option(
    "--anomaly-rate", type=float, default=None, help="Expected fraction of anomalies, strictly between 0 and 1"
)
@click.option("--allow-irregular", is_flag=True, help="Allow irregular timestamps for observation-based windows")
@derived_result_option("temporal_result", "reshape_result", "merge_result")
@click.option(
    "--time-basis",
    type=click.Choice(["observation_index", "regular_grid"]),
    help="Define steps by observation order or a regular time grid",
)
@click.option(
    "--time-selection",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON file containing a time selection declaration or saved time_selection object",
)
@click.option("--time-confirmation", help="Brief confirmed choice and understood consequences")
@click.option(
    "--timezone",
    help="UTC, when the clock's naive timestamps are UTC; with a time-grid option, the zone of naive timestamps",
)
@click.option("--frequency", help="Positive integer seconds/minutes/hours, e.g. 5min")
@click.option("--origin", help="Grid anchor as epoch or a timestamp with a UTC offset")
@click.option(
    "--grid-mode",
    type=click.Choice(["regularize", "aggregate"]),
    help="Place readings on a regular grid or aggregate them into intervals",
)
@click.option("--reducers", help="Explicit feature=mean|sum|last pairs, comma separated")
@click.option("--drop-columns", help="Comma-separated non-role metadata columns to exclude")
@cli_diagnostics()
def data_plan(
    input_path,
    output_path,
    task,
    sample_id,
    timestamp,
    features,
    label,
    split_policy,
    window_size,
    n_pred_steps,
    target_features,
    n_clusters,
    clustering_model,
    anomaly_rate,
    allow_irregular,
    temporal_result=None,
    reshape_result=None,
    time_basis=None,
    time_selection=None,
    time_confirmation=None,
    timezone=None,
    frequency=None,
    origin=None,
    grid_mode=None,
    reducers=None,
    drop_columns=None,
    merge_result=None,
    window_stride=None,
    window_phase=None,
    covariates=None,
    covariate=(),
    rows_are_time=False,
    untrained_series=None,
):
    """Write a new plan directory; aliases remain suggestions until roles are declared."""
    if anomaly_rate is not None and not math.isfinite(anomaly_rate):
        raise refusal(ValueError("--anomaly-rate must be finite."), "ANOMALY_RATE_INVALID", variant="correct")
    if window_stride is not None and task != "forecasting":
        raise refusal(
            click.UsageError(
                "--window-stride is only supported for forecasting. Remove --window-stride for this task."
            ),
            "RESOURCE_OPTIONS_INVALID",
            variant="rerun",
            details={"option": "--window-stride"},
        )
    if window_phase is not None and task != "forecasting":
        raise refusal(
            click.UsageError("--window-phase is only supported for forecasting. Remove --window-phase for this task."),
            "RESOURCE_OPTIONS_INVALID",
            variant="rerun",
            details={"option": "--window-phase"},
        )
    if rows_are_time and timestamp is not None:
        raise _options_invalid(
            "--rows-are-time declares that there is no clock. Omit it or --timestamp.", "rows_are_time"
        )
    roles = (
        {
            "sample_id_col": sample_id,
            "timestamp_col": timestamp,
            "label_col": label,
            "feature_cols": [c.strip() for c in features.split(",")] if features is not None else None,
        }
        if any(item is not None for item in (features, sample_id, timestamp, label))
        else None
    )
    if reshape_result is not None or merge_result is not None:
        roles = {
            key: value
            for key, value in (("sample_id_col", sample_id), ("timestamp_col", timestamp), ("label_col", label))
            if value is not None
        }
        if features is not None:
            roles["feature_cols"] = [c.strip() for c in features.split(",")]
        roles = roles or None
    # --timezone alone declares how this plan reads a naive clock; with a time representation it is part of that.
    time_requested = (
        any(
            item is not None
            for item in (
                time_basis,
                time_selection,
                time_confirmation,
                frequency,
                reducers,
                drop_columns,
            )
        )
        or origin not in (None, "epoch")
        or grid_mode not in (None, "regularize")
    )
    if rows_are_time and time_requested:
        raise _options_invalid(
            "--rows-are-time declares that there is no clock; a time basis or grid needs one. Omit one of them.",
            "rows_are_time",
        )
    results = {"temporal_result": temporal_result, "reshape_result": reshape_result, "merge_result": merge_result}
    try:
        handoff = resolve_handoff(input_path, results)
    except (click.ClickException, OSError, ValueError) as error:
        if machine_requested():
            raise
        message = error.format_message() if isinstance(error, click.ClickException) else shown(error)
        return emit_json_result(
            lambda: {"status": "failed", "error": message}, usage=isinstance(error, click.UsageError)
        )

    def make_plan(selection=None):
        source = resolve_input(input_path, **results)
        try:
            from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
            from ai4ts.data_protocols.preparation.sampling import _PlanDescription
        except ImportError as error:
            raise stated(
                click.ClickException("Installed AI4TS lacks ingestion plans; install matching packages"),
                "Use an installation providing the required AI4TS data plan capability; user approves installation or version change.",
                requires_approval=True,
            ) from error
        description = _PlanDescription()
        plan = create_ingestion_plan(
            source,
            task,
            _description=description,
            roles=roles,
            split_policy=split_policy,
            window_size=window_size,
            window_stride=window_stride,
            window_phase=window_phase,
            horizon=n_pred_steps,
            targets=[c.strip() for c in target_features.split(",")] if target_features else None,
            n_clusters=n_clusters,
            clustering_model=clustering_model,
            anomaly_rate=anomaly_rate,
            allow_irregular=allow_irregular,
            time_selection=selection,
            covariates=_covariates(covariates, covariate),
            timezone=None if time_requested else timezone,
            untrained_series=untrained_series,
            **({"rows_are_time": True} if rows_are_time else {}),
            **results,
        )
        return plan, description, handoff

    def write_plan(selection=None):
        plan, description, notices = make_plan(selection)
        written = save_plan(plan, output_path, description)
        if machine_requested():
            from .plan_steps import after_plan

            if description.cadence_choice:
                # Only the live choice needs approval. Keep the original signed diagnostic intact.
                (decision,) = written["diagnostics"]
                written["diagnostics"] = [dict(decision, requires_approval=True)]
            after_plan(plan, written["plan"], input_path, results, output_path)
        return dict(written, **notices)

    if time_requested or merge_result is not None:

        def action():
            selection = (
                selection_from_options(
                    kind=time_basis,
                    saved=time_selection,
                    reason=time_confirmation,
                    timezone=timezone,
                    frequency=frequency,
                    origin=origin,
                    mode=grid_mode,
                    reducers=reducers,
                    drop_columns=drop_columns,
                    task=task,
                )
                if time_requested
                else None
            )
            return write_plan(selection)

        return emit_json_result(action)

    if summary_requested() or covariates is not None or covariate:
        return emit_json_result(write_plan)

    try:
        plan, description, notices = make_plan()
    except click.UsageError as error:
        if temporal_result is None and reshape_result is None:
            raise
        message = error.format_message()
        return emit_json_result(lambda: {"status": "failed", "error": message}, usage=error.exit_code == 2)

    def write_legacy_plan():
        from ai4ts.data_protocols.preparation.plan_files import write_ingestion_plan

        output = write_ingestion_plan(plan, output_path, legacy=True, description=description)
        return dict(
            status=plan["status"],
            plan=str(output / "plan.json"),
            unresolved=plan["unresolved"],
            errors=plan["errors"],
            questions=plan.get("questions", []),
            diagnostics=plan.get("diagnostics", []),
            **description,
            **notices,
        )

    return emit_json_result(write_legacy_plan)


def _options_invalid(message, check):
    return refusal(click.UsageError(message), "PLAN_OPTIONS_INVALID", variant=check, details={"check": check})


def _covariates(path, pairs):
    """Covariate declarations from --covariates FILE and repeated --covariate COLUMN RULE; a column named twice is refused."""
    import json

    from ai4ts.data_protocols.temporal.sources import declaration

    if path is None and not pairs:
        return None
    value = declaration(path) if path is not None else {}
    for column, text in pairs:
        if column in value:
            raise _options_invalid(
                f"Column {column!r} has more than one covariate declaration in --covariate and --covariates.",
                "duplicate_covariate",
            )
        try:
            rule = json.loads(text)
        except ValueError as error:
            raise _options_invalid(f"The --covariate rule of {column!r} is not JSON: {error}.", "covariate") from error
        if not isinstance(rule, dict):
            raise _options_invalid(f"The --covariate rule of {column!r} must be a JSON object.", "covariate")
        value[column] = rule
    return value


def save_plan(plan, output_path, description):
    """Create a new plan directory and return its bounded JSON summary."""
    from ai4ts.data_protocols.preparation.plan_files import write_ingestion_plan

    output = write_ingestion_plan(plan, output_path, description=description)
    click.get_current_context().meta["plan_status"] = plan["status"]
    if summary_requested():
        return dict(
            _plan_summary(plan, output / "plan.json"),
            preview=str(output / "preview.md"),
            questions=plan.get("questions", []),
            diagnostics=plan.get("diagnostics", []),
            **description,
        )
    return {
        "status": plan["status"],
        "plan": str(output / "plan.json"),
        "preview": str(output / "preview.md"),
        "unresolved": plan["unresolved"],
        "errors": plan["errors"],
        "questions": plan.get("questions", []),
        "diagnostics": plan.get("diagnostics", []),
        "time_selection": plan.get("time_selection"),
        "next_step": plan.get("next_step"),
        **description,
    }


def _plan_summary(plan, path):
    request = plan["request"]
    fields = ("window_size", "window_stride", "window_phase", "horizon", "targets")
    parameters = plan.get("parameters") or {}
    summary = {
        "status": plan["status"],
        "plan": str(path),
        "plan_version": plan["version"],
        "plan_sha256": plan["sha256"],
        "task": request["task"],
        "split_policy": request["split_policy"],
        "source_rows": (plan.get("source") or {}).get("rows"),
        "unknown_future_windows": (plan.get("preview") or {}).get("full", {}).get("unknown_future_windows"),
        "windows": {role: facts["windows"] for role, facts in (plan.get("preview") or {}).items()},
        "parameters": {key: parameters[key] for key in fields if key in parameters},
        "errors": plan["errors"],
        "unresolved": plan["unresolved"],
        "time_selection": plan.get("time_selection"),
        "next_step": plan.get("next_step"),
    }
    split = plan.get("split") or {}
    if cutoffs := split.get("cutoffs"):
        without = {role: facts.get("series_without_windows") for role, facts in plan["preview"].items()}
        summary["shared_split"] = {
            "validation_start": cutoffs["val"],
            "test_start": cutoffs["test"],
            "without_windows": [
                {"role": role, "series": names[:20], "series_total": len(names)}
                for role, names in without.items()
                if names
            ],
            **(
                {"left_out": split["left_out"][:20], "left_out_total": len(split["left_out"])}
                if "left_out" in split
                else {}
            ),
        }
    # A displayed plan shows its recorded entries as observations; only the invocation that asks lifts questions.
    if recorded := {key: plan[key] for key in ("diagnostics", "questions") if plan.get(key)}:
        summary["recorded"] = recorded
    declaration = request.get("covariates")
    if isinstance(declaration, dict):
        declared = {name: item for name, item in declaration.items() if isinstance(item, dict)}
        summary["covariate_roles"] = {
            name: item["role"] for name, item in declared.items() if isinstance(item.get("role"), str)
        }
        # Kept beside the roles, so the summary's roles keep their shape; the JSON payload joins them.
        summary["covariate_kinds"] = {
            name: item["kind"]
            for name, item in declared.items()
            if isinstance(item.get("role"), str) and isinstance(item.get("kind"), str)
        }
    if request.get("rows_are_time") is True:
        summary["rows_are_time"] = True
    return summary


@click.command("plan-summary", cls=JsonCommand, help="Summarize a saved ingestion plan without reading its source")
@json_option
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Saved ingestion plan JSON file",
)
def data_plan_summary(plan_path):
    def action():
        from ai4ts.data_protocols.preparation.plan_files import read_ingestion_plan

        from .plan_payloads import PLAN_STAGES, valid_account

        plan = read_ingestion_plan(plan_path)
        if plan.get("status") not in PLAN_STAGES:
            # A digest only proves the content is unchanged, not that it is a plan state.
            raise refusal(
                ValueError(f"The saved plan's status is not one of {', '.join(PLAN_STAGES)}."),
                "ANALYSIS_RECORD_INVALID",
                variant="restore",
                details={"path": plan_path.name, "field": "status", "check": "value"},
            )
        click.get_current_context().meta["plan_status"] = plan["status"]
        result = _plan_summary(plan, plan_path.absolute())
        account_path = plan_path.with_name("column-account.json")
        if account_path.is_file():
            from ai4ts.data_protocols.temporal.sources import recorded_declaration

            account = recorded_declaration(account_path, "column_account")
            if not valid_account(account.get("column_account"), plan):
                raise refusal(
                    KeyError("column_account"),
                    "ANALYSIS_RECORD_INVALID",
                    variant="restore",
                    details={"path": account_path.name, "field": "column_account", "check": "structure"},
                )
            if account.get("plan_sha256") != plan["sha256"]:
                raise refusal(
                    ValueError(
                        "The column account belongs to a different plan. Restore the matching column-account.json "
                        "to describe the source for this plan."
                    ),
                    "RESULT_BINDING_MISMATCH",
                    variant="bound",
                    details={"field": "column_account", "check": "plan_digest", "path": "column-account.json"},
                )
            result["column_account"] = account["column_account"]
        return result

    click.get_current_context().meta["json_summary"] = True
    emit_json_result(action, observe=True)
