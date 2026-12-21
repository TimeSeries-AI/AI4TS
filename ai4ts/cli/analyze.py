"""JSON-first general analysis commands sharing the Python implementation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..refusals import refusal
from .analyze_payloads import collect_plan, collect_run, inspect_bound
from .derived_input import derived_result_option, resolve_handoff, resolve_input
from .json_output import JsonCommandGroup, emit_json_result, json_option, record_option
from .plan_payloads import bind_sources
from .result_payloads import claim
from .source_account import describe_csv


def _units_file(path):
    """Read --units; content that does not decode is a unit declaration to correct."""
    from ai4ts.analysis.artifacts import read_json

    try:
        return read_json(path)
    except ValueError as error:
        if getattr(error, "fix", None) or getattr(error, "reason", None):
            raise  # the reader's own refusals: a missing, linked or oversized file
        raise refusal(error, "UNIT_DECLARATION_INVALID", variant="recover", details={"field": "feature_units"})


@click.group(cls=JsonCommandGroup, help="Source-bound diagnostics, fixed-origin baselines, and saved evidence views")
def analyze():
    """Analyze time series without changing the existing model workflows."""


@analyze.command("capabilities")
@json_option
@record_option
def capabilities():
    """List supported analysis methods and installed dependency versions."""
    from ai4ts.analysis import available_methods

    emit_json_result(available_methods)


@analyze.command("plan")
@json_option
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@click.option("--output", required=True, type=click.Path(), help="New directory for the plan and preview")
@click.option(
    "--kind",
    type=click.Choice(["diagnostics", "forecast-baselines"]),
    default="diagnostics",
    help="Choose diagnostics or forecast baselines",
)
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@click.option("--features", help="Comma-separated confirmed measurement columns")
@click.option("--methods", help="Comma-separated diagnostic methods; default is profile only")
@click.option("--period", type=int, help="Diagnostic period in observations (at least 2)")
@click.option("--period-range", help="Two physical durations, for example 30min,120min")
@click.option("--expected-frequency", help="Declared fixed schedule within the observed span")
@click.option(
    "--time-basis",
    type=click.Choice(["observation_index"]),
    help="Use observation positions when there is no timestamp column",
)
@click.option(
    "--rows-are-time",
    is_flag=True,
    help="Declare that rows are in time order at a regular interval, without a clock",
)
@click.option("--timezone", help="UTC, when the clock's naive timestamps are UTC; compose any other zone first")
@click.option(
    "--scope",
    type=click.Choice(["descriptive_all", "train", "val", "test"]),
    default="descriptive_all",
    help="Select all rows or a split for diagnostics",
)
@click.option(
    "--scope-plan", type=click.Path(exists=True, dir_okay=False), help="Ingestion plan JSON defining the selected split"
)
@click.option(
    "--confirmed-plan", type=click.Path(exists=True, dir_okay=False), help="Reuse source-matching confirmed fields"
)
@click.option("--rows", help="Explicit original row range START:STOP, stop exclusive")
@click.option("--targets", help="Comma-separated ordered forecast target columns")
@click.option(
    "--split-policy",
    type=click.Choice(["chronological", "entity_chronological"]),
    help="Choose how to split the series for forecast baselines",
)
@click.option("--seasonal-period", type=int, help="Cycle length for seasonal-naive in observations (at least 2)")
@click.option("--candidates", help="last-value,seasonal-naive; a single declared reference is allowed")
@click.option("--units", type=click.Path(exists=True, dir_okay=False), help="Optional explicitly confirmed unit JSON")
@derived_result_option("temporal_result", "reshape_result", "merge_result")
def plan(**args):
    """Write an analysis plan and preview."""

    def action():
        from pathlib import Path

        import pandas as pd

        from ai4ts.analysis.artifacts import create_plan
        from ai4ts.analysis.plan_files import read_confirmed_plan, write_analysis_plan
        from ai4ts.data_protocols.preparation.plan_files import read_ingestion_plan

        results = {key: args[key] for key in ("temporal_result", "reshape_result", "merge_result")}
        if args["rows_are_time"] and args["timestamp"] is not None:
            raise refusal(
                click.UsageError("--rows-are-time declares that there is no clock. Omit it or --timestamp."),
                "PLAN_OPTIONS_INVALID",
                variant="rows_are_time",
                details={"check": "rows_are_time"},
            )
        handoff = resolve_handoff(args["input_path"], results)
        input_path = resolve_input(args["input_path"], **results)
        prior = read_confirmed_plan(input_path, args["confirmed_plan"])
        previous = (prior or {}).get("request", {})
        roles = (prior or {}).get("roles")
        if args["features"]:
            roles = dict(roles or {}, feature_cols=args["features"].split(","))
            for flag, key in (("sample_id", "sample_id_col"), ("timestamp", "timestamp_col")):
                if args[flag] is not None or key not in roles:
                    roles[key] = args[flag]
            roles.setdefault("label_col", None)
        elif roles:
            roles = dict(roles)
            for flag, key in (("sample_id", "sample_id_col"), ("timestamp", "timestamp_col")):
                if args[flag] is not None:
                    roles[key] = args[flag]
        if args["reshape_result"] is not None or args["merge_result"] is not None:
            roles = dict((prior or {}).get("roles") or {})
            if args["features"] is not None:
                roles["feature_cols"] = args["features"].split(",")
            for flag, key in (("sample_id", "sample_id_col"), ("timestamp", "timestamp_col")):
                if args[flag] is not None:
                    roles[key] = args[flag]
            roles = roles or None
        selected = None
        if args["rows"]:
            try:
                start, stop = map(int, args["rows"].split(":"))
            except ValueError as error:
                raise click.UsageError("Use --rows START:STOP with integer offsets and an exclusive stop.") from error
            if not 0 <= start < stop or stop - start > 32768:
                raise refusal(
                    click.UsageError("Explicit row range exceeds its bounded limit"),
                    "RESOURCE_OPTIONS_INVALID",
                    variant="rerun",
                    details={"option": "--rows", "actual": "invalid range", "minimum": 1, "maximum": 32768},
                )
            selected = list(range(start, stop))
        period_range = args["period_range"]
        if period_range:
            try:
                period_range = [float(pd.Timedelta(p).total_seconds()) for p in period_range.split(",")]
            except (ValueError, OverflowError) as error:
                raise click.UsageError(
                    "Use --period-range LOWER,UPPER with two confirmed physical durations."
                ) from error
        units = _units_file(args["units"]) if args["units"] else previous.get("feature_units")
        if units is None and prior and prior.get("feature_semantics"):
            state = prior["feature_semantics"]
            units = {"units": state["units"], "origin": "user-confirmed", "source_sha256": state["source_sha256"]}
        request = {
            "kind": args["kind"],
            "roles": roles,
            "methods": args["methods"].split(",") if args["methods"] else None,
            "period": args["period"] if args["period"] is not None else previous.get("period"),
            "period_range": period_range if period_range is not None else previous.get("period_range"),
            "expected_frequency": args["expected_frequency"] or previous.get("expected_frequency"),
            # Rows declared to stand in for time keep the stored observation_index basis.
            "time_basis": ("observation_index" if args["rows_are_time"] else args["time_basis"])
            or previous.get("time_basis"),
            "timezone": args["timezone"] or previous.get("timezone"),
            "scope": args["scope"],
            "scope_plan": read_ingestion_plan(Path(args["scope_plan"])) if args["scope_plan"] else None,
            "rows": selected,
            "targets": args["targets"].split(",") if args["targets"] else None,
            "split_policy": args["split_policy"],
            "seasonal_period": (
                args["seasonal_period"] if args["seasonal_period"] is not None else previous.get("seasonal_period")
            ),
            "candidates": args["candidates"].split(",") if args["candidates"] else None,
            "feature_units": units,
            "confirmation": {"roles": "source-matching confirmed plan" if prior else "explicit declaration"},
        }
        request.update({key: path for key, path in results.items() if path is not None})
        result = create_plan(input_path, **request)
        output = write_analysis_plan(result, args["output"])
        collect_plan(result, args["output"])
        summary = dict(
            status=result["status"],
            plan=str(output / "plan.json"),
            preview=str(output / "preview.md"),
            unresolved=result["unresolved"],
            errors=result["errors"],
            questions=result.get("questions", []),
            diagnostics=result.get("diagnostics", []),
            budget=result.get("budget"),
            **result["request"]["execution_identity"],
            **handoff,
        )
        if "source" in result:
            from ai4ts.data_protocols.profiling.analysis_source import RESULT_KEYS

            # A plan that records its parent verified it: that result's readings are not asked again.
            verified = any(result.get(key) for key in RESULT_KEYS)
            described = bind_sources(
                [(input_path, result["source"]["sha256"])],
                lambda observed: describe_csv(
                    summary, input_path, result.get("roles") or roles, result=verified, observed=observed
                ),
            )
            return described or summary
        return summary

    emit_json_result(action)


@analyze.command("run")
@json_option
@click.option(
    "--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False), help="Input CSV file path"
)
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Saved analysis plan JSON file",
)
@click.option("--output", required=True, type=click.Path(), help="New analysis directory")
def run(input_path, plan_path, output):
    """Run a saved analysis plan and write the results and report."""

    def action():
        from ai4ts.analysis import compare_baselines, diagnose
        from ai4ts.analysis.artifacts import read_json

        value = read_json(plan_path)
        request = value.get("request") if isinstance(value, dict) else None
        kind = request.get("kind") if isinstance(request, dict) else None  # the operation validates the plan itself
        operation = diagnose if kind == "diagnostics" else compare_baselines
        claim(output)
        return collect_run(operation(input_path, value, output), value)

    emit_json_result(action)


@analyze.command("inspect")
@json_option
@record_option
@click.option(
    "--analysis",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Saved analysis directory to verify",
)
@click.option(
    "--view",
    type=click.Choice(["summary", "feature", "entity", "method"]),
    default="summary",
    help="Select a summary or filter records by feature, entity or method",
)
@click.option("--feature", help="Exact feature name for the feature view")
@click.option("--entity", help="Exact entity identifier for the entity view")
@click.option("--method", help="Exact method name for the method view")
@click.option("--output", type=click.Path(), help="New directory outside the analysis for view.json and view.md")
def inspect(analysis, view, feature, entity, method, output):
    """Verify a saved analysis and show the requested view."""

    def action():
        from pathlib import Path

        from ai4ts.analysis import inspect_analysis
        from ai4ts.analysis.artifacts import read_json
        from ai4ts.data_protocols.profiling.analysis_source import plan_readings

        def describe(value, observed):
            root = Path(value["analysis"])
            plan = read_json(root / "plan.json")
            readings = {"value_rules": plan_readings(plan)}
            return describe_csv(value, root / "source.csv", plan["roles"], readings=readings, observed=observed)

        def verify(export, observed=None):
            target = output if export else None
            return inspect_analysis(analysis, view, feature, entity, method, target, observed=observed)

        return inspect_bound(analysis, output, verify, describe)

    emit_json_result(action)
