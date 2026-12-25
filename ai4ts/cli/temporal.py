"""Thin JSON CLI for AI4TS temporal preprocessing."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..refusals import refusal, stated
from .derived_input import derived_result_option, resolve_handoff, resolve_input
from .json_output import JsonCommandGroup, emit_json_result, json_option, record_option
from .source_account import describe_csv


def _read_readings(path, pairs=()):
    """Value readings from --readings FILE and repeated --reading COLUMN RULE; a column named twice is refused."""
    import json

    value = {}
    if path is not None:
        try:
            with open(path, encoding="utf-8") as stream:
                value = json.load(stream)
        except ValueError as error:  # also UnicodeDecodeError
            raise refusal(error, "VALUE_READING_INVALID", variant="recover", details={"field": "readings"})
        if not isinstance(value, dict):
            raise refusal(
                TypeError("--readings must be a JSON object mapping each column to its reading"),
                "VALUE_READING_INVALID",
                variant="recover",
                details={"field": "readings"},
                message="The supplied readings declaration is not a JSON object.",
            )
    file_columns = set(value)
    for column, text in pairs:
        if column in value:
            problem = click.UsageError(f"Column {column!r} has more than one reading in --reading and --readings.")
            if column in file_columns:
                raise refusal(
                    problem,
                    "VALUE_READING_INVALID",
                    variant="recover",
                    details={"column": column, "field": "duplicate_reading"},
                )
            raise problem
        try:
            rule = json.loads(text)
        except ValueError as error:
            raise click.BadParameter(f"The rule of {column!r} is not JSON: {error}.", param_hint="--reading") from error
        if not isinstance(rule, dict):
            raise click.BadParameter(f"The rule of {column!r} must be a JSON object.", param_hint="--reading")
        value[column] = rule
    return value or None


@click.group(name="temporal", cls=JsonCommandGroup, help="Explicit physical-time preparation; no imputation or models")
def temporal():
    """Plan, execute or inspect source-bound temporal preparation."""


@click.command(
    "compose",
    cls=JsonCommandGroup.command_class,
    help="Compose sources into one table, recording how to read time, entities and values",
)
@json_option
@record_option
@click.option(
    "--input",
    "sources",
    multiple=True,
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Input CSV file path (repeat for each source)",
)
@click.option("--date-parts", help="Column names in year,month,day[,hour[,minute[,second]]] order")
@click.option("--timestamp-column", help="Existing timestamp column to normalize")
@click.option(
    "--time-column",
    help="Column with the time of day, when --timestamp-column holds only the date. --timestamp-format then describes "
    "the date, a space and the time",
)
@click.option("--sample-id", help="Confirmed entity column for duplicate checks")
@click.option("--source-entity", help="New column identifying each source as a separate series")
@click.option("--single-series", is_flag=True, help="Confirm that all sources share one timeline")
@click.option(
    "--rows-are-time",
    is_flag=True,
    help="Declare, instead of a clock, that rows are in time order at a regular interval",
)
@click.option(
    "--duplicate-policy",
    type=click.Choice(["error", "keep-first", "keep-last"]),
    default="error",
    help="Resolve repeated times within each series (default error)",
)
@click.option(
    "--repeated-hour",
    type=click.Choice(["in-order"]),
    help="Tell the two passes of an hour that the clock repeats apart: rows of each series are in time order",
)
@click.option("--frequency", help="Regular step, e.g. 1h: add a row with empty cells for each absent time of a series")
@click.option(
    "--sample-id-reading",
    type=click.Choice(["number", "text"]),
    help="Read --sample-id values such as 0049 and 49 as one number, or as different text",
)
@click.option(
    "--rename",
    "renames",
    nargs=2,
    multiple=True,
    metavar="OLD NEW",
    help="Read the source column OLD as NEW, the name that every other option then uses; repeatable",
)
@click.option("--timestamp-format", help="strftime format of --timestamp-column, for non-ISO timestamps")
@click.option("--epoch-unit", type=click.Choice(["s", "ms", "us", "ns"]), help="Unit of Unix timestamps")
@click.option(
    "--readings",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON mapping of column to value reading: missing, thousands, decimal or boolean",
)
@click.option(
    "--reading",
    "reading",
    type=(str, str),
    multiple=True,
    metavar="COLUMN RULE",
    help="Value reading of COLUMN as a JSON rule with missing, thousands, decimal or boolean; repeatable",
)
@click.option("--timezone", help="IANA timezone for naive timestamps and date parts")
@click.option(
    "--output-timestamp", help="Output column name (defaults to the existing timestamp column or 'timestamp')"
)
@click.option("--output", required=True, type=click.Path(), help="New result directory")
def compose(
    sources,
    date_parts,
    timestamp_column,
    sample_id,
    source_entity,
    single_series,
    timestamp_format,
    epoch_unit,
    readings,
    reading,
    timezone,
    output_timestamp,
    output,
    rows_are_time=False,
    duplicate_policy="error",
    repeated_hour=None,
    frequency=None,
    sample_id_reading=None,
    renames=(),
    time_column=None,
):
    def action():
        from ai4ts.data_protocols.contracts.entries import Clarification, asked
        from ai4ts.data_protocols.preparation.composition import compose_sources, validate_composition_options
        from ai4ts.derived_sources import refuse_saved_result

        # Both reading options are checked before any source is read.
        readings_by_column = _read_readings(readings, reading)
        for source in sources:
            refuse_saved_result(source, "original_source")

        if len({old for old, _ in renames}) != len(renames):
            raise click.UsageError("Give each source column at most one --rename.")
        added = {
            "duplicate_policy": duplicate_policy,
            "repeated_hour": repeated_hour,
            "frequency": frequency,
            "sample_id_reading": sample_id_reading,
            "rename": dict(renames) or None,
            "time_column": time_column,
        }
        parts = [part.strip() for part in date_parts.split(",")] if date_parts is not None else None
        rule = {
            **({"format": timestamp_format} if timestamp_format is not None else {}),
            **({"epoch_unit": epoch_unit} if epoch_unit is not None else {}),
        } or None
        try:
            try:
                validate_composition_options(
                    sources,
                    parts,
                    timezone,
                    output_timestamp
                    if output_timestamp is not None or rows_are_time
                    else ("timestamp" if timestamp_column is None else timestamp_column),
                    timestamp_column,
                    sample_id,
                    source_entity,
                    single_series,
                    rule,
                    rows_are_time,
                    **added,
                )
            except ValueError as error:
                if check := getattr(error, "composition_check", None):
                    if check == "timezone":
                        raise refusal(
                            click.UsageError(str(error)),
                            "TIMEZONE_INVALID",
                            variant="rerun",
                            details={"option": "--timezone", "timezone": str(timezone)},
                            message="The explicitly supplied timezone is unsupported.",
                        ) from error
                    raise refusal(
                        click.UsageError(str(error)),
                        "COMPOSITION_OPTIONS_INVALID",
                        variant="rerun",
                        details={"check": check},
                    ) from error
                raise
            from .result_payloads import claim, collect_compose

            claim(output)
            value = compose_sources(
                sources,
                parts,
                timezone,
                output_timestamp,
                output,
                timestamp_column=timestamp_column,
                sample_id=sample_id,
                source_entity=source_entity,
                single_series=single_series,
                timestamp_rule=rule,
                value_readings_by_column=readings_by_column,
                rows_are_time=rows_are_time,
                **added,
            )
        except Clarification as error:
            # No result is published (a missing parent of --output may exist, as after any refusal); it is asked.
            return {"status": "needs_clarification", "unresolved": [str(error)], "errors": [], **asked(error)}
        return collect_compose(value)

    emit_json_result(action)


@temporal.command("plan")
@json_option
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@click.option("--output", required=True, type=click.Path(), help="New directory for the plan and preview")
@click.option(
    "--mode",
    required=True,
    type=click.Choice(["normalize", "regularize", "aggregate"]),
    help="Normalize timestamps, regularize readings or aggregate readings by interval",
)
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@click.option("--features", help="Confirmed ordered measurement columns, comma separated")
@click.option("--label", help="Confirmed label column")
@click.option("--frequency", help="Positive integer seconds/minutes/hours, e.g. 5min")
@click.option("--timezone", help="Explicit interpretation of naive timestamps")
@click.option(
    "--origin", default="epoch", show_default=True, help="Grid anchor as epoch or a timestamp with a UTC offset"
)
@click.option(
    "--duplicate-policy",
    default="error",
    type=click.Choice(["error", "keep-first", "keep-last"]),
    help="Resolve duplicate timestamps within each series (default error)",
)
@click.option("--reducers", help="Explicit feature=mean|sum|last pairs, comma separated")
@click.option(
    "--increments", help="Counters among the features whose increments are added beside them, comma separated"
)
@click.option(
    "--counter-resets",
    type=click.Choice(["restart", "missing"]),
    help="At a reset, the counter restarted from zero (restart) or the increment of that step is missing",
)
@click.option("--drop-columns", help="Explicitly exclude non-role metadata columns")
@click.option("--units", type=click.Path(exists=True, dir_okay=False), help="Optional explicitly confirmed unit JSON")
@click.option(
    "--confirmed-plan", type=click.Path(exists=True, dir_okay=False), help="Reuse source-matching confirmed fields"
)
@click.option(
    "--split-plan",
    type=click.Path(exists=True, dir_okay=False),
    help="Preserve split boundaries from this ingestion plan JSON file",
)
@derived_result_option("temporal_result", "reshape_result", "merge_result")
def plan(**args):
    """Write a temporal preprocessing plan and preview."""

    def action():
        from ai4ts.data_protocols.temporal.plan_files import write_temporal_plan
        from ai4ts.data_protocols.temporal.plans import create_temporal_plan
        from ai4ts.data_protocols.temporal.sources import declaration

        results = {key: args[key] for key in ("temporal_result", "reshape_result", "merge_result")}
        handoff = resolve_handoff(args["input_path"], results)
        input_path = resolve_input(args["input_path"], **results)
        prior = declaration(args["confirmed_plan"]) if args["confirmed_plan"] else None
        roles = dict(prior["roles"]) if prior and prior.get("roles") else None
        if args["features"] is not None:
            roles = dict(roles or {}, feature_cols=args["features"].split(","))
        for flag, key in (("sample_id", "sample_id_col"), ("timestamp", "timestamp_col"), ("label", "label_col")):
            if args[flag] is not None:
                roles = dict(roles or {}, **{key: args[flag]})
        reducers = None
        if args["reducers"]:
            pairs = [pair.split("=") for pair in args["reducers"].split(",")]
            if any(len(pair) != 2 for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
                raise stated(
                    ValueError("reducers must be unique feature=method pairs"),
                    "Use --reducers FEATURE=mean,OTHER_FEATURE=last with distinct column names.",
                    requires_approval=False,
                )
            reducers = dict(pairs)
        increments = args["increments"].split(",") if args["increments"] is not None else None
        # One policy for every counter, recorded per counter.
        policy = args["counter_resets"]
        counter_resets = None if policy is None else {name: policy for name in increments or ()}
        value = create_temporal_plan(
            input_path,
            mode=args["mode"],
            roles=roles,
            frequency=args["frequency"],
            timezone=args["timezone"],
            origin=args["origin"],
            duplicate_policy=args["duplicate_policy"],
            reducers=reducers,
            drop_columns=args["drop_columns"].split(",") if args["drop_columns"] else None,
            feature_units=declaration(args["units"]) if args["units"] else None,
            confirmed_plan=prior,
            split_plan=args["split_plan"],
            **(
                {"increments": increments, "counter_resets": counter_resets}
                if increments is not None or policy is not None
                else {}
            ),
            **{key: path for key, path in results.items() if path is not None},
        )
        output = write_temporal_plan(value, args["output"])
        click.get_current_context().meta["plan_status"] = value["status"]
        summary = dict(
            status=value["status"],
            plan=str(output / "plan.json"),
            preview=str(output / "preview.md"),
            unresolved=value["unresolved"],
            errors=value["errors"],
            questions=value.get("questions", []),
            diagnostics=value.get("diagnostics", []),
            impact=value.get("preview"),
            semantic_version=value["semantic_version"],
            producer=value["producer"],
            **handoff,
        )
        if "source" in value:
            from ai4ts.data_protocols.profiling.analysis_source import RESULT_KEYS

            # A plan that records its parent verified it: that result's readings are not asked again.
            from .plan_payloads import bind_sources

            verified = any(value.get(key) for key in RESULT_KEYS)
            described = bind_sources(
                [(input_path, value["source"]["sha256"])],
                lambda observed: describe_csv(
                    summary,
                    input_path,
                    value.get("roles") or roles,
                    result=verified,
                    observed=observed,
                    duplicate_policy=args["duplicate_policy"],
                ),
            )
            return described or summary
        return summary

    emit_json_result(action)


@temporal.command("run")
@json_option
@click.option(
    "--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False), help="Input CSV file path"
)
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Saved temporal plan JSON file",
)
@click.option("--output", required=True, type=click.Path(), help="New result directory")
@click.option("--seconds", default=60.0, type=float, show_default=True, help="Worker time limit in seconds")
def run(input_path, plan_path, output, seconds):
    """Apply the temporal plan and write the processed CSV and result record."""

    def action():
        from .resource_options import validate_worker_seconds

        validate_worker_seconds(seconds, "run")
        from ai4ts.data_protocols.temporal.results import run_temporal_preprocessing
        from ai4ts.data_protocols.temporal.sources import declaration

        from .result_payloads import claim, collect_run

        plan = declaration(plan_path)
        claim(output)
        return collect_run(
            run_temporal_preprocessing(input_path, plan, output, timeout=seconds), "temporal", plan, seconds
        )

    emit_json_result(action)
