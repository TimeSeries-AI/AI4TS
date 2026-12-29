"""Thin JSON entry for AI4TS long-to-wide measurement preparation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from .agent_contract import machine_requested
from .json_output import JsonCommandGroup, emit_json_result, json_option
from .source_account import describe_csv
from .temporal import _read_readings


class ReshapeGroup(JsonCommandGroup):
    """Include errors parsing the new group itself in its JSON contract."""

    def parse_args(self, ctx, args):
        try:
            return super().parse_args(ctx, args)
        except click.ClickException as error:
            if machine_requested():
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message}, usage=isinstance(error, click.UsageError))


@click.group(name="reshape", cls=ReshapeGroup, help="Explicit long-to-wide CSV preparation; no models")
def reshape():
    """Plan, execute or inspect a source-bound conversion."""


@reshape.command("plan")
@json_option
@click.option(
    "--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False), help="Input CSV file path"
)
@click.option("--output", required=True, type=click.Path(), help="New directory for the plan and preview")
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@click.option("--variable", help="Confirmed column containing measurement names")
@click.option("--value", help="Confirmed numeric reading column")
@click.option("--unit-column", help="Column containing the unit of each reading")
@click.option("--label", help="Confirmed label column")
@click.option(
    "--feature", "features", multiple=True, help="Selected variable, repeated in output order; commas are literal"
)
@click.option("--timezone", help="Explicit interpretation of naive clocks")
@click.option("--duplicate-policy", type=click.Choice(["error", "keep-first", "keep-last"]), help="Defaults to error")
@click.option("--drop-column", "drops", multiple=True, help="Explicit non-role metadata projection")
@click.option("--units", type=click.Path(exists=True, dir_okay=False), help="Optional explicitly confirmed unit JSON")
@click.option(
    "--confirmed-plan", type=click.Path(exists=True, dir_okay=False), help="Reuse source-matching confirmed fields"
)
@click.option("--timestamp-format", help="strftime format of the --timestamp column, for non-ISO timestamps")
@click.option("--epoch-unit", type=click.Choice(["s", "ms", "us", "ns"]), help="Unit of Unix timestamps")
@click.option(
    "--readings",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON mapping of the --value column to its reading: missing, thousands, decimal or boolean",
)
@click.option(
    "--reading",
    "reading",
    type=(str, str),
    multiple=True,
    metavar="COLUMN RULE",
    help="Value reading of the --value COLUMN as a JSON rule with missing, thousands, decimal or boolean",
)
def plan(**args):
    """Write a plan and preview for reshaping long data into feature columns."""

    def action():
        from ai4ts.data_protocols import create_reshape_plan
        from ai4ts.data_protocols.tabular.plan_files import write_reshape_plan
        from ai4ts.data_protocols.temporal.sources import declaration
        from ai4ts.derived_sources import refuse_saved_result

        roles = {}
        for flag, key in (
            ("sample_id", "sample_id_col"),
            ("timestamp", "timestamp_col"),
            ("variable", "variable_col"),
            ("value", "value_col"),
            ("unit_column", "unit_col"),
            ("label", "label_col"),
        ):
            if args[flag] is not None:
                roles[key] = args[flag]
        refuse_saved_result(args["input_path"], "original_source")
        if args["timestamp_format"] is not None and args["epoch_unit"] is not None:
            raise click.UsageError("Declare one of --timestamp-format and --epoch-unit, not both.")
        # An empty format is a declaration too, refused by the planner rather than read as absent.
        timestamp_rule = (
            {"format": args["timestamp_format"]}
            if args["timestamp_format"] is not None
            else {"epoch_unit": args["epoch_unit"]}
            if args["epoch_unit"] is not None
            else None
        )
        prior = declaration(args["confirmed_plan"]) if args["confirmed_plan"] else None
        if prior and roles:
            roles = dict(prior["request"]["roles"], **roles)
        value = create_reshape_plan(
            args["input_path"],
            roles=roles or None,
            variables=list(args["features"]) or None,
            timezone=args["timezone"],
            duplicate_policy=args["duplicate_policy"],
            drop_columns=list(args["drops"]) or None,
            feature_units=declaration(args["units"]) if args["units"] else None,
            confirmed_plan=prior,
            timestamp_rule=timestamp_rule,
            readings=_read_readings(args["readings"], args["reading"]),
        )
        output = write_reshape_plan(value, args["output"])
        click.get_current_context().meta["plan_status"] = value["status"]
        summary = {
            "status": value["status"],
            "plan": str(output / "plan.json"),
            "preview": str(output / "preview.md"),
            "unresolved": value["unresolved"],
            "errors": value["errors"],
            "questions": value.get("questions", []),
            "diagnostics": value.get("diagnostics", []),
            "impact": value.get("preview"),
            "semantic_version": value["semantic_version"],
            "producer": value["producer"],
        }
        if "source" in value:
            from .plan_payloads import bind_sources

            request = value.get("request") or {}  # a plan blocked at its size bound keeps no request
            described = bind_sources(
                [(args["input_path"], value["source"]["sha256"])],
                lambda observed: describe_csv(
                    summary,
                    args["input_path"],
                    dict(value.get("roles") or roles or {}, drop_columns=request.get("drop_columns")),
                    run="reshape plan",
                    # The effective declarations, inherited from a confirmed plan when not given again.
                    readings={"timestamp_rule": request.get("timestamp_rule"), "value_rules": request.get("readings")},
                    observed=observed,
                    duplicate_policy=request.get("duplicate_policy"),
                ),
            )
            return described or summary
        return summary

    emit_json_result(action)


@reshape.command("run")
@json_option
@click.option(
    "--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False), help="Input CSV file path"
)
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Saved reshape plan JSON file",
)
@click.option("--output", required=True, type=click.Path(), help="New result directory")
@click.option("--seconds", default=60.0, type=float, show_default=True, help="Worker time limit in seconds")
def run(input_path, plan_path, output, seconds):
    """Reshape the input and write the wide CSV and result record."""

    def action():
        from .resource_options import validate_worker_seconds

        validate_worker_seconds(seconds, "run")
        from ai4ts.data_protocols import run_reshape
        from ai4ts.data_protocols.temporal.sources import declaration

        from .result_payloads import claim, collect_run

        plan = declaration(plan_path)
        claim(output)
        return collect_run(run_reshape(input_path, plan, output, timeout=seconds), "reshape", plan, seconds)

    emit_json_result(action)
