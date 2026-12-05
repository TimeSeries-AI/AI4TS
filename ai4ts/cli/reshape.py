"""Thin JSON entry for AI4TS long-to-wide measurement preparation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from .agent_contract import machine_requested
from .json_output import JsonCommandGroup, detail_option, emit_json_result, json_option
from .source_account import describe_csv, describe_result


class ReshapeGroup(JsonCommandGroup):
    """Include errors parsing the new group itself in its JSON contract."""

    def parse_args(self, ctx, args):
        try:
            return super().parse_args(ctx, args)
        except click.ClickException as error:
            if machine_requested():
                raise
            message = error.format_message()
            emit_json_result(lambda: {"status": "failed", "error": message})


@click.group(name="reshape", cls=ReshapeGroup, help="Explicit long-to-wide CSV preparation; no models")
def reshape():
    """Plan, execute or inspect a source-bound conversion."""


@reshape.command("plan")
@json_option
@click.option("--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path())
@click.option("--sample-id")
@click.option("--timestamp")
@click.option("--variable", help="Confirmed column containing measurement names")
@click.option("--value", help="Confirmed numeric reading column")
@click.option("--unit-column")
@click.option("--label")
@click.option(
    "--feature", "features", multiple=True, help="Selected variable, repeated in output order; commas are literal"
)
@click.option("--timezone", help="Explicit interpretation of naive clocks")
@click.option("--duplicate-policy", type=click.Choice(["error", "keep-first", "keep-last"]), help="Defaults to error")
@click.option("--drop-column", "drops", multiple=True, help="Explicit non-role metadata projection")
@click.option("--units", type=click.Path(exists=True, dir_okay=False))
@click.option("--confirmed-plan", type=click.Path(exists=True, dir_okay=False))
def plan(**args):
    def action():
        from ai4ts.data_protocols import create_reshape_plan
        from ai4ts.data_protocols.tabular.plan_files import write_reshape_plan
        from ai4ts.data_protocols.temporal.sources import declaration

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
        )
        output = write_reshape_plan(value, args["output"])
        summary = {
            "status": value["status"],
            "plan": str(output / "plan.json"),
            "preview": str(output / "preview.md"),
            "unresolved": value["unresolved"],
            "errors": value["errors"],
            "impact": value.get("preview"),
            "semantic_version": value["semantic_version"],
            "producer": value["producer"],
        }
        if "source" in value:
            return describe_csv(
                summary,
                args["input_path"],
                dict(value.get("roles") or roles or {}, drop_columns=value["request"].get("drop_columns")),
            )
        return summary

    emit_json_result(action)


@reshape.command("run")
@json_option
@click.option("--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path())
@click.option("--seconds", default=60.0, type=float, show_default=True)
def run(input_path, plan_path, output, seconds):
    def action():
        from ai4ts.data_protocols import run_reshape
        from ai4ts.data_protocols.temporal.sources import declaration

        return run_reshape(input_path, declaration(plan_path), output, timeout=seconds)

    emit_json_result(action)


@reshape.command("inspect")
@json_option
@detail_option
@click.option("--result", "result_path", required=True, type=click.Path())
@click.option("--seconds", default=30.0, type=float, show_default=True)
def inspect(result_path, seconds):
    def action():
        from ai4ts.data_protocols import inspect_reshape_result

        return describe_result(inspect_reshape_result(result_path, timeout=seconds))

    emit_json_result(action)
