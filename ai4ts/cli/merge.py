"""Thin entries for shared AI4TS exact-time multi-source contracts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from .json_output import detail_option, emit_json_result, json_option
from .reshape import ReshapeGroup
from .source_account import describe_result


@click.group(name="merge", cls=ReshapeGroup, help="Explicit exact-time joins of two to four wide sources; no models")
def merge():
    """Plan, execute or independently inspect an exact merge."""


@merge.command("plan")
@json_option
@click.option(
    "--sources",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help='Bounded JSON object with ordered "sources" declarations',
)
@click.option("--join", type=click.Choice(["left", "outer"]))
@click.option("--primary")
@click.option("--entity-meaning", help="Confirmed common entity identifier meaning")
@click.option("--single-series", is_flag=True, help="Confirm that all sources without entity roles describe one series")
@click.option("--preserve-split", is_flag=True, help="Unsupported intent, rejected before production")
@click.option("--output", required=True, type=click.Path())
def plan(sources, join, primary, entity_meaning, single_series, preserve_split, output):
    def action():
        from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv
        from ai4ts.data_protocols.tabular.merge import create_merge_plan
        from ai4ts.data_protocols.tabular.plan_files import write_merge_plan
        from ai4ts.data_protocols.temporal.sources import declaration

        declared = declaration(sources)
        if set(declared) != {"sources"}:
            raise ValueError('Sources JSON must contain only "sources"')
        value = create_merge_plan(declared["sources"], join, primary, entity_meaning, single_series, preserve_split)
        folder = write_merge_plan(value, output)
        accounts = {}
        if value["status"] == "ready":
            for binding, source in zip(value["sources"], declared["sources"], strict=True):
                roles = dict(binding["roles"], drop_columns=source.get("drop_columns"))
                facts = inspect_csv(source["path"], _roles=roles)
                accounts[binding["source_id"]] = facts["column_account"]
        return {
            "column_accounts": accounts,
            "status": value["status"],
            "plan": str(folder / "plan.json"),
            "preview": str(folder / "preview.md"),
            "unresolved": value["unresolved"],
            "errors": value["errors"],
            "impact": value.get("preview"),
            "semantic_version": value["semantic_version"],
            "producer": value["producer"],
        }

    emit_json_result(action)


@merge.command("run")
@json_option
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", required=True, type=click.Path())
@click.option("--seconds", default=60.0, type=float, show_default=True)
def run(plan_path, output, seconds):
    def action():
        from ai4ts.data_protocols.tabular.merge import run_merge
        from ai4ts.data_protocols.temporal.sources import declaration

        return run_merge(declaration(plan_path), output, timeout=seconds)

    emit_json_result(action)


@merge.command("inspect")
@json_option
@detail_option
@click.option("--result", "result_path", required=True, type=click.Path())
@click.option("--seconds", default=30.0, type=float, show_default=True)
def inspect(result_path, seconds):
    def action():
        from ai4ts.data_protocols.tabular.merge import inspect_merge_result

        return describe_result(inspect_merge_result(result_path, timeout=seconds))

    emit_json_result(action)
