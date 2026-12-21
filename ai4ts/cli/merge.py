"""Thin entries for shared AI4TS exact-time multi-source contracts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..refusals import refusal
from .json_output import emit_json_result, json_option
from .reshape import ReshapeGroup


def _bind_parents(sources):
    """Declare the parent of each source given by path that is a saved reshape or temporal run result."""
    from ai4ts.data_protocols.preparation.composition import SCHEMA as COMPOSITION
    from ai4ts.derived_sources import input_result, refuse_saved_result, result_option

    notices = []
    for item in sources:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            continue  # the source validator refuses malformed entries
        if item.get("reshape_result") is not None or item.get("temporal_result") is not None:
            continue
        found = input_result(item["path"])
        if found is None:
            continue
        root, saved = found
        kind = result_option(saved)
        if kind == "merge_result" or saved["schema"] in (COMPOSITION, "timeseries-entity-selection-v1"):
            refuse_saved_result(item["path"], "merge_parent")
        item[kind] = str(root)
        notices.append(f"Declared {kind} {root} for source {item.get('source_id')}: its path holds that result's data.")
    return notices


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
@click.option(
    "--join",
    type=click.Choice(["left", "outer"]),
    help="Keep keys from the primary source (left) or all sources (outer)",
)
@click.option("--primary", help="Primary source_id from --sources (defaults to the first source)")
@click.option("--entity-meaning", help="Confirmed common entity identifier meaning")
@click.option("--single-series", is_flag=True, help="Confirm that all sources without entity roles describe one series")
@click.option("--preserve-split", is_flag=True, help="Unsupported intent, rejected before production")
@click.option("--output", required=True, type=click.Path(), help="New directory for the plan and preview")
def plan(sources, join, primary, entity_meaning, single_series, preserve_split, output):
    """Write a plan and preview for merging sources at matching timestamps."""

    def action():
        from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv
        from ai4ts.data_protocols.tabular.merge import create_merge_plan
        from ai4ts.data_protocols.tabular.plan_files import write_merge_plan
        from ai4ts.data_protocols.temporal.sources import declaration

        declared = declaration(sources)
        if set(declared) != {"sources"}:
            raise refusal(
                ValueError('Sources JSON must contain only "sources"'),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "sources", "check": "keys"},
            )
        notices = _bind_parents(declared["sources"]) if isinstance(declared["sources"], list) else []
        value = create_merge_plan(declared["sources"], join, primary, entity_meaning, single_series, preserve_split)
        folder = write_merge_plan(value, output)
        click.get_current_context().meta["plan_status"] = value["status"]

        def describe(observed):
            accounts = {}
            for binding, source in zip(value["sources"], declared["sources"], strict=True):
                roles = dict(
                    binding["roles"],
                    drop_columns=source.get("drop_columns"),
                    retain_columns=source.get("retain_columns"),
                )
                rule = {k: source[k] for k in ("timestamp_format", "epoch_unit") if source.get(k) is not None}
                declared_readings = {"timestamp_rule": rule or None, "value_rules": source.get("readings")}
                parent = any(binding.get(key) for key in ("temporal_result", "reshape_result"))
                facts = inspect_csv(source["path"], _roles=roles, _readings=declared_readings, _result=parent)
                observed.append((source["path"], facts["sha256"]))
                accounts[binding["source_id"]] = facts["column_account"]
            return accounts

        accounts = {}
        if value["status"] == "ready":
            from .plan_payloads import bind_sources

            # One planned digest per source entry: two entries may read one file.
            planned = [
                (source["path"], binding["source"]["sha256"])
                for binding, source in zip(value["sources"], declared["sources"], strict=True)
            ]
            accounts = bind_sources(planned, describe) or {}
        return {
            "column_accounts": accounts,
            "status": value["status"],
            "plan": str(folder / "plan.json"),
            "preview": str(folder / "preview.md"),
            "unresolved": value["unresolved"],
            "errors": value["errors"],
            "questions": value.get("questions", []),
            "diagnostics": value.get("diagnostics", []),
            "impact": value.get("preview"),
            "semantic_version": value["semantic_version"],
            "producer": value["producer"],
            "notices": notices,
        }

    emit_json_result(action)


@merge.command("run")
@json_option
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Saved merge plan JSON file",
)
@click.option("--output", required=True, type=click.Path(), help="New result directory")
@click.option("--seconds", default=60.0, type=float, show_default=True, help="Worker time limit in seconds")
def run(plan_path, output, seconds):
    """Merge the planned sources and write the merged CSV and result record."""

    def action():
        from .resource_options import validate_worker_seconds

        validate_worker_seconds(seconds, "run")
        from ai4ts.data_protocols.tabular.merge import run_merge
        from ai4ts.data_protocols.temporal.sources import declaration

        from .result_payloads import claim, collect_run

        plan = declaration(plan_path)
        claim(output)
        return collect_run(run_merge(plan, output, timeout=seconds), "merge", plan, seconds)

    emit_json_result(action)
