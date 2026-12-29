"""Summarize local time-series CSV structure for users and agents."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from itertools import islice
from pathlib import Path
from shlex import quote

import click

from ..refusals import refusal, shown
from .derived_input import derived_result_option, resolve_handoff
from .json_output import (
    OptionalJsonCommand,
    cli_diagnostics,
    emit_json_result,
    json_option,
    record_option,
    summary_requested,
)
from .source_account import describe
from .summaries import MAX_ITEMS


@click.command(
    name="profile", cls=OptionalJsonCommand, help="Summarize CSV sample lengths, feature missingness, and sampling"
)
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@derived_result_option("temporal_result", "reshape_result", "merge_result")
@click.option(
    "--task",
    default=None,
    type=click.Choice(
        ["imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation"]
    ),
    help="Optional task hint. Without this option, the profile reports an inferred hint.",
)
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@json_option
@record_option
def data_profile(input_path, temporal_result, reshape_result, merge_result, task, sample_id, timestamp):
    """Summarize a dataset's observed structure and sampling."""

    def action():
        from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv
        from ai4ts.data_protocols.profiling.column_account import profile_roles
        from ai4ts.data_protocols.profiling.dataset import analyze_dataset
        from ai4ts.data_protocols.temporal.time_basis import _derived

        reference = {"temporal_result": temporal_result, "reshape_result": reshape_result, "merge_result": merge_result}
        if (input_path is None) == all(path is None for path in reference.values()):
            raise refusal(
                click.UsageError("Supply exactly one of --input and --result to identify the profiled source"),
                "COMPOSITION_OPTIONS_INVALID",
                variant="source_selection",
                details={"check": "source_count"},
                message="The invocation does not identify exactly one source.",
            )
        supplied = {key: name for key, name in (("sample_id_col", sample_id), ("timestamp_col", timestamp)) if name}
        context = None
        source = input_path
        handoff = resolve_handoff(input_path, reference)
        chosen = next((path for path in reference.values() if path is not None), None)
        if chosen is not None:
            source = Path(chosen).absolute() / "data.csv"
            context = _derived(source, None, **reference)
            supplied = {**context.get("role_hints", {}), **supplied}
        bound = (context or {}).get("roles")
        facts = inspect_csv(
            source,
            _roles=bound or supplied,
            _composition=(context or {}).get("composition"),
            _task=task,
            _result=context is not None,
        )
        account = facts["column_account"]
        value = describe({"schema": "ai4ts-data-profile-v1", "status": "success", **handoff}, account)
        if account["questions"]:
            return value
        roles = bound or profile_roles(account, supplied)
        if roles["feature_cols"]:
            value.update(analyze_dataset(source, task_type=task, schema_mapping=roles).to_dict())
        if context:
            value["derived_result"] = context["reference"]
        value["task_type_source"] = "provided" if task is not None else "inferred"
        return value

    if summary_requested():
        return emit_json_result(
            action,
            project=_profile_summary,
        )

    try:
        with cli_diagnostics():
            d = action()
    except (ValueError, OSError) as error:
        raise click.ClickException(shown(error)) from error
    for notice in d.get("notices", ()):
        print(notice)
    for name, item in islice(d["column_account"]["columns"].items(), 4):
        print(f"  {name}: {item['role']}. {item['reason']}")
    for question in d.get("unresolved", ()):
        print(f"  {question}")
    if "dataset_stats" not in d:
        return
    stats = d["dataset_stats"]
    schema = d["schema_mapping"]
    ts_info = d["timestamp_info"]

    if "derived_result" not in d:
        print(f"Data Profile: {input_path}")
        source_option = f"--input {quote(input_path)}"
    else:
        result_path = d["derived_result"]["path"]
        print(f"Derived result: {result_path}")
        source_option = f"--result {quote(result_path)}"
    print(f"  Samples:          {stats['n_samples']}")
    print(f"  Features:         {stats['n_features']}")
    print(f"  Total rows:       {stats['total_rows']}")
    print(f"  Missing rate:     {stats['missing_rate']:.2%}")
    print(
        f"  Sample lengths:   min={stats['min_sample_length']}, "
        f"max={stats['max_sample_length']}, "
        f"avg={stats['avg_sample_length']:.1f}"
    )
    print(f"  Variable length:  {stats['has_variable_length']}")
    print("\n  Per-feature missing rates:")
    for feature, rate in islice(stats["per_feature_missing_rate"].items(), MAX_ITEMS):
        print(f"    {feature}: {rate:.2%}")
    if len(stats["per_feature_missing_rate"]) > MAX_ITEMS:
        print(f"    Full profile: ai4ts-cli data profile {source_option} --json --record-output PROFILE.json")

    print("\n  Schema:")
    print(f"    SAMPLE_ID:      {schema['sample_id_col'] or '(not present)'}")
    print(f"    TIMESTAMP:      {schema['timestamp_col'] or '(not present)'}")
    print(f"    Label column:   {schema['label_col'] or '(none)'}")
    if schema["n_classes"]:
        print(f"    Classes:        {schema['n_classes']}")
    print(f"\n  Task hint ({d['task_type_source']}): {d['task_type']}")

    if ts_info["median_step_seconds"] is not None:
        regularity = "regular" if ts_info["is_regular"] else "irregular"
        print(f"  Sampling: {regularity}, median interval {ts_info['median_step_seconds']:g}s")
    if ts_info.get("warning"):
        print(f"\n  ⚠ WARNING: {ts_info['warning']}")

    # Suggest appropriate strategy
    if stats["has_variable_length"] or stats["max_sample_length"] > 200:
        if d["task_type"] == "classification":
            print(f"\n  → Suggested strategy: pad_only (pad to max_len={stats['max_sample_length']})")
        else:
            print("\n  → Suggested strategy: sliding_window (non-overlapping, window_size≤200)")
    else:
        print("\n  → Suggested strategy: direct (uniform length ≤ 200)")


def _profile_summary(value):
    # Recognized features are numeric in the CLI's automatic profile.
    features = value.get("schema_mapping", {}).get("feature_cols", ())
    return {
        **{key: item for key, item in value.items() if key != "sample_lengths"},
        "feature_types": {name: "numeric" for name in features},
    }
