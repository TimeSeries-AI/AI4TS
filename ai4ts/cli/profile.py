"""Summarize local time-series CSV structure for users and agents."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from itertools import islice
from shlex import quote

import click

from .guidance import present_error
from .json_output import (
    OptionalJsonCommand,
    cli_diagnostics,
    detail_option,
    emit_json_result,
    json_option,
    summary_requested,
)
from .summaries import MAX_ITEMS


@click.command(
    name="profile", cls=OptionalJsonCommand, help="Summarize CSV sample lengths, feature missingness, and sampling"
)
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@click.option(
    "--temporal-result", type=click.Path(exists=True, file_okay=False), help="Verify and profile a temporal result"
)
@click.option(
    "--task",
    default=None,
    type=click.Choice(
        ["imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation"]
    ),
    help="Optional task hint. Without this option, the profile reports an inferred hint.",
)
@json_option
@detail_option
def data_profile(input_path, temporal_result, task):
    """Summarize a dataset's observed structure and sampling."""

    def action():
        from ai4ts.data_protocols.profiling.dataset import analyze_dataset

        value = analyze_dataset(input_path, task_type=task, temporal_result=temporal_result).to_dict()
        value["task_type_source"] = "provided" if task is not None else "inferred"
        return value

    if summary_requested():
        return emit_json_result(
            lambda: dict(schema="ai4ts-data-profile-v1", status="success", **action()),
            project=_profile_summary,
        )

    try:
        with cli_diagnostics():
            d = action()
    except (ValueError, OSError) as error:
        raise click.ClickException(present_error(str(error))) from error
    stats = d["dataset_stats"]
    schema = d["schema_mapping"]
    ts_info = d["timestamp_info"]

    if temporal_result is None:
        print(f"Data Profile: {input_path}")
        source_option = f"--input {quote(input_path)}"
    else:
        result_path = d["temporal_result"]["path"]
        print(f"Temporal result: {result_path}")
        source_option = f"--temporal-result {quote(result_path)}"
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
        print(f"    Full profile: ai4ts-cli data profile {source_option} --detail-output PROFILE.json")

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
    features = value["schema_mapping"]["feature_cols"]
    return {
        **{key: item for key, item in value.items() if key != "sample_lengths"},
        "feature_types": {name: "numeric" for name in features},
    }
