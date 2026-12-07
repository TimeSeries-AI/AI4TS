"""Shared time-block intervals for held-out imputation errors."""

# SPDX-License-Identifier: BSD-3-Clause

import math

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.scaling import validate_scaler
from ai4ts.refusals import refusal

from .bootstrap import bootstrap_settings, percentile_interval, read_time_metadata, resampled_sums, time_grid
from .verification import compare_values


def plan_bootstrap(source, plan, *, replicates, block, seed):
    """Check the test span from ordering metadata and return settings and row coordinates."""
    roles = plan["roles"]
    frame = read_time_metadata(source, plan)
    frame = frame.loc[frame.index.isin(plan["split"]["rows"]["test"])]
    cadence = {item["regular_step_seconds"] for item in plan["sampling"]}
    step = cadence.pop() if plan["time_basis"] == "regular_timestamp" and len(cadence) == 1 else None
    if block is None:
        if step != 3600:
            raise refusal(
                ValueError("Set --block for imputation data without a regular hourly cadence."),
                "BOOTSTRAP_BLOCK_REQUIRED",
                variant="choice",
                details={"method": "imputation_bootstrap"},
            )
        block = "7d"
    block = str(block)
    if block.isdecimal():
        length = int(block)
    elif step:
        try:
            length = math.ceil(pd.Timedelta(block).total_seconds() / step)
        except (ValueError, OverflowError) as error:
            raise refusal(
                ValueError("Use --block with a duration such as 7d or a positive observation count."),
                "BOOTSTRAP_BLOCK_INVALID",
                variant="declare_block",
                details={"check": "unit", "unit": "observations"},
            ) from error
    else:
        raise refusal(
            ValueError("Use --block with a positive number of observations for this imputation plan."),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "unit", "unit": "observations"},
        )

    if time_column := roles["timestamp_col"]:
        positions, span = time_grid(frame[time_column], step)
    else:
        if (entity := roles["sample_id_col"]) and frame[entity].nunique() > 1:
            raise refusal(
                ValueError("Shared imputation blocks require a timestamp for multiple entities."),
                "DEPENDENCE_GRID_INVALID",
                variant="choice",
                details={"field": "timestamp"},
            )
        span = len(frame)
        positions = np.arange(span)
    settings = bootstrap_settings(span, length, 1000 if replicates is None else replicates, seed)
    return {**settings, "block": block}, (pd.Series(positions, index=frame.index), span)


def paired_intervals(tables, selected, positions, scaler, settings, grid):
    """Compare scaled absolute errors at shared held-out cells for every evaluated comparator."""
    names = [name for name in tables if name != selected]
    if not names:
        return {}
    timeline, span = grid
    times = timeline.loc[positions.frame["time_row"]].to_numpy()
    features = pd.Index(positions.features).get_indexer(positions.frame["feature"])
    scales = np.asarray(validate_scaler(scaler, positions.features)["scale"])[features]
    stats = np.zeros((span, len(positions.features), len(names) + 1))
    np.add.at(stats[..., 0], (times, features), 1)
    picked = np.abs(tables[selected].values - positions.truth)
    for index, name in enumerate(names, 1):
        other = np.abs(tables[name].values - positions.truth)
        np.add.at(stats[..., index], (times, features), (picked - other) / scales)
    samples = np.asarray(list(resampled_sums(stats, settings)))
    counts = samples[..., :1]
    sums = samples[..., 1:]
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    available = (counts > 0).sum(axis=1)
    total = np.nansum(means, axis=1)
    macro = np.divide(total, available, out=np.full_like(total, np.nan), where=available > 0)
    return {
        name: {
            "macro": percentile_interval(macro[:, i]),
            "per_feature": {
                feature: percentile_interval(means[:, j, i]) for j, feature in enumerate(positions.features)
            },
        }
        for i, name in enumerate(names)
    }


def verify_intervals(source, plan, state, selection, result, attempt, tables, positions, scaler):
    """Recompute bootstrap evidence after the caller has replayed the held-out positions."""
    if (settings := state.get("bootstrap")) is None:
        return
    expected, grid = plan_bootstrap(
        source, plan, replicates=settings["replicates"], block=settings["block"], seed=state["identity"]["seed"]
    )
    compare_values(settings, expected, "run.bootstrap")
    compare_values(selection.get("bootstrap"), expected, "selection.bootstrap")
    compare_values(result.get("bootstrap"), expected, "test.bootstrap")
    compare_values(attempt.get("bootstrap"), expected, "test_access.bootstrap")
    intervals = paired_intervals(tables, selection["selected_method"], positions, scaler, expected, grid)
    compare_values(result.get("comparison"), intervals, "test.comparison")
