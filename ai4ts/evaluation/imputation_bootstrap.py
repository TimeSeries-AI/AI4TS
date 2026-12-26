"""Shared time-block intervals for held-out imputation errors."""

# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.scaling import validate_scaler
from ai4ts.refusals import refusal

from .bootstrap import (
    MIN_BLOCKS,
    block_wins,
    bootstrap_settings,
    default_block,
    percentile_interval,
    read_time_metadata,
    resampled_sums,
    rows_in_time_order,
    time_grid,
)
from .verification import compare_values

_GROUPS_AT_ONCE = 64


def plan_bootstrap(source, plan, *, replicates, block, seed):
    """Check the test span from ordering metadata and return settings and row coordinates."""
    roles = plan["roles"]
    frame = read_time_metadata(source, plan)
    frame = frame.loc[frame.index.isin(plan["split"]["rows"]["test"])]
    cadence = {item["regular_step_seconds"] for item in plan["sampling"]}
    step = cadence.pop() if plan["time_basis"] == "regular_timestamp" and len(cadence) == 1 else None
    length = None if block is None else _declared_length(str(block), step)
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
        if length is None and not rows_in_time_order(plan):
            raise refusal(
                ValueError(
                    "Without a clock, a default block needs rows confirmed in time order by a chronological or "
                    "row-order split. Declare --block in observations, or plan with such a split."
                ),
                "BOOTSTRAP_BLOCK_REQUIRED",
                variant="choice",
                details={"method": "imputation_bootstrap"},
            )
        span = len(frame)
        positions = np.arange(span)
    rule = None
    if length is None:
        # The model reads whole windows, so errors within one window share its context.
        length, rule = default_block(span, plan["parameters"]["window_size"])
    settings = bootstrap_settings(span, length, 1000 if replicates is None else replicates, seed, rule=rule)
    return {**settings, "block": None if block is None else str(block)}, (pd.Series(positions, index=frame.index), span)


def _declared_length(block, step):
    """A declared block in observations: a count, or a duration on a regular clock."""
    if block.isdecimal():
        return int(block)
    if step:
        try:
            return math.ceil(pd.Timedelta(block).total_seconds() / step)
        except (ValueError, OverflowError) as error:
            raise refusal(
                ValueError("Use --block with a duration such as 7d or a positive observation count."),
                "BOOTSTRAP_BLOCK_INVALID",
                variant="declare_block",
                details={"check": "unit", "unit": "observations"},
            ) from error
    raise refusal(
        ValueError("Use --block with a positive number of observations for this imputation plan."),
        "BOOTSTRAP_BLOCK_INVALID",
        variant="declare_block",
        details={"check": "unit", "unit": "observations"},
    )


def paired_intervals(tables, selected, positions, scaler, settings, grid):
    """Compare standardized absolute errors at shared held-out cells for every evaluated comparator.

    `macro_mae` and `micro_mae` weight the cells as the scores of the same names do, so an interval judges the metric
    that the methods were selected on. A test too short for an interval gives the blocks that the selected method won.
    """
    names = [name for name in tables if name != selected]
    if not names:
        return {}
    timeline, span = grid
    times = timeline.loc[positions.frame["time_row"]].to_numpy()
    features = pd.Index(positions.features).get_indexer(positions.frame["feature"])
    entities, scored = pd.factorize(positions.frame["entity"])
    scales = np.asarray(validate_scaler(scaler, positions.features)["scale"])[features]
    picked = np.abs(tables[selected].values - positions.truth)
    cells = np.column_stack(
        [np.ones(len(times))] + [(picked - np.abs(tables[name].values - positions.truth)) / scales for name in names]
    )

    def supported(values, won):
        """Blocks without held-out cells tell nothing, however long the test span is."""
        return [percentile_interval(values[:, i]) if row["blocks"] >= MIN_BLOCKS else row for i, row in enumerate(won)]

    width = min(settings["block_length"], span)
    blocks = np.minimum(times // width, span // width - 1)  # as in block_wins, the last block keeps the rest

    def summed(rows, groups, shape, chosen=slice(None)):
        stats = np.zeros((*shape, cells.shape[1]))
        np.add.at(stats, (rows[chosen], groups[chosen]), cells[chosen])
        return stats

    def compare(groups, count):
        """Compare the mean errors within each group of cells, and their average over the groups."""
        by_group, average = block_wins(summed(blocks, groups, (span // width, count)), 1)
        if settings["scheme"] is None:
            return by_group, average
        # A table of all test steps and thousands of entities does not fit in memory, and the test is already used here.
        samples = np.concatenate(
            [
                np.asarray(list(resampled_sums(summed(times, groups - start, (span, size), chosen), settings)))
                for start in range(0, count, _GROUPS_AT_ONCE)
                for size in [min(_GROUPS_AT_ONCE, count - start)]
                for chosen in [(groups >= start) & (groups < start + size)]
            ],
            axis=1,
        )
        counts, sums = samples[..., :1], samples[..., 1:]
        means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        available = (counts > 0).sum(axis=1)
        total = np.nansum(means, axis=1)
        averages = np.divide(total, available, out=np.full_like(total, np.nan), where=available > 0)
        return [supported(means[:, group], won) for group, won in enumerate(by_group)], supported(averages, average)

    per_feature, _ = compare(features, len(positions.features))
    _, macro = compare(entities, len(scored))
    _, micro = compare(np.zeros_like(entities), 1)
    return {
        name: {
            "macro_mae": macro[i],
            "micro_mae": micro[i],
            "per_feature": {feature: per_feature[j][i] for j, feature in enumerate(positions.features)},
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
