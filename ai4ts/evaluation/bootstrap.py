"""Paired moving blocks and sufficient statistics on a common timeline."""

# SPDX-License-Identifier: Apache-2.0

from numbers import Integral

import numpy as np
import pandas as pd

from ai4ts.data_protocols.temporal import formats
from ai4ts.refusals import refusal

SHARED_TIME_BLOCKS = "shared_time_blocks"
MIN_BLOCKS = 20
# Splits that keep each entity's rows in time order: without a clock, only these confirm that rows stand in for time.
TIME_ORDERED_SPLITS = ("chronological", "row_order", "entity_chronological")


def cube_root(n):
    """The smallest k with k**3 >= n, computed exactly."""
    k = max(1, round(n ** (1 / 3)))
    while k**3 < n:
        k += 1
    while k > 1 and (k - 1) ** 3 >= n:
        k -= 1
    return k


def default_block(span, floor, season=None, stride=1):
    """The block in positions that a plan uses when none is declared, and the inputs that decided it, in steps.

    The larger of the dependence the evaluation itself creates (FLOOR) and the cube root of the test span, rounded up
    to whole SEASONs when 20 blocks still fit. SPAN counts positions, one every STRIDE steps. The rule works in steps,
    so a block covers the same time at every stride.
    """
    steps = max(int(floor), cube_root(int(span) * stride))
    length = -(-steps // stride)
    if season and season > 1:
        rounded = -(-(-(-steps // season) * season) // stride)
        if span // rounded >= MIN_BLOCKS:
            length = rounded
    rule = {"origin": "default", "span": int(span) * stride, "floor": int(floor), "season": season}
    return length, rule if stride == 1 else {**rule, "stride": stride}


def rows_in_time_order(plan):
    """Whether a plan without a clock confirmed that its rows stand in for time, by a time-ordered split."""
    split = plan.get("split") or {}
    return (split.get("policy") or (plan.get("request") or {}).get("split_policy")) in TIME_ORDERED_SPLITS


def filled_blocks(positions, block):
    """Count the blocks of BLOCK positions that hold any of POSITIONS, which start at 0."""
    positions = np.asarray(positions)
    # The last block keeps the rest of the timeline, as in block_wins.
    last = max((int(positions.max()) + 1) // block - 1, 0)
    return len(np.unique(np.minimum(positions // block, last)))


def bootstrap_settings(span, block, replicates, seed, *, scheme=SHARED_TIME_BLOCKS, units=None, rule=None, filled=None):
    """Describe the resampling of a test of SPAN positions, or say why it is too short for an interval.

    RULE records a default block's inputs. UNITS names whole independent units, which are drawn one by one.
    FILLED counts the blocks that hold data, when some may be empty: an empty block tells nothing.
    """
    for field, value in (("span", span), ("block", block), ("replicates", replicates)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            error = ValueError("Use a positive evaluated span, --block length and --bootstrap replicate count.")
            if field == "block":
                raise refusal(
                    error,
                    "BOOTSTRAP_BLOCK_INVALID",
                    variant="declare_block",
                    details={"check": "length", "unit": "positions", "minimum": 1},
                )
            raise refusal(
                error, "BOOTSTRAP_OPTIONS_INVALID", variant="choice", details={"field": field, "task": "bootstrap"}
            )
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise refusal(
            ValueError("Use a nonnegative integer bootstrap seed."),
            "BOOTSTRAP_OPTIONS_INVALID",
            variant="choice",
            details={"field": "seed", "task": "bootstrap"},
        )
    count = span // block
    settings = {
        "scheme": scheme,
        "block_length": int(block),
        "block_count": int(count),
        "replicates": int(replicates),
        "seed": int(seed),
        **({} if rule is None else {"block_rule": rule}),
    }
    if count >= MIN_BLOCKS and (filled is None or filled >= MIN_BLOCKS):
        return settings
    if count >= MIN_BLOCKS:
        reason = f"Only {filled} of the {count} blocks in the test period hold data. An interval needs at least {MIN_BLOCKS}."
        return {**settings, "scheme": None, "declared": scheme, "reason": reason}
    if units:
        held = f"The test has {count} {units}."
    elif count == 0:
        held = "The test is shorter than one block."
    else:
        length = f"{block} positions" if rule is None else f"{block * rule.get('stride', 1)} steps"
        held = f"The test holds {count} complete {'block' if count == 1 else 'blocks'} of {length}."
    reason = f"{held} An interval needs at least {MIN_BLOCKS}."
    if rule is not None and rule.get("stride", 1) > 1:
        steps = max(rule["floor"], cube_root(rule["span"]))
        # With one position per block, the span between the first and last position decides the count.
        if (span - 1) * rule["stride"] // steps + 1 >= MIN_BLOCKS:
            reason += f" A stride of {steps} steps would leave enough."
    return {**settings, "scheme": None, "declared": scheme, "reason": reason}


def block_edges(span, settings, *, rng=None):
    """Yield sampled contiguous half-open blocks for each replicate."""
    width = min(span, settings["block_length"])
    sizes = np.minimum(width, span - np.arange(0, span, width))
    if rng is None:
        rng = np.random.default_rng(settings["seed"])
    for _ in range(settings["replicates"]):
        starts = rng.integers(0, span - width + 1, size=len(sizes))
        yield starts, starts + sizes


def resampled_sums(statistics, settings):
    """Yield paired sums of additive statistics whose first axis is the timeline."""
    prefix = np.concatenate((np.zeros_like(statistics[:1]), np.cumsum(statistics, axis=0)), axis=0)
    for starts, stops in block_edges(len(statistics), settings):
        yield (prefix[stops] - prefix[starts]).sum(axis=0)


def resampled_indices(span, settings):
    """Yield the same time-block draws for metrics that need score recomputation."""
    for starts, stops in block_edges(span, settings):
        yield np.concatenate([np.arange(start, stop) for start, stop in zip(starts, stops, strict=True)])


def resampled_groups(count, settings):
    """Draw a full cohort of independent groups with replacement, paired across methods."""
    rng = np.random.default_rng(settings["seed"])
    for _ in range(settings["replicates"]):
        yield rng.integers(count, size=count)


def percentile_interval(values):
    """Summarize finite replicates with the paired percentile interval."""
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    return {
        "interval_95": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        "valid_replicates": len(valid),
    }


def paired_means(sums, counts, settings):
    """Resample error differences and counts by time, then average available group means."""
    stats = np.concatenate((counts[..., None], sums), axis=-1)
    results = []
    for sampled in resampled_sums(stats, settings):
        available = sampled[:, 0] > 0
        if available.any():
            results.append((sampled[available, 1:] / sampled[available, :1]).mean(axis=0))
    values = np.asarray(results).reshape(-1, sums.shape[-1])
    return [percentile_interval(values[:, column]) for column in range(values.shape[1])]


def block_wins(stats, block):
    """Count the blocks of a test too short for an interval, and those in which the selected method had less error.

    STATS holds, by position and group, the scored cells and then the summed error differences to each comparator.
    Returns the counts by group, and those of the mean over the groups, with one entry for each comparator.
    """
    width = min(block, len(stats))
    starts = np.arange(len(stats) // width) * width  # the last block keeps the rest of the timeline
    totals = np.add.reduceat(stats, starts, axis=0)
    cells = np.repeat(totals[..., :1], totals.shape[-1] - 1, axis=-1)
    means = np.divide(totals[..., 1:], cells, out=np.full(cells.shape, np.nan), where=cells > 0)
    scored = np.isfinite(means).sum(axis=1)
    macro = np.divide(np.nansum(means, axis=1), scored, out=np.full(scored.shape, np.nan), where=scored > 0)

    def tally(values):
        blocks, won = np.isfinite(values).sum(axis=0), (values < 0).sum(axis=0)
        return [
            {"interval_95": None, "valid_replicates": 0, "blocks": int(n), "blocks_won": int(w)}
            for n, w in zip(blocks, won, strict=True)
        ]

    return [tally(means[:, group]) for group in range(means.shape[1])], tally(macro)


def time_grid(timestamps, step_seconds=None, *, off_grid="off_grid"):
    """Map timestamps to a single ordered grid, keeping gaps on a declared regular cadence.

    OFF_GRID is the fix variant for timestamps that miss the grid: a planned table, or a manifest's own time_grid.
    """
    values = formats.nanos(timestamps)
    if not len(values) or (values == pd.NaT.value).any():
        raise refusal(
            ValueError("Block bootstrap requires a nonempty time grid without missing timestamps."),
            "DEPENDENCE_GRID_INVALID",
            variant="choice",
            details={"field": "timestamps"},
        )
    if step_seconds is None:
        ordered, indices = np.unique(values, return_inverse=True)
        return indices, len(ordered)
    step = round(step_seconds * 1_000_000_000)
    indices, offset = np.divmod(values - values.min(), step)
    if offset.any():
        raise refusal(
            ValueError("Timestamps do not align on one time grid. Use aligned timestamps or a shorter stride."),
            "DEPENDENCE_GRID_INVALID",
            variant=off_grid,
            details={"field": "timestamps"},
        )
    return indices, int(indices.max()) + 1


def read_time_metadata(source, plan):
    """Read the source's ordering columns without retrieving measurement values."""
    roles = plan["roles"]
    time_column = roles["timestamp_col"]
    columns = [column for column in (roles["sample_id_col"], time_column) if column]
    # As the plan and the registry read them: identifiers are their text, never pandas' guess of a type.
    frame = (
        pd.read_csv(source, usecols=columns, dtype=str, keep_default_na=False)
        if columns
        else pd.DataFrame(index=range(plan["source"]["rows"]))
    )
    if time_column:
        order = formats.instants(frame[time_column]).sort_values(kind="stable").index
        frame = frame.loc[order]
    return frame
