"""Paired uncertainty for anomaly runs with a declared resampling unit."""

# SPDX-License-Identifier: Apache-2.0

import math
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ..data_protocols.temporal import formats
from .anomaly import _event_bounds, _load, _point_metrics
from .bootstrap import (
    SHARED_TIME_BLOCKS,
    block_edges,
    bootstrap_settings,
    default_block,
    filled_blocks,
    percentile_interval,
    resampled_groups,
    time_grid,
)
from .periods import overlapping_series
from .receipts import read_json
from .verification import compare_values

INDEPENDENT_BLOCKS = "independent_entity_blocks"
SERIES = "series_bootstrap"
PARTS = ("train", "val", "test")
UNDECLARED = "The time grid and entity independence were not declared."


def declared_times(entities):
    """Read the optional clock of each entity's rows, in the order train, val and test, and its regular step."""
    if not any("time_grid" in refs for refs in entities.values()):
        return None, None
    stamps, steps = {}, []
    for name, refs in entities.items():
        total = sum(refs[role]["rows"] for role in PARTS if role in refs)
        grid = refs.get("time_grid")
        if not isinstance(grid, dict):
            raise refusal(
                TypeError("Declare a time_grid object for every anomaly entity."),
                "DEPENDENCE_GRID_INVALID",
                variant="choice",
                details={"field": "time_grid"},
            )
        if set(grid) == {"timestamps"} and isinstance(grid["timestamps"], list):
            times = formats.time_index(formats.strict(pd.Series(grid["timestamps"]), "time_grid.timestamps"), unit="ns")
        elif set(grid) == {"cadence_seconds", "start"} and isinstance(grid["start"], str):
            cadence = grid["cadence_seconds"]
            if (
                isinstance(cadence, bool)
                or not isinstance(cadence, Real)
                or not math.isfinite(cadence)
                or cadence < 1e-9
            ):
                raise refusal(
                    ValueError("Use a positive cadence_seconds of at least one nanosecond."),
                    "DEPENDENCE_GRID_INVALID",
                    variant="choice",
                    details={"field": "cadence_seconds"},
                )
            times = pd.date_range(
                formats.instant(grid["start"], utc=True), periods=total, freq=pd.Timedelta(seconds=cadence)
            ).as_unit("ns")
        else:
            raise refusal(
                ValueError("Set time_grid timestamps, or cadence_seconds and start, for every anomaly entity."),
                "DEPENDENCE_GRID_INVALID",
                variant="choice",
                details={"field": "time_grid"},
            )
        if len(times) != total or times.hasnans or not times.is_monotonic_increasing or not times.is_unique:
            raise refusal(
                ValueError(f"Anomaly time_grid for {name} must have {total} strictly increasing timestamps."),
                "DEPENDENCE_GRID_INVALID",
                variant="choice",
                details={"field": "timestamps"},
            )
        intervals = np.unique(np.diff(times.asi8))
        steps.append(int(intervals[0]) if len(intervals) == 1 else None)
        stamps[name] = times
    return stamps, steps


def period_overlap(entities, plan):
    """Name the entities that are learned from while another is tested, or None when their times are unknown.

    The threshold and the selected detector are shared: they are chosen on the validation scores of all entities, and a
    detector may be trained on all of them as well.
    """
    stamps, _ = declared_times(entities)
    if stamps is None or plan["mode"] == "unlabelled":
        return None
    test_start = {name: len(stamps[name]) - refs["test"]["rows"] for name, refs in entities.items()}
    # With one anomaly per series, validation scores the test part of the series that it holds.
    learned = {name: test_start[name] if plan["mode"] == "point" else len(stamps[name]) for name in entities}

    def period(name, start, stop):
        return stamps[name].asi8[start], stamps[name].asi8[stop - 1] + 1

    return overlapping_series(
        {name: period(name, 0, learned[name]) for name in plan["roles"]["val"]},
        {name: period(name, test_start[name], len(stamps[name])) for name in plan["roles"]["test"]},
    )


def declared_grid(entities):
    """Resolve an optional chronology for each entity's concatenated train, val and test rows."""
    stamps, steps = declared_times(entities)
    if stamps is None:
        return None, None
    step = steps[0] / 1e9 if steps[0] and len(set(steps)) == 1 else None
    indices, _ = time_grid([item for times in stamps.values() for item in times], step, off_grid="choice")
    by_entity = dict(
        zip(stamps, np.split(indices, np.cumsum([len(times) for times in stamps.values()])[:-1]), strict=True)
    )
    return by_entity, step


def _event_length(truth, coordinates):
    starts, stops = _event_bounds(truth)
    return int(np.max(coordinates[stops] - coordinates[starts] + 1, initial=0))


def _pretest_length(root, entities, coordinates):
    lengths = []
    for name, refs in entities.items():
        parts = ("train", "val") if "train_truth" in refs else ("val",)
        truth = np.concatenate([_load(root, refs[role + "_truth"]) for role in parts])
        if truth.ndim != 1 or not np.isin(truth, [0, 1]).all():
            raise refusal(
                ValueError(f"Expected binary training and validation labels for {name}."),
                "BOOTSTRAP_LABELS_INVALID",
                variant="rerun",
                details={"role": "train/val"},
            )
        end = refs["train"]["rows"] + refs["val"]["rows"]
        lengths.append(_event_length(truth.astype(bool), coordinates[name][end - len(truth) : end]))
    return max(lengths)


def _block_length(block, step):
    value = str(block)
    if value.isdecimal() and int(value) > 0:
        return int(value)
    if step:
        try:
            length = math.ceil(pd.Timedelta(value).total_seconds() / step)
            if length > 0:
                return length
        except (ValueError, OverflowError):
            pass
    raise refusal(
        ValueError("Use --block with a positive observation count or a duration on a regular clock."),
        "BOOTSTRAP_BLOCK_INVALID",
        variant="declare_block",
        details={"check": "unit", "unit": "observations"},
    )


def plan_bootstrap(source, plan, *, replicates=None, block=None, independent_entities=False):
    """Bind the resampling scheme, checking only source ordering and pretest label arrays."""
    mode = plan["mode"]
    if mode == "unlabelled":
        return None
    if replicates is None:
        replicates = 1000
    seed = plan["seed"]
    if mode == "single":
        if block is not None or independent_entities:
            raise refusal(
                ValueError(
                    "Single-anomaly intervals resample series. --block and --independent-entities apply to point labels."
                ),
                "BOOTSTRAP_OPTIONS_INVALID",
                variant="choice",
                details={"field": "block/independent_entities", "task": "anomaly_detection"},
            )
        return bootstrap_settings(len(plan["roles"]["test"]), 1, replicates, seed, scheme=SERIES, units="series")

    source = Path(source)
    entities = read_json(source)["entities"]
    coordinates, step = declared_grid(entities)
    if coordinates is not None and independent_entities:
        raise refusal(
            ValueError("Use the declared common time grid or --independent-entities."),
            "DEPENDENCE_GRID_INVALID",
            variant="choice",
            details={"field": "independent_entities"},
        )
    if coordinates is None and not independent_entities:
        return {"scheme": None, "reason": UNDECLARED}
    if coordinates is None:
        coordinates = {
            name: np.arange(sum(refs[role]["rows"] for role in ("train", "val", "test")))
            for name, refs in entities.items()
        }
    longest = _pretest_length(source.parent, entities, coordinates)
    test = [coordinates[name][-refs["test"]["rows"] :] for name, refs in entities.items()]
    span = (
        min(map(len, test))
        if independent_entities
        else max(part[-1] for part in test) - min(part[0] for part in test) + 1
    )
    rule = None
    if block is None:
        # A block shorter than a labelled event would split the dependence the event itself carries.
        length, rule = default_block(span, longest)
    else:
        length = _block_length(block, step)
        if length < longest:
            raise refusal(
                ValueError(
                    f"--block has {length} observations, below the longest labelled event ({longest}) before test."
                ),
                "BOOTSTRAP_BLOCK_INVALID",
                variant="declare_block",
                details={"check": "event_span", "unit": "observations", "measured": length, "minimum": longest},
            )
    scheme = INDEPENDENT_BLOCKS if independent_entities else SHARED_TIME_BLOCKS
    ticks = np.concatenate(test)
    filled = None if independent_entities else filled_blocks(ticks - ticks.min(), length)
    return {
        **bootstrap_settings(span, length, replicates, seed, scheme=scheme, rule=rule, filled=filled),
        "block": None if block is None else str(block),
        "longest_pretest_event": longest,
    }


def _fragments(groups, settings):
    """Draw paired timeline fragments while keeping entity and block boundaries separate."""
    if settings["scheme"] == INDEPENDENT_BLOCKS:
        rng = np.random.default_rng(settings["seed"])
        edges = [block_edges(len(rows), settings, rng=rng) for rows, _ in groups]
        for draw in zip(*edges, strict=True):
            yield [
                rows[start:stop]
                for (rows, _), (starts, stops) in zip(groups, draw, strict=True)
                for start, stop in zip(starts, stops, strict=True)
            ]
    else:
        offset = min(ticks[0] for _, ticks in groups)
        span = int(max(ticks[-1] for _, ticks in groups) - offset + 1)
        for starts, stops in block_edges(span, settings):
            parts = []
            for rows, ticks in groups:
                edges = np.searchsorted(ticks, np.column_stack((starts, stops)) + offset)
                parts.extend(rows[start:stop] for start, stop in edges if stop > start)
            yield parts


def interval_evidence(source, plan, positions, tables, rows, selected, settings):
    """Return percentile intervals from the frozen thresholds or single-series hits."""
    names = [row["method"] for row in rows if row["method"] in tables and row["kind"] == "fit_free"] or list(tables)
    baselines = [name for name in names if name != selected]
    results = {name: {} for name in baselines}
    metrics = {row["method"]: row["metrics"] for row in rows if row["method"] in tables}
    if settings["scheme"] == SERIES:
        hits = metrics[selected]["hits"]
        for name in baselines:
            difference = np.array([int(hit) - int(metrics[name]["hits"][entity]) for entity, hit in hits.items()])
            draws = resampled_groups(len(hits), settings)
            results[name]["top1_accuracy"] = percentile_interval([difference[draw].mean() for draw in draws])
        return {"comparison": results}

    entities = read_json(source)["entities"]
    coordinates, _ = declared_grid(entities)
    groups = [
        (indices, coordinates[entity][-len(indices) :] if coordinates is not None else np.arange(len(indices)))
        for entity, indices in positions.frame.groupby("entity", sort=False).indices.items()
    ]
    truth = positions.truth.astype(bool)
    longest = max(_event_length(truth[indices], ticks) for indices, ticks in groups)
    metric_names = [name for name in metrics[selected] if name.endswith(("f1", "pr_auc"))]
    replicates = {name: {metric: [] for metric in metric_names} for name in baselines}
    if baselines:
        for parts in _fragments(groups, settings):
            if not parts:
                continue
            indices = np.concatenate(parts)
            slices = np.split(np.arange(len(indices)), np.cumsum([len(part) for part in parts])[:-1])
            paired = {
                name: _point_metrics(
                    tables[name].values[indices], truth[indices], slices, positions.version, metrics[name]["threshold"]
                )
                for name in (selected, *baselines)
            }
            for name in baselines:
                for metric in metric_names:
                    left, right = paired[selected][metric], paired[name][metric]
                    if left is not None and right is not None:
                        replicates[name][metric].append(left - right)
    return {
        "longest_test_event": longest,
        "comparison": {
            name: {metric: percentile_interval(values) for metric, values in by_metric.items()}
            for name, by_metric in replicates.items()
        },
    }


def verify_intervals(source, plan, state, selection, result, attempt, tables, positions):
    """Authenticate the declared resampling settings and reproduce saved intervals."""
    if (settings := state.get("bootstrap")) is None:
        return
    expected = plan_bootstrap(
        source,
        plan,
        replicates=settings.get("replicates"),
        block=settings.get("block"),
        independent_entities=(settings["scheme"] or settings.get("declared")) == INDEPENDENT_BLOCKS,
    )
    for label, actual in (
        ("run", settings),
        ("selection", selection.get("bootstrap")),
        ("test", result.get("bootstrap")),
        ("attempt", attempt.get("bootstrap")),
    ):
        compare_values(actual, expected, f"{label}.bootstrap")
    if settings["scheme"] is not None:
        fields = interval_evidence(
            source, plan, positions, tables, result["candidates"], selection["selected_method"], settings
        )
        for key, value in fields.items():
            compare_values(result.get(key), value, f"test.{key}")
