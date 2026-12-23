"""Read window provenance and separate overlapping samples by role."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, inf

import pandas as pd

from ai4ts.data_protocols.temporal import formats
from ai4ts.refusals import refusal

from .periods import overlapping_series


class SampleInputError(ValueError):
    """Sample evaluation input with a concrete fix for CLI callers."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


@dataclass(frozen=True)
class Clock:
    """The real start of every window and the length of one sampling step, in nanoseconds."""

    times: list
    step: int

    @property
    def positions(self):
        """Window starts in sampling steps from the earliest one, on a clock that all timelines share."""
        first = min(self.times)
        return [(time - first) // self.step for time in self.times]


def _clock_refused(message):
    return refusal(
        ValueError(message), "DEPENDENCE_GRID_INVALID", variant="start_times", details={"field": "start_times"}
    )


def read_clock(metadata, provenance):
    """Read the optional real start of each window, which must advance with its position on the timeline."""
    if "start_times" not in metadata:
        return None
    if provenance is None:
        raise _clock_refused("start_times needs the timelines and starts of the windows.")
    timelines, starts = provenance
    column = metadata["start_times"]
    if not isinstance(column, list) or len(column) != len(starts) or any(type(value) is not str for value in column):
        raise _clock_refused("start_times must have one ISO 8601 text per sample.")
    times = [int(time) for time in formats.time_index(formats.strict(pd.Series(column), "start_times"), unit="ns").asi8]
    windows, step = defaultdict(list), None
    for timeline, start, time in zip(timelines, starts, times, strict=True):
        windows[timeline].append((start, time))
    for timeline, pairs in windows.items():
        for (start, time), (later, later_time) in pairwise(sorted(pairs)):
            if step is None and later > start:
                step = (later_time - time) // (later - start)
            if later_time - time != (later - start) * (step or 0) or (step is not None and step <= 0):
                raise _clock_refused(
                    f"start_times on timeline {timeline!r} do not advance by one sampling step per position in starts, "
                    "with the same step on every timeline."
                )
    if step is None:
        raise _clock_refused("start_times needs a timeline with two windows to tell the length of a sampling step.")
    return Clock(times, step)


def read_provenance(metadata, count):
    """Read and validate the paired timeline and start columns."""
    if "timelines" not in metadata and "starts" not in metadata:
        return None
    if "timelines" not in metadata or "starts" not in metadata:
        raise refusal(
            SampleInputError(
                "Window provenance requires both timelines and starts.",
                "Add both manifest columns with one entry per sample.",
            ),
            "SAMPLE_DEPENDENCE_MISSING",
            variant="choice",
            details={"field": "timelines/starts", "sample_count": count},
        )
    timelines, starts = metadata["timelines"], metadata["starts"]
    for name, column in (("timelines", timelines), ("starts", starts)):
        if column is not None and (not isinstance(column, list) or len(column) != count):
            raise SampleInputError(f"{name} must have one entry per sample.", f"Supply {count} entries in {name}.")
    if timelines is None or any(type(value) is not str or not value for value in timelines):
        raise refusal(
            SampleInputError("timelines must contain nonempty strings.", "Name the source timeline for each sample."),
            "SAMPLE_DEPENDENCE_MISSING",
            variant="choice",
            details={"field": "timelines", "sample_count": count},
        )
    if starts is None or any(type(value) is not int or value < 0 for value in starts):
        raise SampleInputError(
            "starts must contain nonnegative integer positions.",
            "Supply each window's start as a nonnegative integer in timeline sampling steps.",
        )
    return timelines, starts


def validate_timeline_entities(timelines, entities):
    """Keep each timeline inside a single entity to protect group splits."""
    owners = {}
    for timeline, entity in zip(timelines, entities, strict=True):
        if owners.setdefault(timeline, entity) != entity:
            raise SampleInputError(
                "Each timeline must belong to one entity.",
                "Give every window of a timeline the same entity, or omit entities for a chronological split.",
            )


def chronological_roles(timelines, starts, length, provided, validation_fraction, test_fraction, *, embargo=0):
    """Round held-out counts up per timeline and purge earlier windows at role boundaries."""
    by_timeline = defaultdict(list)
    for index, timeline in enumerate(timelines):
        by_timeline[timeline].append(index)
    roles = {"train": [], "val": [], "test": []}
    purged = []

    def keep_before(windows, boundary):
        kept = []
        for index in windows:
            if boundary - (starts[index] + length) < embargo:
                purged.append(index)
            else:
                kept.append(index)
        return kept

    for windows in by_timeline.values():
        windows.sort(key=lambda index: (starts[index], index))
        if provided is None:
            cut = len(windows) - ceil(len(windows) * test_fraction)
            pool, test = windows[:cut], windows[cut:]
        else:
            pool, test = _supplied(windows, timelines, starts, length, provided, embargo)
        cut = len(pool) - ceil(len(pool) * validation_fraction)
        train, val = pool[:cut], pool[cut:]
        if embargo and test:
            val = keep_before(val, starts[test[0]])
        boundary = val or (test if embargo else [])
        if boundary:
            train = keep_before(train, starts[boundary[0]])
        if not embargo and provided is None:
            val = keep_before(val, starts[test[0]])
        roles["train"].extend(train)
        roles["val"].extend(val)
        roles["test"].extend(test)

    _require_roles(roles, length, embargo)
    return {role: sorted(indices) for role, indices in roles.items()}, sorted(purged)


def shared_roles(timelines, starts, clock, length, provided, validation_fraction, test_fraction, *, embargo):
    """Cut all timelines at the same times, rounding held-out counts up to whole start times.

    One model learns from every timeline, so none may be fitted or validated in a period in which another is tested. A
    supplied test split stays as it is: only validation is cut, and the timelines that overlap a test are named.
    """
    times, step = clock.times, clock.step
    order = sorted(range(len(times)), key=lambda index: (times[index], index))

    def cutoff(windows, fraction):
        return times[windows[len(windows) - ceil(len(windows) * fraction)]]

    first_test = {}
    if provided is None:
        cutoffs = {"test": cutoff(order, test_fraction)}
        first_test = dict.fromkeys(timelines, cutoffs["test"])
        held_out = {index for index in order if times[index] >= cutoffs["test"]}
    else:
        cutoffs = {}
        by_timeline = defaultdict(list)
        for index in sorted(order, key=lambda index: (starts[index], index)):
            by_timeline[timelines[index]].append(index)
        for timeline, windows in by_timeline.items():
            if test := _supplied(windows, timelines, starts, length, provided, embargo)[1]:
                first_test[timeline] = times[test[0]]
        held_out = {index for index in order if provided[index] == "test"}
    roles, purged = {"train": [], "val": [], "test": sorted(held_out)}, []
    if pool := [index for index in order if index not in held_out]:
        cutoffs["val"] = cutoff(pool, validation_fraction)
    for index in pool:
        role = "train" if times[index] < cutoffs["val"] else "val"
        boundary = min(first_test.get(timelines[index], inf), cutoffs["val"] if role == "train" else inf)
        kept = times[index] + (length + embargo) * step <= boundary
        (roles[role] if kept else purged).append(index)
    _require_roles(roles, length, embargo)

    present = {role: {timelines[index] for index in indices} for role, indices in roles.items()}
    facts = {
        "cutoffs": {role: formats.from_nanos(cutoffs[role]).isoformat() for role in ("val", "test") if role in cutoffs},
        "timelines_without_windows": {
            role: missing for role, names in present.items() if (missing := sorted(set(timelines) - names))
        },
    }
    if provided is not None:
        judged = _periods(timelines, clock, length, roles["train"] + roles["val"])
        facts["period_overlap"] = overlapping_series(judged, _periods(timelines, clock, length, roles["test"]))
    return {role: sorted(indices) for role, indices in roles.items()}, sorted(purged), facts


def _periods(timelines, clock, length, indices):
    """From the first to after the last observation of each timeline's windows."""
    periods = {}
    for index in indices:
        start = clock.times[index]
        end = start + length * clock.step
        first, last = periods.get(timelines[index], (start, end))
        periods[timelines[index]] = (min(first, start), max(last, end))
    return periods


def _supplied(windows, timelines, starts, length, provided, embargo):
    """The training and test windows of one timeline in a supplied split that keeps them apart and in order."""
    for left, right in pairwise(windows):
        if provided[left] != provided[right] and starts[right] - starts[left] < length:
            raise refusal(
                SampleInputError(
                    f"Supplied train and test windows overlap on timeline {timelines[left]!r}. "
                    "A window's observations must belong to one role.",
                    "Remove the supplied split for chronological planning, or supply disjoint windows.",
                ),
                "SPLIT_ISOLATION_INVALID",
                variant="redesign",
                details={"check": "window_overlap", "window": length},
            )
    pool = [index for index in windows if provided[index] == "train"]
    test = [index for index in windows if provided[index] == "test"]
    if embargo and pool and test and starts[pool[-1]] >= starts[test[0]]:
        raise refusal(
            SampleInputError(
                f"Supplied test windows precede training windows on timeline {timelines[windows[0]]!r}. "
                "Chronological evaluation holds out the future.",
                "Assign all supplied training windows before the first test window, or omit the supplied split.",
            ),
            "SPLIT_ISOLATION_INVALID",
            variant="redesign",
            details={"check": "chronology", "train_end": starts[pool[-1]], "test_start": starts[test[0]]},
        )
    return pool, test


def _require_roles(roles, length, embargo):
    if not all(roles.values()):
        raise refusal(
            SampleInputError(
                "Window provenance requires nonempty train, validation and test roles after purging "
                "so evaluation uses separate observations.",
                f"Supply more windows or adjust split fractions so earlier window starts can stay "
                f"at least {length + embargo} positions before the next role.",
            ),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "unit": "windows",
                "measured": 0,
                "minimum": 1,
                "role": next(role for role, values in roles.items() if not values),
            },
        )
