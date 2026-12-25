"""Read window provenance and separate overlapping samples by role."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil, inf
from statistics import median_low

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
    """The real start of every window and how long it lasts, in nanoseconds, from its first row to after its last."""

    times: list
    spans: list
    length: int
    regular: bool

    def reach(self, index, embargo):
        """When a window has ended and its embargo, given in rows, has passed at the window's own pace."""
        span = self.spans[index]
        return self.times[index] + span + -(-span * embargo // self.length)

    def positions(self, timelines, starts, indices, block):
        """Starts of these windows on one time axis, on which LENGTH steps hold a window of the slowest timeline.

        Typical windows count, since one that spans an outage would make every block as long as the outage. Irregular
        windows can be bursts that lie far apart. Then LENGTH steps last from one burst to the next.

        Time without windows is no evidence, so windows further apart than a BLOCK stand one BLOCK apart: no block holds
        both either way. When a timeline has windows at two instants in a row, these stand no further apart than their
        rows, so an outage inside overlapping windows does not part them.
        """
        windows = defaultdict(list)
        for index in indices:
            windows[timelines[index]].append(index)
        slowest = 1
        for group in windows.values():
            times = sorted({self.times[index] for index in group})
            apart = [] if self.regular else [right - left for left, right in pairwise(times)]
            slowest = max(slowest, median_low(self.spans[index] for index in group), median_low(apart or [0]))
        step = max(slowest // self.length, 1)
        windows_at = defaultdict(dict)
        for index in indices:
            windows_at[self.times[index]][timelines[index]] = starts[index]
        instants = sorted(windows_at)
        first, axis = instants[0], {instants[0]: 0}
        for left, right in pairwise(instants):
            gap = (right - first) // step - (left - first) // step
            before, after = windows_at[left], windows_at[right]
            rows = [after[name] - before[name] for name in before.keys() & after.keys()]
            axis[right] = axis[left] + min(gap, block, *rows)
        return [axis[self.times[index]] for index in indices]


def _clock_refused(message, field="start_times"):
    return refusal(ValueError(message), "DEPENDENCE_GRID_INVALID", variant="window_times", details={"field": field})


def _instants(metadata, field, count):
    column = metadata[field]
    if not isinstance(column, list) or len(column) != count or any(type(value) is not str for value in column):
        raise _clock_refused(f"{field} must have one ISO 8601 text per sample.", field)
    return [int(time) for time in formats.time_index(formats.strict(pd.Series(column), field), unit="ns").asi8]


def read_clock(metadata, provenance, length):
    """Read the optional real start of each window, and its end where the readings are not regular."""
    if "start_times" not in metadata:
        if "end_times" in metadata:
            raise _clock_refused("end_times needs start_times, the real start of each window.", "end_times")
        return None
    if provenance is None:
        raise _clock_refused("start_times needs the timelines and starts of the windows.")
    timelines, starts = provenance
    times = _instants(metadata, "start_times", len(starts))
    windows = defaultdict(list)
    for index in sorted(range(len(starts)), key=lambda index: (starts[index], index)):
        windows[timelines[index]].append(index)
    regular = "end_times" not in metadata
    if regular:
        spans = _regular_spans(windows, starts, times, length)
    else:
        spans = _irregular_spans(windows, starts, times, _instants(metadata, "end_times", len(starts)), length)
    return Clock(times, spans, length, regular)


def _irregular_spans(windows, starts, times, ends, length):
    """The time each window takes. Its last row lasts as long as the average step before it, rounded up."""
    spans = [0] * len(starts)
    for timeline, indices in windows.items():
        rows = {}
        same = all(
            rows.setdefault(row, time) == time
            for index in indices
            for row, time in ((starts[index], times[index]), (starts[index] + length - 1, ends[index]))
        )
        known = sorted(rows)
        if not same or any(rows[right] <= rows[left] for left, right in pairwise(known)):
            raise _clock_refused(
                f"start_times and end_times on timeline {timeline!r} contradict starts: a row that two windows share has "
                "one time, and a later row has a later time.",
                "end_times",
            )
        if len(known) < 2:
            raise _clock_refused(f"Timeline {timeline!r} has one row only, so its sampling step is unknown.")
        for index in indices:
            # A window of one row tells no step, so the average of its timeline stands in.
            first, last = (starts[index], starts[index] + length - 1) if length > 1 else (known[0], known[-1])
            spans[index] = -(-(rows[last] - rows[first]) * length // (last - first))
    return spans


def _regular_spans(windows, starts, times, length):
    """The time each window takes when its timeline is regular. Timelines may differ in their step."""
    spans = [0] * len(starts)
    for timeline, indices in windows.items():
        step = 0
        for left, right in pairwise(indices):
            gap, passed = starts[right] - starts[left], times[right] - times[left]
            if gap and not step:
                step = passed // gap
            if passed != gap * step or (gap and step <= 0):
                raise _clock_refused(
                    f"start_times on timeline {timeline!r} do not advance evenly with starts, so they do not tell when a "
                    "window ends. Add end_times, the time of each window's last row."
                )
        if not step:
            raise _clock_refused(
                f"Timeline {timeline!r} has windows at one position only, so start_times do not tell when they end. Add "
                "end_times, the time of each window's last row."
            )
        for index in indices:
            spans[index] = length * step
    return spans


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
    times = clock.times
    order = sorted(range(len(times)), key=lambda index: (times[index], index))

    def cutoff(windows, fraction):
        # As a decimal, 7% of 100 windows are 7. In binary they are a little more, which would round up to 8.
        return times[windows[len(windows) - ceil(len(windows) * Fraction(str(fraction)))]]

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
        kept = clock.reach(index, embargo) <= boundary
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
        judged = _periods(timelines, clock, roles["train"] + roles["val"])
        facts["period_overlap"] = overlapping_series(judged, _periods(timelines, clock, roles["test"]))
    return {role: sorted(indices) for role, indices in roles.items()}, sorted(purged), facts


def _periods(timelines, clock, indices):
    """From the first to after the last observation of each timeline's windows."""
    periods = {}
    for index in indices:
        start = clock.times[index]
        end = start + clock.spans[index]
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
    if empty := [role for role, values in roles.items() if not values]:
        raise refusal(
            SampleInputError(
                f"There are too few windows: none is left for the {empty[0]} role. Training, validation and test each "
                "need windows of their own, without shared rows.",
                f"Supply more windows or adjust split fractions so earlier window starts can stay "
                f"at least {length + embargo} positions before the next role.",
            ),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "unit": "windows",
                "measured": 0,
                "minimum": 1,
                "role": empty[0],
            },
        )
