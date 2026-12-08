"""Read window provenance and separate overlapping samples by role."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from itertools import pairwise
from math import ceil

from ai4ts.refusals import refusal


class SampleInputError(ValueError):
    """Sample evaluation input with a concrete fix for CLI callers."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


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
    return {role: sorted(indices) for role, indices in roles.items()}, sorted(purged)
