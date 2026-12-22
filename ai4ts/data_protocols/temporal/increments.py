"""The increments of a running counter, kept beside its level: one definition for every temporal mode."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

SUFFIX = "@increment"

POLICIES = ("restart", "missing")


def counter_increments(members, values, policy):
    """Each output row's increment of one entity's counter, in output order.

    MEMBERS holds the retained source rows of each output row, in time order; VALUES maps a source row to its
    reading. A reading is present when it is finite. The increment of a row is the sum of the differences between
    consecutive present readings that end in it. It is missing when the row has no present reading
    (``no-reading``), holds the entity's first one (``first-reading``), or its first difference starts before the
    previous output row (``gap``). A reading below half of the one before it is a reset; any smaller fall is a
    correction and stays negative. At a reset, POLICY ``restart`` takes the reading after it as the difference, and
    ``missing`` leaves the row's increment missing (``reset``). POLICY None only counts the falls.

    Returns
    -------
    tuple
        One ``(value, contributors, reason)`` per output row, and the counts of resets, corrections and missing
        increments. CONTRIBUTORS are the source rows read, the earlier reading included.
    """
    cells, counts = [], {"resets": 0, "corrections": 0, "missing_increments": 0}
    last = at = previous = None
    for position, rows in enumerate(members):
        steps, contributors, reason = [], [], None
        for row in rows:
            value = float(values[row])
            if not math.isfinite(value):
                continue
            if not contributors and previous is not None:
                contributors.append(previous)
            contributors.append(row)
            if last is None:
                reason = reason or "first-reading"
            else:
                step = value - last
                if at < position - 1:
                    reason = reason or "gap"
                if value < last and value < last / 2:
                    counts["resets"] += 1
                    if policy == "restart":
                        step = value
                    else:
                        reason = reason or "reset"
                elif value < last:
                    counts["corrections"] += 1
                steps.append(step)
            last, at, previous = value, position, row
        if not contributors:
            reason = "no-reading"
        total = math.nan if reason else math.fsum(steps)
        if math.isinf(total):
            raise ValueError("Increment overflowed finite numerical output")
        counts["missing_increments"] += reason is not None
        cells.append((total, contributors, reason))
    return cells, counts


def output_members(mode, retained, times, first, count, step, origin):
    """The retained rows of each of an entity's COUNT output rows, as the temporal MODE places them."""
    if mode == "normalize":
        return [[row] for row in retained]
    members = [[] for _ in range(count)]
    for row in retained:
        tick = times[row] if mode == "regularize" else origin + (times[row] - origin) // step * step
        members[(tick - first) // step].append(row)
    return members
