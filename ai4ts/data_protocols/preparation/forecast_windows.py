"""Shared forecast start positions and bounded tensor expansion."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from itertools import chain

from ...refusals import stated
from ..contracts.limits import MAX_FORECAST_WINDOW_CELLS, enforce_limit, temporal_limit_remedy
from ..temporal import formats


def validate_window_stride(task, stride):
    if type(stride) is not int or stride < 1:
        raise stated(
            ValueError("window_stride must be a positive integer"),
            "Set --window-stride to an integer of at least 1.",
            requires_approval=False,
        )
    if stride != 1 and task != "forecasting":
        raise ValueError("window_stride is only supported for forecasting")


def validate_window_phase(task, phase):
    if not isinstance(phase, str) or phase not in ("split", "aligned"):
        raise stated(
            ValueError("window_phase must be 'split' or 'aligned'"),
            "Set --window-phase split or --window-phase aligned.",
            requires_approval=False,
        )
    if phase == "aligned" and task != "forecasting":
        raise ValueError("window_phase is only supported for forecasting")


def clock_offsets(phase, source, roles):
    """Each series' distance from the first time of SOURCE, in its own steps, so aligned windows share one clock.

    Two series that start at different times would otherwise count a stride from their own first record, and their
    forecast origins would not meet. A phase or a table without this need has no offsets.
    """
    entity, clock = roles.get("sample_id_col"), roles.get("timestamp_col")
    if phase != "aligned" or not entity or not clock:
        return {}
    # Two records give a series' start and step, and every reader of a role holds them, so all count alike.
    head = source.groupby(entity, sort=True).head(2)
    times = formats.strict(head[clock], clock)
    offsets = {}
    for sid, pair in times.groupby(head[entity], sort=True):
        if len(pair) == 2:
            offsets[sid] = round((pair.iloc[0] - times.min()) / (pair.iloc[1] - pair.iloc[0]))
    return offsets


def phase_position(phase, rows, positions, offset=0):
    """Return the position, on the clock that the series share, that anchors a contiguous role."""
    if phase == "split":
        return 0
    first = positions[rows[0]]
    if positions[rows[-1]] - first + 1 != len(rows):
        raise ValueError("Aligned forecast windows require contiguous rows within each entity and split")
    return first + offset


def known_starts(rows, length, horizon, stride, position=0):
    return range((-position) % stride, rows - length - horizon + 1, stride)


def forecast_starts(rows, length, horizon, stride, full, position=0):
    return chain(known_starts(rows, length, horizon, stride, position), (rows - length,) if full else ())


def series_without_windows(groups, selected, length, horizon, stride, phase, offsets):
    """The series of GROUPS that have no complete forecast window among the SELECTED rows."""
    names = []
    for sid, original in groups:
        rows = [int(i) for i in original.index if i in selected]
        position = original.index.get_loc(rows[0]) + offsets.get(sid, 0) if rows and phase == "aligned" else 0
        if not known_starts(len(rows), length, horizon, stride, position):
            names.append(sid)
    return names


def forecast_window_count(rows, length, horizon, stride, full, position=0):
    return len(known_starts(rows, length, horizon, stride, position)) + int(full)


def check_forecast_budget(spans, length, horizon, stride, full, features, targets, role, *, temporal_result=None):
    """Bound one role, using monotone stride search for grids starting at zero."""
    cells_per_window = length * features + horizon * targets

    def cells(step):
        return cells_per_window * sum(
            forecast_window_count(n, length, horizon, step, full, position) for n, position in spans
        )

    measured = cells(stride)
    budget = MAX_FORECAST_WINDOW_CELLS
    if measured <= budget:
        return
    remedy = "Use a shorter window or select fewer input features"
    # With nonzero positions, changing the stride can move the first aligned start in either direction.
    search = {"stride_search": "not_evaluated"}
    if not any(position for _, position in spans):
        low, high = stride + 1, max(n for n, _ in spans)
        if cells(high) > budget:
            remedy = f"No --window-stride fits this budget. {remedy}"
            search = {"stride_search": "no_fit"}
        else:
            while low < high:
                mid = (low + high) // 2
                if cells(mid) <= budget:
                    high = mid
                else:
                    low = mid + 1
            remedy = f"Use --window-stride {low}, a shorter window, or fewer input features"
            search = {"stride_search": "found", "min_stride": low}
    remedy = temporal_limit_remedy(remedy, temporal_result)
    enforce_limit(
        measured,
        budget,
        f"Prepared forecast windows ({role} role)",
        "cells",
        remedy,
        budget="forecast_window_cells",
        search=search,
    )
