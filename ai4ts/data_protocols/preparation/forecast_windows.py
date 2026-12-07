"""Shared forecast start positions and bounded tensor expansion."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from itertools import chain

from ...refusals import stated
from ..contracts.limits import MAX_FORECAST_WINDOW_CELLS, enforce_limit, temporal_limit_remedy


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


def phase_position(phase, rows, positions):
    """Return the entity position that anchors a contiguous role on the shared grid."""
    if phase == "split":
        return 0
    first = positions[rows[0]]
    if positions[rows[-1]] - first + 1 != len(rows):
        raise ValueError("Aligned forecast windows require contiguous rows within each entity and split")
    return first


def known_starts(rows, length, horizon, stride, position=0):
    return range((-position) % stride, rows - length - horizon + 1, stride)


def forecast_starts(rows, length, horizon, stride, full, position=0):
    return chain(known_starts(rows, length, horizon, stride, position), (rows - length,) if full else ())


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
