"""Infer per-entity sampling and resolve requested lengths."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re

import pandas as pd

from ...refusals import refusal, stated
from ..temporal import formats
from .ingestion_preview import _groups


def _sampling(source, roles):
    column = roles.get("timestamp_col")
    result = []
    for sid, group in _groups(source, roles):
        step = None
        if column:
            raw = group[column]
            if pd.to_numeric(raw, errors="coerce").notna().all():
                raise refusal(
                    ValueError("Numeric timestamps need explicit upstream date/unit conversion"),
                    "TIMESTAMP_UNREADABLE",
                    variant="repair_clock",
                    details={"check": "epoch", "column": str(column)},
                    message="The source numeric timestamps lack explicit upstream conversion.",
                )
            times = formats.strict(raw, column)
            differences = times.diff().dropna().dt.total_seconds()
            if len(differences) and differences.nunique() == 1 and differences.iloc[0] > 0:
                step = float(differences.iloc[0])
        result.append({"sample_id": sid, "rows": len(group), "regular_step_seconds": step})
    steps = {item["regular_step_seconds"] for item in result if item["rows"] > 1}
    if len(steps) == 1:  # a series of one row has no interval of its own and follows the others
        step = steps.pop()
        result = [{**item, "regular_step_seconds": step} for item in result]
    return result


class _PlanDescription(dict):
    """Keep live decision signals off the mapping saved as the column account."""

    cadence_choice = False


def _steps(value, sampling, allow_irregular, *, _description=None):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and value.isdecimal() and int(value) > 0:
        return int(value)
    if not isinstance(value, str):
        raise stated(
            ValueError("History/window and horizon require positive steps or an exact duration"),
            "Use a positive integer or exact duration for --window-size and --n-pred-steps.",
            requires_approval=False,
        )
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(s|min|h|d)", value)
    if not match:
        raise stated(
            ValueError("Use positive steps or a duration such as 30min, 24h, 2d"),
            "Correct --window-size or --n-pred-steps using one of those forms.",
            requires_approval=False,
        )
    frequencies = {item["regular_step_seconds"] for item in sampling}
    if allow_irregular or None in frequencies or len(frequencies) != 1:
        if isinstance(_description, _PlanDescription):
            _description.cadence_choice = True
        raise stated(
            ValueError(
                "Duration requires one confirmed regular frequency; use explicit observation steps or preprocess"
            ),
            "Rerun the draft with integer --window-size and --n-pred-steps for observation counts, or inspect the physical cadence with data time-basis before declaring physical durations.",
            requires_approval=False,
        )
    seconds = float(match[1]) * {"s": 1, "min": 60, "h": 3600, "d": 86400}[match[2]]
    count = seconds / frequencies.pop()
    if count <= 0 or not math.isfinite(count) or not count.is_integer():
        raise stated(
            ValueError("Duration must be an exact positive multiple of the sampling interval"),
            "Rerun the draft with --window-size or --n-pred-steps representable as an exact number of observed steps.",
            requires_approval=False,
        )
    return int(count)
