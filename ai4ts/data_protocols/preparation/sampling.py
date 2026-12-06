"""Infer per-entity sampling and resolve requested lengths."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re

import pandas as pd

from ...refusals import stated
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
                raise stated(
                    ValueError("Numeric timestamps need explicit upstream date/unit conversion"),
                    "Convert the clock using its verified epoch unit and declare the converted column with --timestamp.",
                )
            times = formats.strict(raw, column)
            differences = times.diff().dropna().dt.total_seconds()
            if len(differences) and differences.nunique() == 1 and differences.iloc[0] > 0:
                step = float(differences.iloc[0])
        result.append({"sample_id": sid, "rows": len(group), "regular_step_seconds": step})
    return result


def _steps(value, sampling, allow_irregular):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and value.isdecimal() and int(value) > 0:
        return int(value)
    if not isinstance(value, str):
        raise stated(
            ValueError("History/window and horizon require positive steps or an exact duration"),
            "Use a positive integer or exact duration for --window_size and --n_pred_steps.",
        )
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(s|min|h|d)", value)
    if not match:
        raise stated(
            ValueError("Use positive steps or a duration such as 30min, 24h, 2d"),
            "Correct --window_size or --n_pred_steps using one of those forms.",
        )
    frequencies = {item["regular_step_seconds"] for item in sampling}
    if allow_irregular or None in frequencies or len(frequencies) != 1:
        raise stated(
            ValueError(
                "Duration requires one confirmed regular frequency; use explicit observation steps or preprocess"
            ),
            "If observation counts are intended, pass integer --window_size and --n_pred_steps. For physical time, verify the cadence with ai4ts-cli data time-basis.",
        )
    seconds = float(match[1]) * {"s": 1, "min": 60, "h": 3600, "d": 86400}[match[2]]
    count = seconds / frequencies.pop()
    if count <= 0 or not math.isfinite(count) or not count.is_integer():
        raise stated(
            ValueError("Duration must be an exact positive multiple of the sampling interval"),
            "Set --window_size or --n_pred_steps to a duration divisible by the observed cadence.",
        )
    return int(count)
