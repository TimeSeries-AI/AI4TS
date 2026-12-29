"""Read source rows with confirmed roles and ordering."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import

from ...refusals import refusal
from ..profiling.dataset import analyze_dataset
from ..temporal import formats
from . import values as value_readings


def _step_text(step):
    """STEP as --frequency takes it."""
    seconds = step.total_seconds()
    for unit, size in (("h", 3600), ("min", 60)):
        if seconds % size == 0:
            return f"{seconds / size:.15g}{unit}"
    return f"{seconds:.15g}s"


def _irregularity(times, entities):
    """Say why TIMES have no regular step: absent rows, calendar steps such as months, or uneven times."""
    series = times.sort_values(kind="stable").groupby(entities, sort=False)
    intervals = series.diff().dropna()
    step, none, day, hour = intervals.mode()[0], *map(pd.Timedelta, ("0h", "24h", "1h"))
    calendar_step = "calendar", {}, "The rows follow a calendar step, such as a month, whose length varies."
    if step >= pd.Timedelta("28D"):
        for shift in (
            none,
            pd.Timedelta("14h"),
        ):  # east of Greenwich, by up to 14 h, a local midnight is the day before
            dates = (times + shift).dt
            if dates.day.nunique() == 1 or dates.is_month_end.all():
                return calendar_step
    beside = (intervals + hour) % day  # one hour before, at and one hour after a whole number of days
    changes = beside.ne(hour).sum()
    allowed = (1 + (series.max() - series.min()) / pd.Timedelta("182D")).sum()  # clocks change twice a year
    if step % day == none and beside.isin([none, hour, 2 * hour]).all() and 0 < changes <= allowed:
        return (
            "clock_change",
            {},
            "Some days are an hour longer or shorter, as when the clocks change in spring and autumn.",
        )
    if step % pd.Timedelta(seconds=1) == none and (intervals % step).eq(none).all():
        absent = int((intervals // step - 1).sum())
        return (
            "absent_rows",
            {"common_step": _step_text(step), "absent_rows": absent},
            f"The intervals between rows are {_step_text(step)} or whole multiples of it: {absent} rows are absent.",
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="A future version of pandas will return a BaseOffset object")
        calendar = {pd.infer_freq(formats.time_index(rows)) for _, rows in series if len(rows) > 2}
    if len(calendar) == 1 and None not in calendar:
        return calendar_step
    shortest, longest = _step_text(intervals.min()), _step_text(intervals.max())
    return "uneven", {}, f"The times are uneven: the intervals between rows vary from {shortest} to {longest}."


def read_source(csv_path, task, schema_mapping, allow_irregular, categorical_columns=()):
    """Read and validate source roles and ordering without windowing."""
    from ..profiling.dataset import _fresh, _parse_feature_values

    profile = analyze_dataset(
        csv_path, task_type=task, schema_mapping=schema_mapping, categorical_columns=tuple(categorical_columns)
    )

    schema = profile.schema_mapping
    sample_id_col = schema.sample_id_col
    label_col = schema.label_col
    feature_cols = schema.feature_cols
    roles = [c for c in (sample_id_col, schema.timestamp_col, label_col) if c]
    df = pd.read_csv(_fresh(csv_path))
    numeric = _parse_feature_values(df, csv_path, roles, feature_cols, categorical_columns)
    infinite = np.isinf(df[numeric].to_numpy(dtype=float))
    if infinite.any():
        index = int(np.flatnonzero(infinite.any(axis=0))[0])
        column = list(numeric)[index]
        raw = pd.read_csv(_fresh(csv_path), dtype=str, keep_default_na=False, encoding="utf-8-sig", usecols=[column])
        value_readings.refuse_non_finite(column, raw[column][infinite[:, index]])
    if sample_id_col and (df[sample_id_col].isna().any() or df[sample_id_col].eq("").any()):
        raise refusal(
            ValueError("Sample identifiers cannot be missing"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": sample_id_col},
            message="A source sample identifier is missing.",
        )
    if schema.timestamp_col:
        raw = df[schema.timestamp_col]
        if raw.isna().any() or raw.astype(str).str.strip().eq("").any():
            raise refusal(
                ValueError("Timestamps cannot be missing"),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "missing", "column": schema.timestamp_col},
                message="A source timestamp is missing.",
            )
        ts = formats.strict(raw, schema.timestamp_col)
        keys = [df[sample_id_col], ts] if sample_id_col else [ts]
        if pd.MultiIndex.from_arrays(keys).duplicated().any():
            raise refusal(
                ValueError("Duplicate timestamps within a sample"),
                "SOURCE_TIMESTAMP_MISMATCH",
                variant="choice",
                details={"column": schema.timestamp_col},
                message="The source has duplicate timestamps within a sample.",
            )
        if not profile.timestamp_info.is_regular and not allow_irregular:
            entities = df[sample_id_col] if sample_id_col else pd.Series(0, index=df.index)
            variant, details, message = _irregularity(ts, entities)
            raise refusal(
                ValueError(message),
                "CLOCK_CADENCE_MISMATCH",
                variant=variant,
                details={"check": variant, "column": schema.timestamp_col, **details},
                message=message,
            )
        df = df.loc[ts.sort_values(kind="stable").index]

    if not feature_cols:
        raise refusal(
            ValueError(f"No numeric feature columns found in {csv_path}"),
            "SOURCE_COLUMNS_MISSING",
            variant="select_columns",
            details={"check": "no_numeric_feature"},
            message="The source has no numeric measurement features.",
        )

    return df, profile


def __getattr__(name):
    if name == "_read_source":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.data_protocols.preparation.source_data.read_source")
        return read_source
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
