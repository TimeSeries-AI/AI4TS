"""Read source rows with confirmed roles and ordering."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import

from ...refusals import refusal
from ..profiling.dataset import analyze_dataset
from ..temporal import formats
from . import values as value_readings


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
            raise refusal(
                ValueError("Irregular sampling requires explicit record-index analysis"),
                "CLOCK_CADENCE_MISMATCH",
                variant="choice",
                details={"check": "irregular", "column": schema.timestamp_col},
                message="The source is irregularly sampled.",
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
