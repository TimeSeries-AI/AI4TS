"""Read source rows with confirmed roles and ordering."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import

from ...refusals import stated
from ..profiling.dataset import analyze_dataset
from ..temporal import formats


def read_source(csv_path, task, schema_mapping, allow_irregular, categorical_columns=()):
    """Read and validate source roles and ordering without windowing."""
    from ..profiling.dataset import _parse_feature_values

    profile = analyze_dataset(
        csv_path, task_type=task, schema_mapping=schema_mapping, categorical_columns=tuple(categorical_columns)
    )

    schema = profile.schema_mapping
    sample_id_col = schema.sample_id_col
    label_col = schema.label_col
    feature_cols = schema.feature_cols
    roles = [c for c in (sample_id_col, schema.timestamp_col, label_col) if c]
    df = pd.read_csv(csv_path)
    numeric = _parse_feature_values(df, csv_path, roles, feature_cols, categorical_columns)
    if np.isinf(df[numeric].to_numpy(dtype=float)).any():
        raise ValueError("Features contain infinite values")
    if sample_id_col and (df[sample_id_col].isna().any() or df[sample_id_col].eq("").any()):
        raise ValueError("Sample identifiers cannot be missing")
    if schema.timestamp_col:
        raw = df[schema.timestamp_col]
        if raw.isna().any() or raw.astype(str).str.strip().eq("").any():
            raise ValueError("Timestamps cannot be missing")
        ts = formats.strict(raw, schema.timestamp_col)
        keys = [df[sample_id_col], ts] if sample_id_col else [ts]
        if pd.MultiIndex.from_arrays(keys).duplicated().any():
            raise stated(
                ValueError("Duplicate timestamps within a sample"),
                "Inspect the named time role with ai4ts-cli data time-basis. Confirm which reading to keep before using ai4ts-cli data temporal plan --duplicate-policy.",
            )
        if not profile.timestamp_info.is_regular and not allow_irregular:
            raise stated(
                ValueError("Irregular sampling requires explicit record-index analysis"),
                "Use --time-basis observation_index with --time-confirmation only if observation steps are intended. For physical time, inspect with ai4ts-cli data time-basis.",
            )
        df = df.loc[ts.sort_values(kind="stable").index]

    if not feature_cols:
        raise stated(
            ValueError(f"No numeric feature columns found in {csv_path}"),
            "Check the CSV values and include at least one numeric measurement column.",
        )

    return df, profile


def __getattr__(name):
    if name == "_read_source":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.data_protocols.preparation.source_data.read_source")
        return read_source
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
