"""
Data transformation pipeline: CSV → PyPOTS-ready H5 + Window Registry.

This module implements the core transformation logic that bridges ai4ts CSV
data (variable-length, multi-sample) to PyPOTS model input (fixed-length 3D
tensors). It also provides reconstruction utilities to reverse the process
after model inference.

Key design decisions:
- Classification tasks: never use sliding windows (labels are per-sample).
  Pad shorter samples to max_len with NaN.
- Non-classification tasks: use non-overlapping sliding windows when samples
  are long (>200 steps) or variable-length. Otherwise, direct pad-to-max.
- All splits happen at SAMPLE_ID level to prevent data leakage.
- A WindowRegistry tracks every output window back to its source.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import
from ai4ts.refusals import refusal

from ..profiling.dataset import SchemaMapping
from .forecast_windows import validate_window_phase, validate_window_stride
from .reconstruction import (
    reconstruct_from_predictions as reconstruct_from_predictions,
)
from .reconstruction import (
    reconstruct_semantic_csv as reconstruct_semantic_csv,
)
from .registry import file_sha256
from .source_data import read_source
from .source_splits import is_shared_split, split_option_problem
from .source_splits import (
    split_by_sample_id as split_by_sample_id,
)
from .source_splits import (
    split_source_rows as split_source_rows,
)
from .source_splits import (
    validate_source_split as validate_source_split,
)
from .window_preparation import (
    _DIRECT_THRESHOLD as _DIRECT_THRESHOLD,
)
from .window_preparation import (
    _align_labels_to_windows as _align_labels_to_windows,
)
from .window_preparation import (
    _determine_strategy as _determine_strategy,
)
from .window_preparation import (
    _extract_sample_labels as _extract_sample_labels,
)
from .window_preparation import (
    _extract_samples as _extract_samples,
)
from .window_preparation import (
    _inject_artificial_missing as _inject_artificial_missing,
)
from .window_preparation import (
    _transform as _transform,
)


def prepare_for_pypots(
    csv_path: str | Path,
    task: str = "imputation",
    window_size: int | None = None,
    missing_rate: float = 0.1,
    set_type: str = "train",
    seed: int = 2024,
    schema_mapping: SchemaMapping | dict | None = None,
    allow_irregular: bool = False,
    row_indices: list[int] | None = None,
    split_info: dict | None = None,
    preprocessing: str | None = None,
    scaler_state: dict | None = None,
    task_state: dict | None = None,
    n_pred_steps: int | None = None,
    target_features: list[str] | None = None,
    feature_units: dict | None = None,
    unit_state: dict | None = None,
    ingestion_plan: dict | None = None,
    covariates: dict | None = None,
    future_csv: str | Path | None = None,
    frequency: str | None = None,
    window_stride: int | None = None,
    window_phase: str | None = None,
) -> dict[str, Any]:
    """Convert a CSV file to PyPOTS-ready arrays with a window registry.

    Parameters
    ----------
    csv_path : str or Path
        Path to the CSV file following the ai4ts data protocol.
    task : str
        Task type: imputation, classification, forecasting, clustering, anomaly_detection.
    window_size : int or None
        Fixed window size for sliding window. If None, auto-determined:
        - Classification: max sample length (no windowing)
        - Others: max sample length if ≤ _DIRECT_THRESHOLD, else 100
    missing_rate : float
        Input masking rate. Standardized train/val/test are masked; legacy raw
        training and full-source inference retain natural observations.
    set_type : str
        One of "train", "val", "test", "full"; full never injects missingness.
    seed : int
        Random seed for reproducibility.
    schema_mapping : SchemaMapping or dict or None
        Confirmed column roles, reused across datasets.
    allow_irregular : bool
        Explicit consent to analyze irregular observations by record index.

    row_indices : list of int or None
        Source record positions assigned to this split, before windowing.
    split_info : dict or None
        Recorded split policy and role.
    preprocessing : str or None
        Opt-in ``standard-v1`` training-only scaling; None retains raw scale.
    scaler_state : dict or None
        Saved training-only state, required for standardized val/test/full.
    task_state : dict or None
        Saved classification/forecasting training roles, windows, and labels.
        Required for their val/test/full preparation; never refitted.
    n_pred_steps : int or None
        Positive forecast horizon, fixed by training state.
    target_features : list of str or None
        Confirmed ordered forecast feature subset, fixed by training state.
    feature_units : dict or None
        Optional confirmed feature units or source-bound unit declaration.
        Independent of column roles and numerical preprocessing.
    ingestion_plan : dict or None
        Optional ready source-bound ingestion plan, checked against actual windows.
    unit_state : dict or None
        Optional saved training units to inherit/check for evaluation inputs.
    covariates : dict or None
        Forecasting-only mapping of selected non-target columns to role, kind,
        and evidence. Omitted columns default to past numeric inputs.
    future_csv : str or Path or None
        Known-covariate horizon for full forecasting, validated against the
        final selected history. Required when the model has lead columns.
    frequency : str or None
        Explicit pandas offset for validating a supplied future CSV.
    window_stride : int or None
        Forecast starts are spaced this many observations apart per entity
        and role. Defaults to the plan's stride or 1.
    window_phase : {"split", "aligned"} or None
        Forecast starts are anchored to the role's first row or to the full
        entity's row positions. Defaults to the plan's phase or "split".

    Returns
    -------
    dict with keys:
        - "X": np.ndarray shape [n_windows, window_size, n_features]
        - "X_ori": np.ndarray (same shape, without artificial missing)
        - "y": np.ndarray [n_windows] (if classification labels exist)
        - "registry": WindowRegistry
        - "profile": DataProfile
    """
    if ingestion_plan is None:
        from ...derived_sources import refuse_saved_result

        # A saved result keeps its lineage and units only through a plan bound to it.
        refuse_saved_result(csv_path, "prepare_plan")
    if covariates is not None and task != "forecasting":
        raise ValueError("Covariate declarations require forecasting")
    if (future_csv is not None or frequency is not None) and (task != "forecasting" or set_type != "full"):
        raise ValueError("A future covariate CSV is only supported for full forecasting")
    if window_stride is not None:
        if task != "forecasting":
            raise ValueError("window_stride is only supported for forecasting")
        validate_window_stride(task, window_stride)
    if window_phase is not None:
        if task != "forecasting":
            raise ValueError("window_phase is only supported for forecasting")
        validate_window_phase(task, window_phase)
    planned_input_width = None
    if ingestion_plan is not None:
        from .ingestion_plans import validate_ingestion_plan
        from .ingestion_preview import verify_prepared_plan

        validate_ingestion_plan(ingestion_plan, csv_path)
        params = ingestion_plan["parameters"]
        if task != ingestion_plan["request"]["task"] or set_type not in ingestion_plan["preview"]:
            raise refusal(
                ValueError("Plan/task/split mismatch"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current task/role differs from the verified declaration.",
                details={"check": "task", "field": "task/role"},
            )
        if schema_mapping is not None and schema_mapping != ingestion_plan["roles"]:
            raise ValueError("Plan/column role override conflict")
        if window_size is not None and window_size != params["window_size"]:
            raise refusal(
                ValueError("Plan/window override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current window_size differs from the verified declaration.",
                details={"check": "window", "field": "window_size"},
            )
        planned_stride = params.get("window_stride", 1)
        if window_stride is not None and window_stride != planned_stride:
            raise refusal(
                ValueError("Plan/window stride override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current window_stride differs from the verified declaration.",
                details={"check": "window", "field": "window_stride"},
            )
        window_stride = planned_stride
        planned_phase = params.get("window_phase", "split")
        if window_phase is not None and window_phase != planned_phase:
            raise refusal(
                ValueError("Plan/window phase override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current window_phase differs from the verified declaration.",
                details={"check": "window", "field": "window_phase"},
            )
        window_phase = planned_phase
        if missing_rate != params["missing_rate"] or seed != params["seed"]:
            raise refusal(
                ValueError("Plan/masking override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current missing_rate/seed differs from the verified declaration.",
                details={"check": "mask", "field": "missing_rate/seed"},
            )
        if n_pred_steps is not None and n_pred_steps != params["horizon"]:
            raise refusal(
                ValueError("Plan/horizon override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current n_pred_steps differs from the verified declaration.",
                details={"check": "horizon", "field": "n_pred_steps"},
            )
        if target_features is not None and target_features != params["targets"]:
            raise refusal(
                ValueError("Plan/target override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current target_features differs from the verified declaration.",
                details={"check": "target", "field": "target_features"},
            )
        planned_covariates = ingestion_plan["request"].get("covariates")
        if planned_covariates is not None:
            if covariates is not None and covariates != planned_covariates:
                raise refusal(
                    ValueError("Plan/covariate override conflict"),
                    "PLAN_OVERRIDE_MISMATCH",
                    variant="inherit",
                    message="The current covariates differs from the verified declaration.",
                    details={"check": "covariate", "field": "covariates"},
                )
            covariates = planned_covariates
        planned_input_width = ingestion_plan["preview"][set_type]["X_shape"][-1]
        expected_rows = ingestion_plan["split"]["rows"].get(set_type)
        if row_indices is not None and row_indices != expected_rows:
            raise ValueError("Plan/source row override conflict")
        if split_info is not None and any(split_info.get(k) != v for k, v in ingestion_plan["split"].items()):
            raise refusal(
                ValueError("Plan/split override conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current split differs from the verified declaration.",
                details={"check": "split", "field": "split"},
            )
        schema_mapping, window_size = ingestion_plan["roles"], params["window_size"]
        allow_irregular = params["allow_irregular"]
        row_indices, split_info = expected_rows, dict(ingestion_plan["split"], role=set_type)
        n_pred_steps, target_features = params["horizon"], params["targets"]
        if ingestion_plan.get("feature_semantics") and unit_state is None:
            unit_state = ingestion_plan["feature_semantics"]
    if field := split_option_problem(set_type, missing_rate):
        error = ValueError("Invalid split role or artificial missing rate")
        if ingestion_plan is not None:
            raise refusal(error, "SPLIT_COVERAGE_INVALID", variant="bound", details={"check": field})
        raise refusal(error, "SPLIT_DECLARATION_INVALID", variant="correct", details={"check": "range", "field": field})
    if task in ("classification", "forecasting", "clustering", "anomaly_detection", "representation"):
        from .task_data import prepare_task

        result = prepare_task(
            csv_path,
            task,
            window_size,
            missing_rate,
            set_type,
            seed,
            schema_mapping,
            allow_irregular,
            row_indices,
            split_info,
            preprocessing,
            scaler_state,
            task_state,
            n_pred_steps,
            target_features,
            feature_units,
            unit_state,
            covariates,
            future_csv=future_csv,
            frequency=frequency,
            planned_input_width=planned_input_width,
            window_stride=1 if window_stride is None else window_stride,
            window_phase="split" if window_phase is None else window_phase,
            ingestion_plan=ingestion_plan,
        )
        if ingestion_plan is not None:
            verify_prepared_plan(ingestion_plan, set_type, result)
        return result
    if task_state is not None or n_pred_steps is not None or target_features is not None:
        raise ValueError("Task state and forecast options require classification/forecasting")
    if preprocessing not in (None, "standard-v1") or (preprocessing and task != "imputation"):
        raise ValueError("standard-v1 currently supports imputation only")
    if scaler_state is not None and preprocessing is None:
        raise ValueError("Scaler state requires explicit standard-v1 preprocessing")
    df, profile = read_source(csv_path, task, schema_mapping, allow_irregular)
    if split_info and (split_info.get("policy") == "entity_chronological" or is_shared_split(split_info)):
        validate_source_split(df, vars(profile.schema_mapping), split_info, task, row_indices, set_type)
    source_df = df
    source_row_count = len(df)
    if row_indices is not None:
        if not row_indices or len(set(row_indices)) != len(row_indices) or not set(row_indices).issubset(df.index):
            raise ValueError("Split row indices must be nonempty, unique and in the source")
        df = df.loc[df.index.isin(row_indices)]
    schema = profile.schema_mapping
    sample_id_col, label_col, feature_cols = schema.sample_id_col, schema.label_col, schema.feature_cols
    from ..metadata.feature_semantics import prepare_feature_semantics

    semantics = prepare_feature_semantics(feature_units, feature_cols, file_sha256(csv_path), unit_state)
    if set_type == "train" and df[feature_cols].isna().all().any():
        raise ValueError("Training features must contain observed values")
    if preprocessing:
        from .scaling import fit_scaler, training_sha256, transform_values, validate_scaler

        if not 0 <= missing_rate < 1:
            raise ValueError("standard-v1 missing rate must be in [0, 1)")
        if scaler_state is None:
            if set_type != "train":
                raise ValueError("standard-v1 requires the saved training scaler for val/test/full")
            scaler_state = fit_scaler(df[feature_cols].to_numpy(), feature_cols)
        training_rows = (split_info or {}).get("rows", {}).get("train")
        training_values = source_df.loc[source_df.index.isin(training_rows), feature_cols] if training_rows else None
        if set_type == "train":
            training_values = df[feature_cols]
        training_sha = training_sha256(training_values, feature_cols) if training_values is not None else None
        validate_scaler(scaler_state, feature_cols, training_sha)
        df = df.copy()
        df[feature_cols] = transform_values(df[feature_cols].to_numpy(), scaler_state)

    # Extract per-sample data arrays
    samples, sample_ids = _extract_samples(df, sample_id_col, feature_cols)

    # Extract per-sample labels if present
    labels = None
    if label_col and task == "classification":
        labels = _extract_sample_labels(df, sample_id_col, label_col)
    elif label_col and pd.to_numeric(df[label_col], errors="coerce").notna().all():
        # Retain the legacy optional numeric y without encoding passthrough strings.
        labels = _extract_sample_labels(
            df.assign(**{label_col: pd.to_numeric(df[label_col])}), sample_id_col, label_col
        )

    # Determine windowing strategy and window_size
    lengths = [s.shape[0] for s in samples]
    is_classification = task == "classification"
    strategy, effective_window_size = _determine_strategy(lengths, is_classification, window_size)

    # Apply transformation
    X_ori, registry = _transform(samples, sample_ids, effective_window_size, strategy, is_classification)
    registry.n_features = len(feature_cols)
    registry.task_type = task
    registry.format_version = 2
    registry.source_sha256 = file_sha256(csv_path)
    registry.source_row_count = source_row_count
    registry.split_info = split_info or {}
    if preprocessing:
        from .scaling import state_sha256

        registry.preprocessing = preprocessing
        registry.scaler_sha256 = state_sha256(scaler_state)
    registry.columns = list(df.columns)
    registry.column_roles = {
        "sample_id_col": sample_id_col,
        "timestamp_col": schema.timestamp_col,
        "label_col": label_col,
        "feature_cols": feature_cols,
    }
    registry.feature_columns = list(feature_cols)
    if semantics is not None:
        from .scaling import state_sha256

        registry.feature_semantics, registry.feature_semantics_sha256 = semantics, state_sha256(semantics)
    registry.ordering = "timestamp" if schema.timestamp_col else "row_order"
    source_rows = (
        {sid: list(group.index) for sid, group in df.groupby(sample_id_col, sort=True)}
        if sample_id_col
        else {0: list(df.index)}
    )
    for entry in registry.entries:
        entry.row_indices = source_rows[entry.original_sample_id][entry.start_step : entry.end_step]

    # Build X (with artificial missing for val/test)
    if preprocessing and set_type != "full":
        split_seed = int(np.random.SeedSequence([seed, ("train", "val", "test").index(set_type)]).generate_state(1)[0])
        # Same MT19937 draws as BenchPOTS point masking under np.random.seed(split_seed), without global RNG state.
        X = _inject_artificial_missing(X_ori, missing_rate, split_seed)
        registry.split_info = dict(
            registry.split_info, masking={"pattern": "point", "seed": split_seed, "rate": missing_rate}
        )
    elif set_type in ("train", "full"):
        X = X_ori.copy()
    else:
        X = _inject_artificial_missing(X_ori, missing_rate, seed)

    # Build labels array aligned to windows
    y = None
    if labels is not None:
        y = _align_labels_to_windows(labels, sample_ids, registry)

    result = {
        "X": X,
        "X_ori": X_ori,
        "registry": registry,
        "profile": profile,
    }
    if preprocessing:
        result["scaler_state"] = scaler_state
    if semantics is not None:
        result["feature_semantics"] = semantics
    valid_mask = np.zeros_like(X_ori, dtype=bool)
    for entry in registry.entries:
        valid_mask[entry.window_id, : entry.actual_length] = True
    result["valid_mask"] = valid_mask
    result["indicating_mask"] = valid_mask & np.isfinite(X_ori) & np.isnan(X)
    if y is not None:
        result["y"] = y

    if ingestion_plan is not None:
        verify_prepared_plan(ingestion_plan, set_type, result)
    return result


def __getattr__(name):
    if name == "_read_source":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.data_protocols.preparation.source_data.read_source")
        return read_source
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
