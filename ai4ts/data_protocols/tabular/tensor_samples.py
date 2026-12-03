"""Build model input tensors from prepared tabular samples."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts.constants import COL_NAME_SAMPLE_ID
from ..contracts.enums import MissingValueStrategy
from ..contracts.schemas import ProcessingConfig, TensorDescriptor
from .array_operations import (
    compute_n_samples,
    compute_sliding_stride,
    create_missing_mask,
    create_padding_mask,
    forward_fill,
    inject_artificial_missing,
    insert_anchor_points,
    pad_sequence,
)


def build_tensor_samples(
    self,
    include_forecasting: bool = False,
    include_classification: bool = False,
    training_mode: bool = True,
) -> dict[str, Any]:
    if self._df is None or self.metadata is None:
        raise RuntimeError("No data loaded. Call from_csv/from_numpy/from_dataframe first.")

    df = self._df
    config = self.config
    if config.missing_value_strategy not in (MissingValueStrategy.NAN_KEEP, MissingValueStrategy.FORWARD_FILL):
        raise ValueError("Sample conversion supports only nan_keep and forward_fill.")
    meta = self.metadata
    numeric_cols = meta.numeric_feature_names
    n_features = len(numeric_cols)
    max_steps = config.max_input_steps  # ts_context_len + n_anchor_points

    # Determine forecasting features
    fore_features = config.forecasting_features or numeric_cols
    n_fore = len(fore_features) if include_forecasting else 0

    # Group samples
    sample_groups = df.groupby(COL_NAME_SAMPLE_ID, sort=False)
    is_single = meta.is_single_sample

    # Compute windowing for single-sample
    if is_single:
        total_len = len(df)
        stride = config.sliding_stride or compute_sliding_stride(total_len, config.ts_context_len)
        n_samples = compute_n_samples(total_len, config.ts_context_len, stride)
    else:
        n_samples = meta.n_samples
        stride = 1  # not used for multi-sample

    # Pre-allocate arrays
    X_all = np.zeros((n_samples, max_steps, n_features), dtype=np.float32)
    mask_all = np.zeros_like(X_all)
    pad_mask_all = np.zeros((n_samples, max_steps, max_steps), dtype=bool)
    sample_lengths = []

    X_ori_all = None
    ind_mask_all = None
    if training_mode:
        X_ori_all = np.zeros_like(X_all)
        ind_mask_all = np.zeros_like(X_all)

    fore_target_all = None
    fore_mask_all = None
    if include_forecasting:
        fore_target_all = np.zeros((n_samples, config.forecasting_horizon, n_fore), dtype=np.float32)
        fore_mask_all = np.zeros_like(fore_target_all)

    clas_target_all = None
    if include_classification and meta.classification_target_names:
        clas_target_all = np.zeros(n_samples, dtype=np.int64)

    # Process each sample
    rng = np.random.default_rng(42) if training_mode else None

    if is_single:
        data_array = df[numeric_cols].values.astype(np.float32)
        for i in range(n_samples):
            start = i * stride
            end = start + config.ts_context_len
            segment = data_array[start : min(end, len(data_array))]
            self._process_sample(
                i,
                segment,
                n_features,
                max_steps,
                config,
                rng,
                X_all,
                mask_all,
                pad_mask_all,
                sample_lengths,
                X_ori_all,
                ind_mask_all,
                training_mode,
            )
            if include_forecasting:
                fore_start = min(end, len(data_array))
                fore_end = min(fore_start + config.forecasting_horizon, len(data_array))
                fore_cols_idx = [numeric_cols.index(f) for f in fore_features]
                if fore_start < len(data_array):
                    fore_seg = data_array[fore_start:fore_end, :][:, fore_cols_idx]
                    fore_len = fore_seg.shape[0]
                    fore_target_all[i, :fore_len] = fore_seg
                    fore_mask_all[i, :fore_len] = ~np.isnan(fore_seg)

            if include_classification and clas_target_all is not None:
                target_col = meta.classification_target_names[0]
                clas_target_all[i] = int(df[target_col].iloc[start])
    else:
        for i, (sample_id, group) in enumerate(sample_groups):
            segment = group[numeric_cols].values.astype(np.float32)
            self._process_sample(
                i,
                segment,
                n_features,
                max_steps,
                config,
                rng,
                X_all,
                mask_all,
                pad_mask_all,
                sample_lengths,
                X_ori_all,
                ind_mask_all,
                training_mode,
            )
            if include_classification and clas_target_all is not None:
                target_col = meta.classification_target_names[0]
                clas_target_all[i] = int(group[target_col].iloc[0])

    # Build result
    result: dict[str, Any] = {
        "X": X_all,
        "missing_mask": mask_all,
        "padding_mask": pad_mask_all,
        "sample_actual_lengths": sample_lengths,
    }
    if training_mode:
        result["X_original"] = X_ori_all
        result["indicating_mask"] = ind_mask_all
    if include_forecasting:
        result["fore_target"] = fore_target_all
        result["fore_mask"] = fore_mask_all
    if include_classification and clas_target_all is not None:
        result["clas_target"] = clas_target_all

    result["tensor_descriptor"] = TensorDescriptor(
        shape=X_all.shape,
        dtype=config.cast_dtype,
        n_anchor_points=config.n_anchor_points,
        padding_lengths=[max_steps - length for length in sample_lengths],
        scaler_params=self.get_scaler_params(),
        masks=list(result.keys()),
        metadata=meta,
        config=config,
    )

    return result


def process_sample(
    idx: int,
    segment: np.ndarray,
    n_features: int,
    max_steps: int,
    config: ProcessingConfig,
    rng: np.random.Generator | None,
    X_all: np.ndarray,
    mask_all: np.ndarray,
    pad_mask_all: np.ndarray,
    sample_lengths: list,
    X_ori_all: np.ndarray | None,
    ind_mask_all: np.ndarray | None,
    training_mode: bool,
) -> None:
    X_ori = segment.copy()
    keep_nan = config.missing_value_strategy == MissingValueStrategy.NAN_KEEP

    if training_mode and config.artificial_missing_rate > 0:
        X_with_missing = inject_artificial_missing(X_ori, config.artificial_missing_rate, rng)
    else:
        X_with_missing = X_ori.copy()

    # Create masks before any filling
    missing_mask = create_missing_mask(X_with_missing)
    ori_mask = create_missing_mask(X_ori)

    if keep_nan:
        # Preserve NaN in data; only fill anchor/padding positions
        X_filled = X_with_missing.copy()
    else:
        X_filled = forward_fill(X_with_missing)

    # Indicating mask (train only): marks artificially injected missing values
    indicating_mask = None
    if training_mode:
        indicating_mask = ori_mask - missing_mask
        indicating_mask = np.clip(indicating_mask, 0, 1)

    # Insert anchor points
    X_anchored = insert_anchor_points(X_filled, config.n_anchor_points)
    mask_anchored = insert_anchor_points(missing_mask, config.n_anchor_points)
    # Anchors are observed (mask=1)
    mask_anchored[: config.n_anchor_points] = 1.0

    actual_len = X_anchored.shape[0]

    # Pad to fixed length
    X_padded, _valid = pad_sequence(X_anchored, max_steps)
    mask_padded, _ = pad_sequence(mask_anchored, max_steps, pad_value=0.0)

    # Padding mask (attention mask)
    pad_mask = create_padding_mask(min(actual_len, max_steps), max_steps)

    X_all[idx] = X_padded
    mask_all[idx] = mask_padded
    pad_mask_all[idx] = pad_mask
    sample_lengths.append(min(actual_len, max_steps))

    if training_mode and X_ori_all is not None and ind_mask_all is not None:
        if keep_nan:
            X_ori_processed = X_ori.copy()
        else:
            X_ori_processed = forward_fill(X_ori)
        X_ori_anchored = insert_anchor_points(X_ori_processed, config.n_anchor_points)
        X_ori_padded, _ = pad_sequence(X_ori_anchored, max_steps)
        X_ori_all[idx] = X_ori_padded

        ind_anchored = insert_anchor_points(
            indicating_mask if training_mode else np.zeros_like(missing_mask),
            config.n_anchor_points,
        )
        ind_anchored[: config.n_anchor_points] = 0.0
        ind_padded, _ = pad_sequence(ind_anchored, max_steps, pad_value=0.0)
        ind_mask_all[idx] = ind_padded
