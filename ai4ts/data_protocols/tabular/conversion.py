"""
Format conversion utilities for time series data.

Implements the full pipeline:
  Raw Input (CSV/numpy/DataFrame)
    → Validated DataFrame
    → Scaled numeric features
    → Windowed samples
    → Filled & masked
    → Anchor points inserted
    → Padded to fixed length
    → Output as numpy arrays (ready for tensor conversion)

And the reverse:
  Model output arrays → inverse-scaled → reconstructed DataFrame/numpy/CSV
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from ...refusals import refusal
from ..contracts.constants import COL_NAME_SAMPLE_ID, COL_NAME_TIMESTAMP
from ..contracts.enums import ScalerType
from ..contracts.schemas import ProcessingConfig, ScalerParams, TimeSeriesMetadata
from ..contracts.validation import validate_dataframe, validate_numpy_array
from ..temporal import formats
from .array_operations import (
    ensure_sample_id,
    ensure_timestamp,
    separate_features,
)
from .tensor_samples import build_tensor_samples, process_sample


class FeatureSeparator:
    """
    Identifies and categorizes columns in a time series DataFrame.

    This is a class-based wrapper around the separate_features utility
    that caches results and provides convenient accessors.
    """

    def __init__(self, df: pd.DataFrame):
        self.numeric, self.string, self.integer, self.classification_targets = separate_features(df)

    @property
    def all_features(self) -> list[str]:
        """All feature column names (numeric + string)."""
        return self.numeric + self.string

    @property
    def n_numeric_features(self) -> int:
        return len(self.numeric)


class TimeSeriesConverter:
    """
    Converts time series data between user-friendly formats and model-ready arrays.

    Handles the full lifecycle:
    1. Input: numpy array or pandas DataFrame (a CSV is planned with data plan instead)
    2. Validation and metadata extraction
    3. Transformation to model-ready format (windowed, scaled, masked, padded)
    4. Reconstruction from model output back to user-friendly format

    Attributes
    ----------
    metadata : TimeSeriesMetadata
        Metadata from the validated input.
    config : ProcessingConfig
        Processing configuration.
    scaler : StandardScaler | MinMaxScaler | None
        Fitted scaler for numeric features.
    label_encoder : LabelEncoder | None
        Fitted encoder for classification targets.
    """

    def __init__(self, config: ProcessingConfig | None = None):
        self.config = config or ProcessingConfig()
        self.metadata: TimeSeriesMetadata | None = None
        self.scaler: StandardScaler | MinMaxScaler | None = None
        self.label_encoder: LabelEncoder | None = None
        self._df: pd.DataFrame | None = None

    def from_numpy(
        self,
        arr: np.ndarray,
        feature_names: list[str] | None = None,
        sample_ids: list | None = None,
    ) -> tuple[pd.DataFrame, TimeSeriesMetadata]:
        """Convert, validate, and prepare a numpy array.

        Accepts 2D (timesteps, features) or 3D (samples, timesteps, features).
        NaN values in the input are preserved throughout the pipeline when
        missing_value_strategy is NAN_KEEP.
        """
        df, _ = validate_numpy_array(arr, feature_names, sample_ids)
        return self._prepare(df)

    def from_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, TimeSeriesMetadata]:
        """Validate and prepare an existing DataFrame."""
        return self._prepare(df.copy())

    def _prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, TimeSeriesMetadata]:
        """Common preparation: ensure columns, sort, validate, scale."""
        df = ensure_sample_id(df)
        df = ensure_timestamp(df)

        # Sort by SAMPLE_ID then TIMESTAMP, as instants: a clock that is not ISO 8601 is refused, never sorted as text.
        clock = df.get(COL_NAME_TIMESTAMP)
        if clock is not None and not pd.api.types.is_datetime64_any_dtype(clock):
            utc = formats.strict(clock, COL_NAME_TIMESTAMP)
            offsets = formats.aware(clock)
            if offsets.any() and not offsets.all():
                raise refusal(
                    ValueError("Mixed timezone-aware and naive timestamps are unsupported"),
                    "LOCAL_TIME_INVALID",
                    variant="resolve_local_time",
                    details={"check": "mixed_awareness", "column": COL_NAME_TIMESTAMP},
                    message="The source mixes offset-aware and naive timestamps.",
                )
            try:
                df[COL_NAME_TIMESTAMP] = formats.instants(clock, utc=False)
            except ValueError:  # an aware clock written with several offsets has one representation only in UTC
                df[COL_NAME_TIMESTAMP] = utc
        df = df.sort_values([COL_NAME_SAMPLE_ID, COL_NAME_TIMESTAMP]).reset_index(drop=True)

        # Validate
        self.metadata = validate_dataframe(df, self.config)
        self._df = df

        # Scale numeric features
        self._fit_scaler(df)

        # Encode classification targets
        if self.metadata.classification_target_names:
            self._fit_label_encoder(df)

        return df, self.metadata

    def _fit_scaler(self, df: pd.DataFrame) -> None:
        """Fit and apply scaler to numeric features.

        NaN values are excluded during fitting and preserved during transformation.
        The scaler is fitted only on observed (non-NaN) values, so missing data
        does not corrupt the learned statistics (mean, std, min, max).
        After transformation, positions that were NaN remain NaN.
        """
        if self.config.scaler_type == ScalerType.NONE:
            self.scaler = None
            return

        numeric_cols = self.metadata.numeric_feature_names
        if self.config.scaler_type == ScalerType.STANDARD:
            self.scaler = StandardScaler()
        elif self.config.scaler_type == ScalerType.MINMAX:
            self.scaler = MinMaxScaler()

        raw = df[numeric_cols].values.astype(np.float64)
        nan_mask = np.isnan(raw)
        has_nan = nan_mask.any()

        if has_nan:
            # Fit on non-NaN values only: fill NaN temporarily for fitting,
            # then restore NaN positions after transform
            col_means = np.nanmean(raw, axis=0)
            # Replace NaN with column means for fitting
            filled = raw.copy()
            for j in range(raw.shape[1]):
                col_nans = nan_mask[:, j]
                filled[col_nans, j] = col_means[j]
            self.scaler.fit(filled)
            transformed = self.scaler.transform(filled)
            # Restore NaN positions
            transformed[nan_mask] = np.nan
            df[numeric_cols] = transformed
        else:
            self.scaler.fit(raw)
            df[numeric_cols] = self.scaler.transform(raw)

    def _fit_label_encoder(self, df: pd.DataFrame) -> None:
        """Fit label encoder for classification targets."""
        target_col = self.metadata.classification_target_names[0]
        self.label_encoder = LabelEncoder()
        df[target_col] = self.label_encoder.fit_transform(df[target_col])

    def get_scaler_params(self) -> ScalerParams | None:
        """Extract serializable scaler parameters."""
        if self.scaler is None:
            return None

        params = ScalerParams(
            scaler_type=self.config.scaler_type,
            feature_names=self.metadata.numeric_feature_names,
        )
        if isinstance(self.scaler, StandardScaler):
            params.mean = self.scaler.mean_.tolist()
            params.std = self.scaler.scale_.tolist()
        elif isinstance(self.scaler, MinMaxScaler):
            params.data_min = self.scaler.data_min_.tolist()
            params.data_max = self.scaler.data_max_.tolist()
            params.scale = self.scaler.scale_.tolist()
        return params

    def to_tensor_samples(
        self,
        include_forecasting: bool = False,
        include_classification: bool = False,
        training_mode: bool = True,
    ) -> dict[str, Any]:
        """
        Convert the prepared DataFrame into model-ready numpy arrays.

        Applies windowing, missing value handling, anchor insertion, and padding.

        Parameters
        ----------
        include_forecasting : bool
            Whether to extract forecasting targets.
        include_classification : bool
            Whether to extract classification targets.
        training_mode : bool
            If True, inject artificial missing values and create indicating masks.

        Returns
        -------
        dict with keys:
            - "X": np.ndarray, shape (n_samples, max_input_steps, n_features)
            - "missing_mask": np.ndarray, same shape as X
            - "padding_mask": np.ndarray, shape (n_samples, max_input_steps, max_input_steps)
            - "indicating_mask": np.ndarray (only if training_mode=True)
            - "X_original": np.ndarray (only if training_mode=True)
            - "fore_target": np.ndarray (only if include_forecasting=True)
            - "fore_mask": np.ndarray (only if include_forecasting=True)
            - "clas_target": np.ndarray (only if include_classification=True)
            - "sample_actual_lengths": list[int]
            - "tensor_descriptor": TensorDescriptor
        """
        return build_tensor_samples(
            self,
            include_forecasting,
            include_classification,
            training_mode,
        )

    def _process_sample(
        self,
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
        """Process a single sample: fill/keep NaN, mask, anchor, pad.

        By default, NAN_KEEP preserves NaN values in
        the output arrays so downstream models (e.g. PyPOTS) can handle them
        natively. The missing_mask still records which positions are NaN.
        """
        process_sample(
            idx,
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

    # ──────────────────────────────────────────────
    # Reconstruction: model output → user format
    # ──────────────────────────────────────────────

    def tensor_to_dataframe(
        self,
        tensor: np.ndarray,
        strip_anchors: bool = True,
        strip_padding: bool = True,
        sample_lengths: list[int] | None = None,
        inverse_scale: bool = True,
        column_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Reconstruct a DataFrame from model output tensor.

        Parameters
        ----------
        tensor : np.ndarray
            3D array of shape (n_samples, max_steps, n_features) or
            2D array of shape (max_steps, n_features) for single sample.
        strip_anchors : bool
            Whether to remove anchor points from the beginning.
        strip_padding : bool
            Whether to remove padding from the end.
        sample_lengths : list[int] or None
            Actual length per sample (including anchors). Required if strip_padding=True.
        inverse_scale : bool
            Whether to apply inverse scaling.
        column_names : list[str] or None
            Column names for the output. Defaults to numeric feature names from metadata.

        Returns
        -------
        pd.DataFrame
            Reconstructed DataFrame.
        """
        if tensor.ndim == 2:
            tensor = tensor[np.newaxis, :]  # (1, steps, features)

        n_samples = tensor.shape[0]
        n_anchors = self.config.n_anchor_points if strip_anchors else 0
        names = column_names or (self.metadata.numeric_feature_names if self.metadata else None)
        if names is None:
            names = [f"feat_{i}" for i in range(tensor.shape[2])]

        frames = []
        for i in range(n_samples):
            sample = tensor[i]
            start = n_anchors
            end = sample_lengths[i] if (strip_padding and sample_lengths) else sample.shape[0]
            segment = sample[start:end]

            if inverse_scale and self.scaler is not None:
                # Preserve NaN positions through inverse transform
                seg_float = segment.astype(np.float64)
                nan_mask = np.isnan(seg_float)
                if nan_mask.any():
                    # Fill NaN temporarily for inverse_transform, then restore
                    seg_filled = seg_float.copy()
                    seg_filled[nan_mask] = 0.0
                    seg_inv = self.scaler.inverse_transform(seg_filled)
                    seg_inv[nan_mask] = np.nan
                    segment = seg_inv
                else:
                    segment = self.scaler.inverse_transform(seg_float)

            sample_df = pd.DataFrame(segment, columns=names)
            if n_samples > 1:
                sample_df[COL_NAME_SAMPLE_ID] = i
            frames.append(sample_df)

        return pd.concat(frames, ignore_index=True)

    def tensor_to_numpy(
        self,
        tensor: np.ndarray,
        strip_anchors: bool = True,
        strip_padding: bool = True,
        sample_lengths: list[int] | None = None,
        inverse_scale: bool = True,
    ) -> np.ndarray:
        """Reconstruct a numpy array from model output tensor."""
        df = self.tensor_to_dataframe(tensor, strip_anchors, strip_padding, sample_lengths, inverse_scale)
        numeric_cols = [c for c in df.columns if c != COL_NAME_SAMPLE_ID]
        return df[numeric_cols].values

    def tensor_to_csv(
        self,
        tensor: np.ndarray,
        path: str | Path,
        strip_anchors: bool = True,
        strip_padding: bool = True,
        sample_lengths: list[int] | None = None,
        inverse_scale: bool = True,
    ) -> str:
        """Reconstruct and save as CSV."""
        df = self.tensor_to_dataframe(tensor, strip_anchors, strip_padding, sample_lengths, inverse_scale)
        path = Path(path)
        df.to_csv(path, index=False)
        return str(path)
