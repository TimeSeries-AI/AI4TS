"""Reconstruct predictions and semantic CSVs from prepared windows."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from .registry import WindowRegistry


def _coverage(registry):
    """Row lists match their spans; outside forecasting, each sample's windows tile it from step 0 exactly once."""
    if any(entry.row_indices and len(entry.row_indices) != entry.actual_length for entry in registry.entries):
        return False
    if registry.task_type == "forecasting" or registry.strategy == "forecast_sliding":
        return True  # forecast windows overlap by design
    for sample_id in registry.original_sample_ids:
        end = 0
        for entry in registry.get_entries_for_sample(sample_id):
            if entry.start_step != end:
                return False
            end = entry.end_step
    return True


def reconstruct_from_predictions(
    predictions: np.ndarray,
    registry: WindowRegistry,
) -> dict[Any, np.ndarray]:
    """Reconstruct original-shape arrays from model predictions using the registry.

    Strips padding from each window and reassembles windows belonging to the
    same original sample in start_step order.

    Parameters
    ----------
    predictions : np.ndarray
        Model output, shape [n_windows, window_size, n_features].
    registry : WindowRegistry
        The registry generated during data preparation.

    Returns
    -------
    dict mapping original_sample_id → np.ndarray of shape [original_length, n_features]
    """
    if predictions.shape != (registry.n_windows, registry.window_size, registry.n_features):
        raise refusal(
            ValueError("Prediction shape does not match registry windows, steps and features"),
            "DECLARATION_INVALID",
            variant="recover",
            message="The reconstruction evidence differs from its bound prediction shape.",
            details={"field": "reconstruction", "check": "prediction_shape"},
        )
    if (
        not registry.entries
        or any(not 0 < entry.actual_length <= registry.window_size for entry in registry.entries)
        or not _coverage(registry)
    ):
        raise refusal(
            ValueError("The registry has no window, or a window does not fit its prediction or cover its sample once"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "registry", "check": "window_coverage"},
        )

    result = {}
    for sample_id in registry.original_sample_ids:
        entries = registry.get_entries_for_sample(sample_id)
        segments = []
        for entry in entries:
            window = predictions[entry.window_id]
            # Strip padding: keep only actual_length timesteps
            actual = window[: entry.actual_length]
            segments.append(actual)

        if segments:
            result[sample_id] = np.concatenate(segments, axis=0)

    return result


def reconstruct_semantic_csv(
    predictions: np.ndarray,
    registry: WindowRegistry,
    source_csv: str | Path,
    binding: dict,
    scaler_state: dict | None = None,
) -> pd.DataFrame:
    """Fill only natural feature gaps in the original CSV layout.

    Parameters
    ----------
    predictions : np.ndarray
        Imputation tensor in recorded window/feature order.
    registry : WindowRegistry
        Version 2 registry covering the complete source.
    source_csv : str or Path
        Unmodified source snapshot, including passthrough columns.
    binding : dict
        Source/registry metadata saved with the predictions.
    scaler_state : dict or None
        Required saved state for a standard-v1 registry.

    Returns
    -------
    pd.DataFrame
        Original string contents, with finite estimates inserted in natural gaps.
    """
    registry.validate_binding(predictions, source_csv, binding)
    if registry.preprocessing:
        from .scaling import state_sha256, transform_values, validate_scaler

        validate_scaler(scaler_state, registry.feature_columns)
        if state_sha256(scaler_state) != registry.scaler_sha256:
            raise refusal(
                ValueError("Scaler/registry binding mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "scaler_binding"},
            )
        predictions = transform_values(predictions, scaler_state, inverse=True)
    elif scaler_state is not None:
        raise refusal(
            ValueError("Raw-scale registry cannot use a standardized scaler"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "registry", "check": "scaler_kind"},
        )
    if registry.task_type != "imputation":
        raise refusal(
            ValueError("Semantic CSV export currently supports imputation only"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "registry", "check": "registry_task"},
        )
    original = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    numeric = pd.read_csv(source_csv)[registry.feature_columns].apply(pd.to_numeric, errors="raise")
    if list(original.columns) != registry.columns or len(original) != registry.source_row_count:
        raise refusal(
            ValueError("Source layout differs from registry"),
            "DECLARATION_INVALID",
            variant="recover",
            message="The reconstruction evidence differs from its bound layout.",
            details={"field": "reconstruction", "check": "layout"},
        )
    for entry in registry.entries:
        for step, row in enumerate(entry.row_indices):
            for feature, column in enumerate(registry.feature_columns):
                if pd.isna(numeric.at[row, column]):
                    value = predictions[entry.window_id, step, feature]
                    if not np.isfinite(value):
                        raise refusal(
                            ValueError("Non-finite estimate at a natural missing position"),
                            "DECLARATION_INVALID",
                            variant="recover",
                            details={"field": "registry", "check": "prediction_finiteness"},
                        )
                    original.at[row, column] = str(float(value))
    return original
