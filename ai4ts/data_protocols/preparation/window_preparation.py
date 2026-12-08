"""Materialize data windows, align labels, and apply masking."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pandas as pd

from ...refusals import refusal
from .registry import WindowEntry, WindowRegistry

# Samples with uniform length at or below this threshold skip sliding windows
_DIRECT_THRESHOLD = 200


# ──────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────


def _extract_samples(
    df: pd.DataFrame,
    sample_id_col: str | None,
    feature_cols: list[str],
) -> tuple[list[np.ndarray], list]:
    """Group DataFrame rows by sample ID and extract feature arrays.

    Returns a list of 2D arrays (one per sample) and their sample IDs.
    """
    if sample_id_col and sample_id_col in df.columns:
        groups = df.groupby(sample_id_col, sort=True)
        sample_ids = sorted(df[sample_id_col].unique())
        samples = [groups.get_group(sid)[feature_cols].values.astype(np.float64) for sid in sample_ids]
    else:
        sample_ids = [0]
        samples = [df[feature_cols].values.astype(np.float64)]

    return samples, sample_ids


def _extract_sample_labels(
    df: pd.DataFrame,
    sample_id_col: str | None,
    label_col: str,
) -> dict:
    """Extract one label per sample ID.

    Returns dict mapping sample_id → label value.
    """
    from sklearn.preprocessing import LabelEncoder

    if sample_id_col and sample_id_col in df.columns:
        per_sample = df.groupby(sample_id_col, sort=True)[label_col].first()
        label_values = per_sample.values
        sample_ids = sorted(per_sample.index)
    else:
        label_values = np.array([df[label_col].iloc[0]])
        sample_ids = [0]

    # Encode string labels
    if label_values.dtype == object or label_values.dtype.kind in ("U", "S"):
        le = LabelEncoder()
        label_values = le.fit_transform(label_values)

    return dict(zip(sample_ids, label_values.astype(np.float64)))


def _determine_strategy(
    lengths: list[int],
    is_classification: bool,
    requested_window_size: int | None,
) -> tuple[str, int]:
    """Decide windowing strategy and effective window size.

    Returns
    -------
    tuple of (strategy_name, window_size)
    """
    min_len = min(lengths)
    max_len = max(lengths)
    has_variable = min_len != max_len

    if is_classification:
        # Classification: pad to max_len, never window
        if requested_window_size is not None and requested_window_size < max_len:
            raise refusal(
                ValueError("Classification window cannot truncate samples"),
                "CONTEXT_LENGTH_INVALID",
                variant="rerun",
                details={
                    "field": "window_size",
                    "minimum": max_len,
                    **({"actual": requested_window_size} if type(requested_window_size) is int else {}),
                },
                message="The context would truncate a complete sample.",
            )
        return "pad_only", requested_window_size or max_len

    if requested_window_size is not None:
        if not isinstance(requested_window_size, int) or requested_window_size < 1:
            raise refusal(
                ValueError("Window size must be a positive integer"),
                "CONTEXT_LENGTH_INVALID",
                variant="rerun",
                details={
                    "field": "window_size",
                    "minimum": 1,
                    **({"actual": requested_window_size} if type(requested_window_size) is int else {}),
                },
                message="The window declaration is not a positive integer.",
            )
        return ("direct" if max_len <= requested_window_size else "sliding_window"), requested_window_size

    # Auto-determine
    if not has_variable and max_len <= _DIRECT_THRESHOLD:
        return "direct", max_len

    # Need sliding window
    ws = min(max_len, _DIRECT_THRESHOLD) if max_len > _DIRECT_THRESHOLD else max_len
    return "sliding_window", ws


def _transform(
    samples: list[np.ndarray],
    sample_ids: list,
    window_size: int,
    strategy: str,
    is_classification: bool,
) -> tuple[np.ndarray, WindowRegistry]:
    """Apply the chosen windowing strategy to all samples.

    Returns the 3D output array and populated WindowRegistry.
    """
    registry = WindowRegistry(window_size=window_size, strategy=strategy)
    all_windows = []
    window_counter = 0

    for sample_idx, (sample, sid) in enumerate(zip(samples, sample_ids)):
        sample_len = sample.shape[0]
        n_features = sample.shape[1]

        if strategy == "pad_only" or strategy == "direct":
            # One window per sample, pad if needed
            if sample_len >= window_size:
                window = sample[:window_size]
                pad_len = 0
            else:
                window = np.full((window_size, n_features), np.nan, dtype=np.float64)
                window[:sample_len] = sample
                pad_len = window_size - sample_len

            entry = WindowEntry(
                window_id=window_counter,
                original_sample_id=sid,
                start_step=0,
                end_step=sample_len,
                is_padded=pad_len > 0,
                pad_length=pad_len,
            )
            registry.add(entry)
            all_windows.append(window)
            window_counter += 1

        elif strategy == "sliding_window":
            # Non-overlapping sliding window: stride = window_size
            n_full_windows = sample_len // window_size
            remainder = sample_len % window_size

            for w in range(n_full_windows):
                start = w * window_size
                end = start + window_size
                window = sample[start:end]
                entry = WindowEntry(
                    window_id=window_counter,
                    original_sample_id=sid,
                    start_step=start,
                    end_step=end,
                    is_padded=False,
                    pad_length=0,
                )
                registry.add(entry)
                all_windows.append(window)
                window_counter += 1

            # Handle tail: pad to window_size
            if remainder > 0:
                start = n_full_windows * window_size
                end = sample_len
                tail = sample[start:end]
                pad_len = window_size - remainder
                window = np.full((window_size, n_features), np.nan, dtype=np.float64)
                window[:remainder] = tail

                entry = WindowEntry(
                    window_id=window_counter,
                    original_sample_id=sid,
                    start_step=start,
                    end_step=end,
                    is_padded=True,
                    pad_length=pad_len,
                )
                registry.add(entry)
                all_windows.append(window)
                window_counter += 1

    X = np.stack(all_windows, axis=0)
    return X, registry


def _inject_artificial_missing(
    X_ori: np.ndarray,
    rate: float,
    seed: int,
) -> np.ndarray:
    """Inject MCAR artificial missing into observed positions only."""
    rng = np.random.RandomState(seed)
    X = X_ori.copy()
    if rate > 0:
        observed = ~np.isnan(X)
        random_mask = rng.rand(*X.shape) < rate
        artificial = observed & random_mask
        X[artificial] = np.nan
    return X


def _align_labels_to_windows(
    labels: dict,
    sample_ids: list,
    registry: WindowRegistry,
) -> np.ndarray:
    """Create a label array aligned to the registry windows.

    For classification (pad_only), each window maps 1:1 to its sample label.
    For sliding_window, each window inherits its source sample's label.
    """
    y = np.full(registry.n_windows, np.nan, dtype=np.float64)
    for entry in registry.entries:
        sid = entry.original_sample_id
        if sid in labels:
            y[entry.window_id] = labels[sid]
    return y
