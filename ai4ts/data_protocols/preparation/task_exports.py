"""Export task predictions in source coordinates."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ..temporal import formats
from .forecast_inputs import (
    categorical_columns,
)
from .task_state import _labels


def export_representations(vectors, registry, source_csv, binding, task_state, probabilities=None):
    """Export finite sample vectors and optional fixed-probe predictions with bound identities."""
    if registry.task_type != "representation":
        raise refusal(
            ValueError("Representation export requires representation registry"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "registry_task"},
        )
    registry.validate_task_binding(source_csv, binding, task_state)
    vectors = np.asarray(vectors)
    if (
        vectors.ndim != 2
        or vectors.shape[0] != registry.n_windows
        or not vectors.shape[1]
        or not np.isfinite(vectors).all()
    ):
        raise refusal(
            ValueError("Invalid bound sample representations"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "representation_shape"},
        )
    records = [
        {
            "sample_id": e.original_sample_id,
            "valid_length": e.actual_length,
            **{f"representation:{j}": float(vectors[i, j]) for j in range(vectors.shape[1])},
        }
        for i, e in enumerate(registry.entries)
    ]
    if probabilities is not None:
        probabilities = np.asarray(probabilities)
        classes = task_state.get("classes", [])
        if (
            probabilities.shape != (len(records), len(classes))
            or not classes
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(1), 1, rtol=0, atol=1e-6)
        ):
            raise refusal(
                ValueError("Invalid bound representation probe probabilities"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "prediction", "check": "probe_probabilities"},
            )
        for i, record in enumerate(records):
            record.update(
                predicted_class=classes[int(probabilities[i].argmax())],
                **{f"probability:{c}": float(probabilities[i, j]) for j, c in enumerate(classes)},
            )
    return pd.DataFrame(records)


def export_classifications(probabilities, registry, source_csv, binding, task_state):
    """Return decoded sample predictions after verifying their source binding."""
    if registry.task_type != "classification":
        raise refusal(
            ValueError("Classification export requires classification registry"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "registry_task"},
        )
    registry.validate_task_binding(source_csv, binding, task_state)
    probabilities = np.asarray(probabilities)
    classes = task_state["classes"]
    if (
        probabilities.shape != (registry.n_windows, len(classes))
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise refusal(
            ValueError("Invalid bound class probabilities"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "class_probabilities"},
        )
    return pd.DataFrame(
        [
            {
                "sample_id": e.original_sample_id,
                "predicted_class": classes[int(probabilities[i].argmax())],
                **{f"probability:{c}": float(probabilities[i, j]) for j, c in enumerate(classes)},
            }
            for i, e in enumerate(registry.entries)
        ]
    )


def export_forecasts(predictions, registry, source_csv, binding, task_state):
    """Return raw-scale long forecasts, preserving origins and unknown futures."""
    from .scaling import transform_targets
    from .source_data import read_source

    if registry.task_type != "forecasting":
        raise refusal(
            ValueError("Forecast export requires forecasting registry"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "registry_task"},
        )
    registry.validate_task_binding(source_csv, binding, task_state)
    values = np.asarray(predictions)
    if (
        values.shape != (registry.n_windows, registry.n_pred_steps, len(registry.target_features))
        or not np.isfinite(values).all()
    ):
        raise refusal(
            ValueError("Invalid bound future predictions"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "forecast_shape"},
        )
    if task_state["preprocessing"]:
        values = transform_targets(values, task_state["scaler_state"], registry.target_features, inverse=True)
    categorical = categorical_columns(task_state.get("covariates")) if "input_features" in task_state else []
    source, _ = read_source(source_csv, "forecasting", task_state["roles"], True, categorical)
    ts_col, id_col = registry.column_roles["timestamp_col"], registry.column_roles["sample_id_col"]
    live_times = registry.split_info.get("future_covariates", {}).get("timestamps", {})
    records = []
    for i, e in enumerate(registry.entries):
        frequency = None
        origin_time = source.at[e.row_indices[-1], ts_col] if ts_col else None
        if ts_col and registry.split_info.get("time_basis") == "regular_timestamp":
            group = source[source[id_col] == e.original_sample_id] if id_col else source
            times = formats.strict(group[ts_col], ts_col)
            differences = times.diff().dropna()
            if len(differences) and differences.nunique() == 1:
                frequency = differences.iloc[0]
        for h in range(registry.n_pred_steps):
            row = e.target_row_indices[h] if h < len(e.target_row_indices) else None
            future_time = source.at[row, ts_col] if row is not None and ts_col else None
            supplied_time = row is None and str(e.original_sample_id) in live_times
            if supplied_time:
                future_time = live_times[str(e.original_sample_id)][h]
            elif row is None and frequency is not None:
                future_time = (formats.instant(origin_time) + (h + 1) * frequency).isoformat()
            for j, target in enumerate(registry.target_features):
                truth = source.at[row, target] if row is not None else np.nan
                records.append(
                    {
                        "sample_id": e.original_sample_id,
                        "origin_step": e.forecast_origin,
                        "origin_source_row": e.row_indices[-1],
                        "horizon": h + 1,
                        "target_step": e.forecast_origin + h + 1,
                        "target_source_row": row,
                        "origin_time": origin_time,
                        "target_time": future_time,
                        "time_basis": (
                            "regular_timestamp" if live_times or frequency is not None else "observation_index"
                        ),
                        "target": target,
                        "prediction": float(values[i, h, j]),
                        "truth": float(truth) if np.isfinite(truth) else None,
                        "evaluated": bool(np.isfinite(truth)),
                    }
                )
    return pd.DataFrame(records)


def export_clusters(clusters, registry, source_csv, binding, task_state):
    """Export sample IDs and cluster numbers; reference labels never name clusters."""
    if registry.task_type != "clustering":
        raise refusal(
            ValueError("Cluster export requires clustering state"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "registry_task"},
        )
    registry.validate_task_binding(source_csv, binding, task_state)
    clusters = np.asarray(clusters)
    if (
        clusters.shape != (registry.n_windows,)
        or not np.isfinite(clusters).all()
        or (clusters < 0).any()
        or not np.equal(clusters, np.floor(clusters)).all()
    ):
        raise refusal(
            ValueError("Invalid sample cluster assignments"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "cluster_assignments"},
        )
    from .source_data import read_source

    source, _ = read_source(source_csv, "clustering", task_state["roles"], True)
    roles = task_state["roles"]
    labels = _labels(source, roles["sample_id_col"], roles["label_col"]) if roles["label_col"] else {}
    return pd.DataFrame(
        [
            {
                "sample_id": e.original_sample_id,
                "cluster": int(clusters[e.window_id]),
                "reference_label": labels.get(e.original_sample_id),
            }
            for e in registry.entries
        ]
    )


def export_anomalies(predictions, registry, source_csv, binding, task_state):
    """Export each real source point, including explicit unscorable positions."""
    if registry.task_type != "anomaly_detection":
        raise refusal(
            ValueError("Anomaly export requires anomaly state"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "registry_task"},
        )
    registry.validate_task_binding(source_csv, binding, task_state)
    from .source_data import read_source

    source, _ = read_source(source_csv, "anomaly_detection", task_state["roles"], True)
    shape = (registry.n_windows, registry.window_size)
    scores, valid, decisions = [
        np.asarray(predictions[k]) for k in ("anomaly_score", "anomaly_valid_mask", "anomaly_detection")
    ]
    threshold = float(predictions["threshold"])
    if (
        any(v.shape != shape for v in (scores, valid, decisions))
        or not np.isfinite(threshold)
        or threshold < 0
        or not np.isfinite(scores[valid.astype(bool)]).all()
    ):
        raise refusal(
            ValueError("Invalid anomaly score/decision/threshold geometry"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "anomaly_geometry"},
        )
    if not np.array_equal(decisions[valid.astype(bool)], scores[valid.astype(bool)] > threshold):
        raise refusal(
            ValueError("Anomaly decisions differ from saved threshold"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "prediction", "check": "anomaly_threshold"},
        )
    rows = []
    roles = task_state["roles"]
    groups = source.groupby(roles["sample_id_col"], sort=True) if roles["sample_id_col"] else [(0, source)]
    positions = {row: step for _, group in groups for step, row in enumerate(group.index)}
    for e in registry.entries:
        if valid[e.window_id, e.actual_length :].any():
            raise refusal(
                ValueError("Anomaly padding cannot be scored"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "prediction", "check": "anomaly_padding"},
            )
        for t, row in enumerate(e.row_indices):
            available = bool(valid[e.window_id, t])
            label = (
                pd.to_numeric(source.loc[row, roles["label_col"]], errors="coerce") if roles["label_col"] else np.nan
            )
            rows.append(
                {
                    "sample_id": e.original_sample_id,
                    "source_row": row,
                    "sample_step": positions[row],
                    "time": source.loc[row, roles["timestamp_col"]] if roles["timestamp_col"] else None,
                    "score": float(scores[e.window_id, t]) if available else np.nan,
                    "threshold": threshold,
                    "anomaly": int(decisions[e.window_id, t]) if available else -1,
                    "status": "scorable" if available else "unscorable",
                    "truth": label,
                    "evaluated": available and bool(np.isfinite(label)),
                }
            )
    return pd.DataFrame(rows)
