"""Validate and bind fitted task data state."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib

from ai4ts.refusals import refusal

from ..metadata.feature_semantics import (
    validate_covariate_binding,
    validate_semantic_binding,
)
from .forecast_inputs import (
    categorical_columns,
    input_layout,
    validate_categorical_encoding,
)
from .scaling import state_sha256, validate_scaler


def validate_task_state(state, task=None):
    """Validate portable training state before using its roles or parameters."""
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or state.get("task")
        not in ("classification", "forecasting", "clustering", "anomaly_detection", "representation")
    ):
        raise ValueError("Unsupported task state")
    if task is not None and state["task"] != task:
        raise refusal(
            ValueError("Task state/task mismatch"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded task state semantics are invalid or inconsistent.",
            details={"check": "task_state"},
        )
    features = state.get("roles", {}).get("feature_cols", [])
    if not features or len(set(features)) != len(features):
        raise ValueError("Invalid task state feature order")
    routed = "input_features" in state or "categorical_encoding" in state
    categorical = categorical_columns(state.get("covariates")) if routed else []
    if type(state.get("window_size")) is not int or state["window_size"] < 1:
        raise ValueError("Invalid task state window")
    if state.get("preprocessing") not in (None, "standard-v1"):
        raise ValueError("Invalid task preprocessing")
    if state["preprocessing"]:
        validate_scaler(state.get("scaler_state"), [feature for feature in features if feature not in categorical])
    elif state.get("scaler_state") is not None:
        raise ValueError("Raw task state cannot contain scaler")
    if state["task"] == "classification" or (state["task"] == "representation" and state["roles"].get("label_col")):
        classes = state.get("classes", [])
        if (
            not classes
            or any(not isinstance(c, str) or not c.strip() for c in classes)
            or len(set(classes)) != len(classes)
        ):
            raise ValueError("Invalid training classes")
        if not state["roles"].get("sample_id_col") or not state["roles"].get("label_col"):
            raise refusal(
                ValueError("Classification requires confirmed sample and label roles"),
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                message="The recorded task state semantics are invalid or inconsistent.",
                details={"check": "task_state"},
            )
    elif state["task"] == "forecasting":
        targets = state.get("target_features", [])
        if not targets or len(set(targets)) != len(targets) or not set(targets).issubset(features):
            raise ValueError("Invalid ordered forecast targets")
        if type(state.get("n_pred_steps")) is not int or state["n_pred_steps"] < 1:
            raise ValueError("Invalid forecast horizon")
    elif state["task"] in ("clustering", "representation") and not state["roles"].get("sample_id_col"):
        raise refusal(
            ValueError("Clustering/representation requires confirmed independent sample roles"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded task state semantics are invalid or inconsistent.",
            details={"check": "task_state"},
        )
    if state["task"] == "representation" and not state["roles"].get("label_col") and "classes" in state:
        raise ValueError("Unlabelled representation cannot contain training classes")
    if "covariates" in state or "covariates_sha256" in state:
        if state["task"] != "forecasting":
            raise ValueError("Covariate declarations require forecasting")
        validate_covariate_binding(
            state.get("covariates"), state.get("covariates_sha256"), features, state["target_features"]
        )
    if routed:
        if state["task"] != "forecasting" or "covariates" not in state:
            raise refusal(
                ValueError("Forecast routing state requires a bound covariate declaration"),
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                message="The recorded covariates semantics are invalid or inconsistent.",
                details={"check": "covariates"},
            )
        order = [name for name, _, _ in input_layout(features, targets, state["covariates"])]
        if state.get("input_features") != order:
            raise ValueError("Invalid forecast input feature order")
        validate_categorical_encoding(state.get("categorical_encoding"), categorical, targets)
    for key in ("training_sha256", "training_source_sha256"):
        value = state.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise refusal(
                ValueError("Invalid training source fingerprint"),
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                message="The recorded source semantics are invalid or inconsistent.",
                details={"check": "source"},
            )
    if ("feature_semantics" in state or "feature_semantics_sha256" in state) and (
        state.get("feature_semantics") is None or not state.get("feature_semantics_sha256")
    ):
        raise refusal(
            ValueError("Incomplete task state feature semantics"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded units semantics are invalid or inconsistent.",
            details={"check": "units"},
        )
    validate_semantic_binding(
        state.get("feature_semantics"),
        state.get("feature_semantics_sha256"),
        features,
        state["training_source_sha256"],
    )
    state_sha256(state)
    return state


def _training_hash(df, roles):
    columns = [c for c in (roles["sample_id_col"], roles["timestamp_col"], roles["label_col"]) if c]
    columns += roles["feature_cols"]
    return hashlib.sha256(df[columns].to_csv(index=False).encode()).hexdigest()


def _labels(df, id_col, label_col):
    groups = df.groupby(id_col, sort=True)[label_col]
    if df[label_col].isna().any() or df[label_col].str.strip().eq("").any():
        raise ValueError("Sample labels cannot be missing")
    if groups.nunique().ne(1).any():
        raise ValueError("Conflicting labels within a sample")
    return groups.first().to_dict()
