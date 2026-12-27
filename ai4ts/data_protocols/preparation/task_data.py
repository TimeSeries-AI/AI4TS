"""Training-bound classification and future-target data for the CSV bridge."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ..contracts.limits import MAX_WINDOW_CELLS, MAX_WINDOW_PADDING_FACTOR, MAX_WINDOW_STEPS, enforce_limit
from ..metadata.feature_semantics import (
    prepare_feature_semantics,
    resolve_covariates,
)
from .covariates import _validate_static
from .forecast_inputs import (
    categorical_columns,
    entity_groups,
    fit_categorical_encoding,
    forecast_sample,
    input_layout,
    prepare_live_future,
)
from .forecast_windows import (
    check_forecast_budget,
    clock_offsets,
    forecast_starts,
    phase_position,
    validate_window_phase,
    validate_window_stride,
)
from .registry import WindowEntry, WindowRegistry, file_sha256
from .scaling import fit_scaler, state_sha256, transform_values
from .source_splits import is_shared_split, kept_rows, validate_source_split
from .task_exports import (
    export_anomalies as export_anomalies,
)
from .task_exports import (
    export_classifications as export_classifications,
)
from .task_exports import (
    export_clusters as export_clusters,
)
from .task_exports import (
    export_forecasts as export_forecasts,
)
from .task_exports import (
    export_representations as export_representations,
)
from .task_state import _labels as _labels
from .task_state import _training_hash as _training_hash
from .task_state import validate_task_state as validate_task_state

# Where a unit description was last bound, not what it describes.
UNIT_PROVENANCE = ("source_sha256", "inherited_from_sha256")


def same_units(supplied, saved):
    """Whether two unit descriptions agree in units, features and evidence, wherever each was last bound.

    Training binds the plan's description to its own input and records what it inherited from, so the plan's copy and
    the training copy of the same units differ only in these provenance fields.
    """
    if supplied is None or saved is None:
        return supplied is saved
    return {k: v for k, v in supplied.items() if k not in UNIT_PROVENANCE} == {
        k: v for k, v in saved.items() if k not in UNIT_PROVENANCE
    }


def prepare_task(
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
    feature_units=None,
    unit_state=None,
    covariates=None,
    future_csv=None,
    frequency=None,
    planned_input_width=None,
    window_stride=1,
    window_phase="split",
    ingestion_plan=None,
):
    """Prepare a confirmed task, fitting state exclusively for training; INGESTION_PLAN is the verified plan, if any."""
    from .source_data import read_source
    from .window_preparation import _extract_samples, _inject_artificial_missing, _transform

    validate_window_stride(task, window_stride)
    validate_window_phase(task, window_phase)
    if preprocessing not in (None, "standard-v1") or not 0 <= missing_rate < 1:
        raise ValueError("Invalid task preprocessing or missing rate")
    if covariates is not None and task != "forecasting":
        raise ValueError("Covariate declarations require forecasting")
    if (future_csv is not None or frequency is not None) and (task != "forecasting" or set_type != "full"):
        raise ValueError("A future covariate CSV is only supported for full forecasting")
    if frequency is not None and future_csv is None:
        raise ValueError("A forecast frequency override requires a future covariate CSV")
    if task_state is not None:
        validate_task_state(task_state, task)
    routed = task == "forecasting" and (task_state is None or "input_features" in task_state)
    if task_state is not None:
        if schema_mapping is None:
            schema_mapping = task_state["roles"]
        if window_size is None:
            window_size = task_state["window_size"]
        if task == "forecasting":
            n_pred_steps = task_state["n_pred_steps"] if n_pred_steps is None else n_pred_steps
            target_features = task_state["target_features"] if target_features is None else target_features
        if preprocessing != task_state["preprocessing"]:
            raise refusal(
                ValueError("Task state preprocessing mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "task_state", "check": "preprocessing"},
            )
        if scaler_state is not None and scaler_state != task_state["scaler_state"]:
            raise refusal(
                ValueError("Task state/scaler mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "task_state", "check": "scaler"},
            )
        scaler_state = task_state["scaler_state"]
        saved_units = task_state.get("feature_semantics")
        if unit_state is not None and not same_units(unit_state, saved_units):
            raise refusal(
                ValueError("Task state/units mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "task_state", "check": "units"},
            )
        unit_state = saved_units
    elif set_type != "train":
        raise ValueError("Classification/forecasting requires saved training task state for val/test/full")
    declaration = task_state.get("covariates") if task_state is not None else covariates
    categorical = categorical_columns(declaration) if routed else []
    source, profile = read_source(
        csv_path, task, schema_mapping, allow_irregular or future_csv is not None, categorical
    )
    source_row_count = len(source)
    source = df = kept_rows(source, split_info)
    if row_indices is not None:
        if not row_indices or len(set(row_indices)) != len(row_indices) or not set(row_indices).issubset(source.index):
            raise ValueError("Split rows must be nonempty, unique and in source")
        df = source.loc[source.index.isin(row_indices)]
    schema = profile.schema_mapping
    roles = {k: getattr(schema, k) for k in ("sample_id_col", "timestamp_col", "label_col", "feature_cols")}
    features = roles["feature_cols"]
    numeric = [feature for feature in features if feature not in categorical]
    input_features = list(features)
    future_groups, future_binding = {}, None
    semantics = prepare_feature_semantics(feature_units, features, file_sha256(csv_path), unit_state)
    id_col, label_col = roles["sample_id_col"], roles["label_col"]
    if set_type == "train" and df[numeric].isna().all().any():
        raise ValueError("Training features must contain observed values")
    if split_info:
        validate_source_split(source, roles, split_info, task, row_indices, set_type)
    labels = None
    if task in ("classification", "clustering", "representation"):
        if not id_col or (task == "classification" and not label_col):
            raise refusal(
                ValueError("Classification requires confirmed sample and label roles"),
                "SAMPLE_DEPENDENCE_MISSING",
                variant="choice",
                details={"field": "sample_id" if not id_col else "label"},
            )
        if label_col:
            labels = _labels(df, id_col, label_col)
    if not routed:
        samples, ids = _extract_samples(df, id_col, features)
    if task in ("classification", "clustering", "representation"):
        window_size = max(map(len, samples)) if window_size is None else window_size
        if any(len(s) > window_size for s in samples):
            raise refusal(
                ValueError("Sample exceeds training window; truncation is forbidden"),
                "CONTEXT_LENGTH_INVALID",
                variant="rerun",
                details={"field": "window_size", "actual": window_size, "minimum": max(map(len, samples))},
                message="The context would truncate a complete sample.",
            )
    if type(window_size) is not int or not 1 <= window_size <= MAX_WINDOW_STEPS:
        raise refusal(
            ValueError("Task requires a positive history/window size within the supported range"),
            "CONTEXT_LENGTH_INVALID",
            variant="rerun",
            details={"field": "window_size"},
        )
    if task == "forecasting":
        if label_col:
            raise ValueError("Forecast targets are numeric feature columns, not a label role")
        if type(n_pred_steps) is not int or not 1 <= n_pred_steps <= MAX_WINDOW_STEPS:
            raise refusal(
                ValueError("Forecasting requires a positive horizon within the supported range"),
                "CONTEXT_LENGTH_INVALID",
                variant="rerun",
                details={"field": "n_pred_steps"},
            )
        if (
            not target_features
            or len(set(target_features)) != len(target_features)
            or not set(target_features).issubset(features)
        ):
            raise ValueError("Forecasting requires a nonempty ordered feature subset")
        resolved_covariates = resolve_covariates(covariates, features, target_features)
        if task_state is not None:
            saved_covariates = task_state.get("covariates")
            if saved_covariates is None:
                saved_covariates = resolve_covariates(None, features, target_features)
            if covariates is not None and resolved_covariates != saved_covariates:
                raise refusal(
                    ValueError("Covariates differ from the saved training declaration"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "task_state", "check": "covariates"},
                )
            resolved_covariates = saved_covariates
        if routed:
            layout = input_layout(features, target_features, resolved_covariates)
            input_features = [name for name, _, _ in layout]
            if planned_input_width is not None and len(input_features) != planned_input_width:
                raise refusal(
                    ValueError("Forecast input width differs from plan. Replan with the same covariate declaration"),
                    "FEATURE_SEMANTICS_MISMATCH",
                    variant="restore_or_match",
                    message="The recorded covariates semantics are invalid or inconsistent.",
                    details={"check": "covariates"},
                )
            static = [
                i
                for i, (_, source_col, _) in enumerate(layout)
                if resolved_covariates.get(source_col, {}).get("role") == "static"
            ]
            leads = any(name != source_col and target is None for name, source_col, target in layout)
            if leads and window_size < n_pred_steps:
                raise ValueError("A lead window must be at least as long as the forecast horizon")
            if leads and set_type == "full" and future_csv is None:
                raise ValueError("Full forecasting with numeric known covariates requires a future covariate CSV")
            _validate_static(source, id_col, resolved_covariates)
            if future_csv is not None:
                future_groups, future_binding = prepare_live_future(
                    df, roles, target_features, n_pred_steps, resolved_covariates, future_csv, frequency,
                    history_csv=csv_path, plan=ingestion_plan,
                )  # fmt: skip
        elif future_csv is not None:
            raise ValueError("Refit legacy forecasting state before supplying future covariates")
    training_rows = (split_info or {}).get("rows", {}).get("train")
    training = df if set_type == "train" else source.loc[source.index.isin(training_rows)] if training_rows else None
    if task_state is None:
        if preprocessing:
            fitted = fit_scaler(df[numeric].to_numpy(), numeric)
            if scaler_state is not None and scaler_state != fitted:
                raise refusal(
                    ValueError("Provided scaler differs from training observations"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "scaler", "check": "scaler"},
                )
            scaler_state = fitted
        elif scaler_state is not None:
            raise ValueError("Scaler requires standard-v1")
        task_state = {
            "version": 1,
            "task": task,
            "roles": roles,
            "window_size": window_size,
            "preprocessing": preprocessing,
            "scaler_state": scaler_state,
            "training_sha256": _training_hash(df, roles),
            "training_source_sha256": file_sha256(csv_path),
        }
        if semantics is not None:
            task_state.update(feature_semantics=semantics, feature_semantics_sha256=state_sha256(semantics))
        if task == "classification" or (task == "representation" and labels is not None):
            task_state["classes"] = sorted(set(labels.values()))
        elif task == "forecasting":
            task_state.update(
                n_pred_steps=n_pred_steps,
                target_features=list(target_features),
                covariates=resolved_covariates,
                covariates_sha256=state_sha256(resolved_covariates),
            )
            task_state.update(
                input_features=input_features,
                categorical_encoding=fit_categorical_encoding(df, id_col, categorical, target_features),
            )
    validate_task_state(task_state, task)
    if roles != task_state["roles"] or window_size != task_state["window_size"]:
        raise refusal(
            ValueError("Task state feature/role/window mismatch"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "task_state", "check": "task_state"},
        )
    # Older Windows states used pandas' native CRLF terminator.
    if training is not None and all(
        _training_hash(training, roles, ending) != task_state["training_sha256"] for ending in ("\n", "\r\n")
    ):
        raise refusal(
            ValueError("Task state training source mismatch"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "task_state", "check": "source"},
        )
    if (
        training is not None
        and (task == "classification" or (task == "representation" and labels is not None))
        and sorted(set(_labels(training, id_col, label_col).values())) != task_state["classes"]
    ):
        raise refusal(
            ValueError("Task state training class mapping mismatch"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "task_state", "check": "task_state"},
        )
    if task == "forecasting" and (
        n_pred_steps != task_state["n_pred_steps"] or list(target_features) != task_state["target_features"]
    ):
        raise refusal(
            ValueError("Task state forecast target/horizon mismatch"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "task_state", "check": "targets"},
        )
    if task == "classification" or (task == "representation" and labels is not None):
        mapping = {c: i for i, c in enumerate(task_state["classes"])}
        unknown = sorted(map(str, set(labels.values()) - mapping.keys()))
        if unknown:
            raise refusal(
                ValueError("Unknown class outside training mapping"),
                "TRAINING_CLASS_MISSING",
                variant="choice",
                details={"role": set_type, "classes": unknown[:20], "classes_total": len(unknown)},
            )
    if preprocessing:
        df = df.copy()
        df[numeric] = transform_values(df[numeric].to_numpy(), scaler_state)
        if not routed:
            samples, ids = _extract_samples(df, id_col, features)
    source_rows = {sid: list(g.index) for sid, g in df.groupby(id_col, sort=True)} if id_col else {0: list(df.index)}
    original_rows = (
        {sid: list(g.index) for sid, g in source.groupby(id_col, sort=True)} if id_col else {0: list(source.index)}
    )
    original_positions = {
        sid: {row: position for position, row in enumerate(rows)} for sid, rows in original_rows.items()
    }
    if task != "forecasting":
        # A supplied state or option sets the window size; refuse windows that are almost all padding before allocating.
        independent = task in ("classification", "clustering", "representation")
        count = len(samples) if independent else sum(-(-len(sample) // window_size) for sample in samples)
        data_cells = sum(map(len, samples)) * len(features)
        enforce_limit(
            count * window_size * len(features),
            max(MAX_WINDOW_CELLS, MAX_WINDOW_PADDING_FACTOR * data_cells),
            f"Prepared windows in {set_type}",
            "cells",
            "Use the training window size or a shorter window",
            budget="window_cells",
        )
    if task in ("classification", "clustering", "representation"):
        original, registry = _transform(samples, ids, window_size, "pad_only", True)
        for entry in registry.entries:
            entry.row_indices = source_rows[entry.original_sample_id]
        targets = None
    elif task == "anomaly_detection":
        registry = WindowRegistry(window_size=window_size, strategy="sliding_window")
        windows = []
        for sample, sid in zip(samples, ids):
            for start in range(0, len(sample), window_size):
                end = min(start + window_size, len(sample))
                pad = window_size - (end - start)
                registry.add(WindowEntry(len(windows), sid, start, end, bool(pad), pad, source_rows[sid][start:end]))
                window = np.full((window_size, len(features)), np.nan)
                window[: end - start] = sample[start:end]
                windows.append(window)
        original, targets = np.stack(windows), None
    else:
        registry = WindowRegistry(
            window_size=window_size,
            strategy="forecast_sliding",
            window_stride=window_stride,
            window_phase=window_phase,
        )
        history, future = [], []
        indices = [input_features.index(c) for c in target_features]
        minimum = window_size + (0 if set_type == "full" else n_pred_steps)
        # Series without a window in a role of a shared split were named by the plan; the others carry the role.
        shared = is_shared_split(split_info) and set_type != "full"
        if not shared and any(len(rows) < minimum for rows in source_rows.values()):
            raise refusal(
                ValueError("Sample too short for history and future within its split"),
                "SPLIT_SUPPORT_TOO_SHORT",
                variant="choice",
                details={
                    "role": set_type,
                    "measured": min(len(rows) for rows in source_rows.values()),
                    "minimum": minimum,
                    "unit": "observations",
                },
            )
        offsets = clock_offsets(window_phase, source, roles)
        phase_positions = {
            sid: phase_position(window_phase, rows, original_positions[sid], offsets.get(sid, 0))
            for sid, rows in source_rows.items()
        }
        check_forecast_budget(
            [(len(rows), phase_positions[sid]) for sid, rows in source_rows.items()],
            window_size,
            n_pred_steps,
            window_stride,
            set_type == "full",
            len(input_features),
            len(indices),
            set_type,
        )
        if routed:
            samples, ids = [], []
            for sid, group in entity_groups(df, id_col):
                positions = [original_positions[sid][row] for row in group.index]
                if leads and positions[-1] - positions[0] + 1 != len(positions):
                    raise ValueError("Forecast lead rows must be contiguous within each entity and split")
                samples.append(
                    forecast_sample(
                        group,
                        sid,
                        layout,
                        resolved_covariates,
                        n_pred_steps,
                        task_state["categorical_encoding"],
                        scaler_state,
                        future_groups.get(sid),
                    )
                )
                ids.append(sid)
        for sample, sid in zip(samples, ids):
            starts = forecast_starts(
                len(sample),
                window_size,
                n_pred_steps,
                window_stride,
                set_type == "full",
                phase_positions[sid],
            )
            for start in starts:
                end = start + window_size
                target_rows = source_rows[sid][end : end + n_pred_steps]
                entry = WindowEntry(
                    len(history),
                    sid,
                    start,
                    end,
                    row_indices=source_rows[sid][start:end],
                    target_row_indices=target_rows,
                    forecast_origin=original_positions[sid][source_rows[sid][end - 1]],
                )
                registry.add(entry)
                window = sample[start:end]
                if routed and static:
                    window = window.copy()
                    window[:, static] = sample[end - 1, static]
                history.append(window)
                target = np.full((n_pred_steps, len(indices)), np.nan)
                target[: len(target_rows)] = sample[end : end + len(target_rows), indices]
                future.append(target)
        if not history:
            raise refusal(
                ValueError(f"No aligned forecast windows in {set_type}; use a shorter window or smaller stride"),
                "FORECAST_WINDOWS_MISSING",
                variant="choice",
                details={"role": set_type, "window": window_size, "horizon": n_pred_steps, "stride": window_stride},
                message="No complete aligned forecast windows exist for the declared evaluation role.",
            )
        original, targets = np.stack(history), np.stack(future)
        registry.target_features, registry.n_pred_steps = list(target_features), n_pred_steps
        registry.covariates = copy.deepcopy(resolved_covariates)
        registry.covariates_sha256 = state_sha256(resolved_covariates)
    registry.n_features, registry.task_type, registry.format_version = len(input_features), task, 2
    registry.source_sha256, registry.source_row_count = file_sha256(csv_path), source_row_count
    registry.columns, registry.column_roles, registry.feature_columns = list(df.columns), roles, input_features
    if semantics is not None:
        registry.feature_semantics, registry.feature_semantics_sha256 = semantics, state_sha256(semantics)
    registry.ordering = "timestamp" if schema.timestamp_col else "row_order"
    registry.split_info = dict(split_info or {}, role=set_type)
    registry.split_info.pop("future_covariates", None)
    if future_binding is not None:
        registry.split_info["future_covariates"] = future_binding
    if "rows" not in registry.split_info:
        registry.split_info["rows"] = {set_type: list(df.index)}
    registry.split_info["time_basis"] = (
        "regular_timestamp"
        if future_binding is not None or (schema.timestamp_col and not allow_irregular)
        else "observation_index"
    )
    registry.task_state_sha256 = state_sha256(task_state)
    if preprocessing:
        registry.preprocessing, registry.scaler_sha256 = preprocessing, state_sha256(scaler_state)
    valid = np.zeros_like(original, dtype=bool)
    for e in registry.entries:
        valid[e.window_id, : e.actual_length] = True
    split_seed = int(
        np.random.SeedSequence([seed, ("train", "val", "test", "full").index(set_type)]).generate_state(1)[0]
    )
    mask_rate = 0 if set_type == "full" or (set_type == "train" and preprocessing is None) else missing_rate
    inputs = _inject_artificial_missing(original, mask_rate, split_seed)
    registry.split_info["masking"] = {
        "pattern": "point",
        "seed": split_seed,
        "rate": mask_rate,
    }
    result = {
        "X": inputs,
        "X_ori": original,
        "valid_mask": valid,
        "registry": registry,
        "profile": profile,
        "task_state": task_state,
    }
    if semantics is not None:
        result["feature_semantics"] = semantics
    if preprocessing:
        result["scaler_state"] = scaler_state
    if labels is not None:
        result["y"] = (
            np.array([mapping[labels[e.original_sample_id]] for e in registry.entries], dtype=np.int64)
            if task in ("classification", "representation")
            else np.array([labels[e.original_sample_id].encode("utf-8") for e in registry.entries])
        )
    if task == "anomaly_detection" and label_col:
        raw = pd.to_numeric(source[label_col].replace("", np.nan), errors="raise")
        if not raw.dropna().isin([0, 1]).all():
            raise ValueError("Anomaly truth must be point labels 0/1 or unavailable")
        truth = np.full(original.shape[:2], np.nan)
        for e in registry.entries:
            truth[e.window_id, : e.actual_length] = raw.loc[e.row_indices].to_numpy()
        result["anomaly_y"] = truth
    if targets is not None:
        target_valid = np.zeros_like(targets, dtype=bool)
        for e in registry.entries:
            target_valid[e.window_id, : len(e.target_row_indices)] = True
        result.update(X_pred=targets, X_pred_valid_mask=target_valid, target_features=list(target_features))
    return result
