"""Bounded ingestion window previews and prepared mapping checks."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import math

from ai4ts.refusals import refusal

from ..contracts.limits import (
    MAX_WINDOW_CELLS,
    SEPARATE_ENTITIES,
    enforce_limit,
    temporal_limit_remedy,
)
from .forecast_windows import (
    check_forecast_budget,
    clock_offsets,
    forecast_starts,
    forecast_window_count,
    phase_position,
    series_without_windows,
)
from .source_splits import is_shared_split, kept_rows

INDEPENDENT = ("classification", "clustering", "representation")


def _groups(source, roles):
    column = roles.get("sample_id_col")
    return list(source.groupby(column, sort=True)) if column else [(0, source)]


def _mapping_digest(entries):
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def _descriptors(groups, selected, task, length, horizon, full, stride, phase, offsets):
    for sid, original in groups:
        rows = [int(i) for i in original.index if i in selected]
        if not rows:
            continue
        n = len(rows)
        positions = {int(row): i for i, row in enumerate(original.index)}
        if task in INDEPENDENT:
            starts = [0]
        elif task == "forecasting":
            position = phase_position(phase, rows, positions, offsets.get(sid, 0))
            starts = forecast_starts(n, length, horizon, stride, full, position)
        else:
            starts = range(0, n, length)
        for start in starts:
            end = min(start + length, n)
            history = rows[start:end]
            future = rows[end : end + horizon] if task == "forecasting" else []
            yield {
                "sample_id": sid,
                "start": start,
                "end": end,
                "rows": history,
                "targets": future,
                "origin": positions[history[-1]] if task == "forecasting" else None,
            }


def registry_mapping_sha256(registry):
    """Compute a source-position digest independently of tensor values."""
    return _mapping_digest(
        {
            "sample_id": e.original_sample_id,
            "start": e.start_step,
            "end": e.end_step,
            "rows": e.row_indices,
            "targets": e.target_row_indices,
            "origin": e.forecast_origin if registry.task_type == "forecasting" else None,
        }
        for e in registry.entries
    )


def _room(groups, split, length, horizon):
    """How far a table reaches that cannot hold one forecast window and its horizon in every role."""
    pick = max if is_shared_split(split) else min  # with shared cutoffs, one series per role is enough
    held = [
        pick(n for _, group in groups if (n := int(group.index.isin(split["rows"][role]).sum())))
        for role in ("train", "val", "test")
    ]
    room = min(held)
    left = max(0, room - length)
    text = (
        f" With this window, the longest horizon these data allow is {left}."
        if left
        else f" In these data, a window and its horizon can take at most {room} rows together."
    )
    details = {"longest_horizon": left}
    if split["policy"] != "entity":
        # Validation, the smallest role, gets a tenth of the rows.
        needed = 10 * (length + horizon)
        most = max(len(group) for _, group in groups)
        text = f" That takes a series of about {needed} rows; the longest here has {most}.{text}"
        details |= {"series_rows": most, "series_rows_needed": needed}
    return text, details


def _preview(source, roles, task, parameters, split, temporal_result=None):
    length, horizon = parameters["window_size"], parameters.get("horizon") or 0
    features = len(parameters.get("input_features", roles["feature_cols"]))
    targets = len(parameters.get("targets") or [])
    stride = parameters.get("window_stride", 1)
    phase = parameters.get("window_phase", "split")
    source = kept_rows(source, split)
    groups = _groups(source, roles)
    offsets = clock_offsets(phase, source, roles)
    if task == "forecasting":
        # Complete horizons in a split are a subset in count of the full source per entity.
        # The full role also keeps one terminal origin, so it bounds every role.
        check_forecast_budget(
            [(len(g), 0) for _, g in groups],
            length,
            horizon,
            stride,
            True,
            features,
            targets,
            "full",
            temporal_result=temporal_result,
        )
    result = {}
    for role in ("train", "val", "test", "full"):
        if role == "full" and task not in ("imputation", "forecasting"):
            continue
        selected = set(source.index if role == "full" else split["rows"][role])
        spans = []
        minimum = length + (0 if role == "full" else horizon) if task == "forecasting" else 1
        parts = [(sid, original, original.loc[original.index.isin(selected)]) for sid, original in groups]
        short = [(str(sid), len(group)) for sid, _, group in parts if 0 < len(group) < minimum]
        # Shared cutoff times leave some series without a window in a role; the others carry it, and these are named.
        without = []
        if is_shared_split(split) and role != "full":
            without = (
                series_without_windows(groups, selected, length, horizon, stride, phase, offsets)
                if task == "forecasting"
                else [sid for sid, _, group in parts if group.empty]  # a shorter window is padded
            )
        if short and (not without or len(without) == len(groups)):
            entity, rows = short[0]
            others = f" {len(short) - 1} other entities are too short as well." if len(short) > 1 else ""
            room, reach = _room(groups, split, length, horizon)
            raise refusal(
                ValueError(
                    f"Entity {entity!r} has {rows} {role} rows; one forecast window and its horizon need {minimum}."
                    f"{others}{room}"
                ),
                "SPLIT_SUPPORT_TOO_SHORT",
                variant="window",
                details={
                    "role": role,
                    "entity": entity,
                    "measured": rows,
                    "minimum": minimum,
                    "unit": "rows",
                    **reach,
                    **(
                        {"entities": [name for name, _ in short[:20]], "entities_total": len(short)}
                        if len(short) > 1
                        else {}
                    ),
                },
                message="A split role is shorter than one forecast window and its horizon"
                + (f" in {len(short)} of {len(groups)} entities." if len(short) > 1 else "."),
            )
        for sid, original, group in parts:
            if group.empty:
                continue
            if task in INDEPENDENT and len(group) > length:
                raise refusal(
                    ValueError("Sample exceeds training window; truncation is forbidden"),
                    "CONTEXT_LENGTH_INVALID",
                    variant="rerun",
                    details={"field": "window_size", "actual": length, "minimum": len(group)},
                    message="The context would truncate a complete sample.",
                )
            if sid in without:
                continue
            position = original.index.get_loc(group.index[0]) + offsets.get(sid, 0) if phase == "aligned" else 0
            spans.append((len(group), position))
        lengths = [n for n, _ in spans]
        windows = sum(
            (
                1
                if task in INDEPENDENT
                else (
                    forecast_window_count(n, length, horizon, stride, role == "full", position)
                    if task == "forecasting"
                    else math.ceil(n / length)
                )
            )
            for n, position in spans
        )
        if task == "forecasting" and phase == "aligned" and not windows:
            raise refusal(
                ValueError(f"No aligned forecast windows in {role}; use a shorter window or smaller stride"),
                "FORECAST_WINDOWS_MISSING",
                variant="choice",
                details={"role": role, "window": length, "horizon": horizon, "stride": stride},
                message="No complete aligned forecast windows exist for the declared evaluation role.",
            )
        input_cells = windows * length * features
        target_cells = windows * horizon * targets
        if task != "forecasting":
            remedy = temporal_limit_remedy(
                f"Use a shorter window or select fewer input features. {SEPARATE_ENTITIES}", temporal_result
            )
            enforce_limit(
                input_cells, MAX_WINDOW_CELLS, f"Prepared windows in {role}", "cells", remedy, budget="window_cells"
            )
            if task not in INDEPENDENT + ("imputation",):
                enforce_limit(
                    len(source) * length * features,
                    MAX_WINDOW_CELLS,
                    f"Prepared window conservative bound in {role}",
                    "cells",
                    remedy,
                    budget="window_cells",
                )
        padding = 0 if task == "forecasting" else windows * length - sum(lengths)
        data = source.loc[source.index.isin(selected), roles["feature_cols"]]
        result[role] = {
            "source_rows": len(data),
            "samples": len(lengths),
            "windows": windows,
            "X_shape": [windows, length, features],
            "X_pred_shape": [windows, horizon, targets] if task == "forecasting" else None,
            "target_values": target_cells,
            "unknown_future_windows": len(lengths) if role == "full" and task == "forecasting" else 0,
            "padding_steps": padding,
            "natural_missing_cells": int(data.isna().sum().sum()),
            "observed_source_cells": int(data.notna().sum().sum()),
            "input_cells": input_cells,
            "array_bytes_estimate": input_cells * (8 * 2 + 1 * 2) + target_cells * 9,
            "mapping_sha256": _mapping_digest(
                _descriptors(groups, selected, task, length, horizon, role == "full", stride, phase, offsets)
            ),
            **({"series_without_windows": [str(sid) for sid in without]} if without else {}),
        }
    return result


def verify_prepared_plan(plan, role, result):
    """Compare real prepared tensors/registry with the preview before model fitting."""
    expected = plan["preview"][role]
    registry = result["registry"]
    target_shape = list(result["X_pred"].shape) if "X_pred" in result else None
    model_columns = plan["parameters"].get("input_features")
    if (
        registry.window_stride != plan["parameters"].get("window_stride", 1)
        or registry.window_phase != plan["parameters"].get("window_phase", "split")
        or list(result["X"].shape) != expected["X_shape"]
        or (model_columns is not None and registry.feature_columns != model_columns)
        or target_shape != expected["X_pred_shape"]
        or sum(e.pad_length for e in registry.entries) != expected["padding_steps"]
        or registry_mapping_sha256(registry) != expected["mapping_sha256"]
    ):
        raise refusal(
            ValueError(f"Prepared {role} shape/window/padding/source mapping differs from plan"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The preparation evidence differs from its bound mapping.",
            details={"field": "preparation", "check": "mapping"},
        )


def _shared_split_lines(plan):
    """When every series is cut, and which series a role goes without."""
    split = plan["split"]
    if not is_shared_split(split):
        return []

    def named(names):
        return ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")

    return [
        "All series share these cutoffs: validation starts at {val}, test at {test}.".format(**split["cutoffs"]),
        *(
            f"Series without a {role} window: {named(facts['series_without_windows'])}."
            for role, facts in plan["preview"].items()
            if "series_without_windows" in facts
        ),
        *([f"Series left out of every role: {named(split['left_out'])}."] if "left_out" in split else []),
        "",
    ]


def render_ingestion_preview(plan):
    """Render bounded human-readable facts; actual masks and model quality are unknown."""
    lines = [f"# CSV ingestion: {plan['status']}", "", f"Task: {plan['request']['task']}"]
    if "source" in plan:
        lines += [f"Source rows: {plan['source']['rows']}; SHA256: {plan['source']['sha256']}"]
        lines += [
            f"- {name}: {facts['role']} — {facts['reason']}"
            for name, facts in list(plan["source"]["candidates"].items())[:40]
        ]
    lines += [f"- Required: {item}" for item in plan["unresolved"]]
    lines += [f"- Blocked: {item}" for item in plan["errors"]]
    if plan.get("version") == 2 and plan.get("time_selection"):
        selected = plan["time_selection"]
        lines += [
            "",
            f"Confirmed time representation: {selected['kind']}",
            f"Reason/consequences: {selected['reason']}",
            f"Origin source: {selected['origin_source_sha256']}; current input: {selected['input_sha256']}",
            "History/horizon count records. Future physical timestamps and model quality remain unverified.",
            "No fitted scaler/model/threshold is inherited. No natural/new missing cell becomes evaluation truth.",
        ]
        if plan.get("next_step"):
            lines += [f"Preparation required: {json.dumps(plan['next_step'], ensure_ascii=False)}"]
    if plan["status"] == "ready":
        lines += [
            "",
            f"Confirmed roles: {json.dumps(plan['roles'], ensure_ascii=False)}",
            f"Evaluation: {plan['split']['policy']}; time basis: {plan['time_basis']}",
            *([f"Time: {plan['confirmation']['time']}"] if "time" in plan["confirmation"] else []),
            f"Window policy: {plan['window_policy']}; L={plan['parameters']['window_size']}; H={plan['parameters']['horizon']}",
            *([f"Window phase: {plan['parameters']['window_phase']}"] if "window_phase" in plan["parameters"] else []),
            "Default L is an engineering rule, not an inferred signal period. Duration means observation count, not endpoint span.",
            "",
            *_shared_split_lines(plan),
            "|Split|Windows|X shape|Future shape|Padding steps|Natural missing cells|Estimated array bytes|",
            "|---|---:|---|---|---:|---:|---:|",
        ]
        for role, facts in plan["preview"].items():
            lines.append(
                f"|{role}|{facts['windows']}|{facts['X_shape']}|{facts['X_pred_shape']}|{facts['padding_steps']}|{facts['natural_missing_cells']}|{facts['array_bytes_estimate']}|"
            )
        lines += [
            "",
            "Full-source inference is separate from held-out evaluation; terminal unknown futures are unscored.",
            "Natural missing, eligible observed truth and padding are distinct. Actual artificial mask counts are recorded only after preparation.",
            "Array bytes are an estimate for float64 inputs/truth and boolean masks; model/framework peak memory and training time are unknown.",
            "No model/scaler fitting, artificial masking, prediction or resampling occurred. Full per-entity sampling facts and mappings are in plan.json.",
        ]
    return "\n".join(lines) + "\n"
