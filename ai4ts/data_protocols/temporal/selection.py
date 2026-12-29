"""Bind a confirmed time representation to an ingestion plan."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from pathlib import Path

from ai4ts.refusals import refusal

from ..contracts.entries import asked, blocked
from ..contracts.fingerprints import content_sha256
from ..preparation.registry import file_sha256
from . import formats
from .sources import Clarification, _duration, declaration, recorded_declaration
from .time_basis import preview_time_basis


def _selection(csv_path, supplied, preview, arguments, *, _description=None):
    from ..preparation.sampling import _steps

    task = arguments["task"]
    temporal_result = arguments.get("temporal_result")
    record = declaration(supplied)
    if record.get("schema", "timeseries-time-selection-v1") != "timeseries-time-selection-v1":
        raise refusal(
            ValueError("Unsupported time selection schema"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "schema", "expected_schema": "timeseries-time-selection-v1"},
            message="The time-selection declaration schema is unsupported.",
        )
    digest = record.pop("sha256", None)
    if digest is not None and digest != content_sha256(record):
        raise refusal(
            ValueError("Time selection content changed; confirm material differences"),
            "TIME_SELECTION_MISMATCH",
            variant="restore_or_match",
            message="The time selection differs from the recorded digest.",
            details={"field": "digest"},
        )
    if record.get("kind") not in ("observation_index", "regular_grid"):
        raise Clarification(
            "Choose observation_index or regular_grid",
            reason="TIME_REPRESENTATION_UNDECLARED",
            why="The representation decides whether positions or a regular grid stand in for time.",
            target="--time-selection",
        )
    if (
        record.get("impact_acknowledged") is not True
        or not isinstance(record.get("reason"), str)
        or not record["reason"].strip()
    ):
        raise Clarification(
            "Record the confirmed representation and its known consequences",
            reason="TIME_CONSEQUENCES_NOT_CONFIRMED",
            why="Each representation changes which gaps and calendar effects the analysis can see.",
            target="--time-confirmation",
        )
    if len(record["reason"]) > 2000:
        raise refusal(
            ValueError("Time confirmation exceeds bounded text length"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "reason"},
            message="The time confirmation text exceeds its bound.",
        )
    context = record.get("context", {})
    if not isinstance(context, dict) or context.get("task", task) != task:
        raise refusal(
            ValueError("Time choice belongs to a different task context"),
            "TIME_SELECTION_MISMATCH",
            variant="restore_or_match",
            message="The time selection differs from the recorded task.",
            details={"field": "task"},
        )
    context = dict(context, task=task)
    index = record["kind"] == "observation_index"
    frequency = (record.get("grid") or {}).get("frequency")
    if not index and frequency is None:
        raise Clarification(
            "Declare the regular-grid frequency and origin",
            reason="GRID_FREQUENCY_UNDECLARED",
            why="The frequency decides the regular grid that every observation is placed on.",
            target="--frequency",
            details={"timestamp_column": preview["roles"]["timestamp_col"]},
            answer={"supply": "frequency", "value_type": "string"},
        )
    sampling = [{"regular_step_seconds": _duration(frequency) / 1e9 if frequency else None}]
    inherited = preview.get("inherited_split") or {}
    operation = {
        "window_size": _steps(arguments["window_size"], sampling, index, _description=_description)
        if arguments["window_size"] is not None
        else None,
        "horizon": _steps(arguments["horizon"], sampling, index, _description=_description)
        if arguments["horizon"] is not None
        else None,
        "targets": arguments["targets"],
        "split_policy": arguments["split_policy"] or inherited.get("policy"),
        "clustering_model": arguments["clustering_model"] if task == "clustering" else None,
        "n_clusters": arguments["n_clusters"] if task == "clustering" else None,
        "anomaly_rate": arguments["anomaly_rate"] if task == "anomaly_detection" else None,
    }
    if context.get("operation", operation) != operation:
        raise refusal(
            ValueError("Time selection operation context changed; confirm material differences"),
            "TIME_SELECTION_MISMATCH",
            variant="restore_or_match",
            message="The time selection differs from the recorded context.",
            details={"field": "context"},
        )
    context["operation"] = operation
    current = preview["source"]["sha256"]
    role_hash = preview["roles_sha256"]
    if record.get("roles_sha256", role_hash) != role_hash:
        raise refusal(
            ValueError("Time selection roles changed"),
            "TIME_SELECTION_MISMATCH",
            variant="restore_or_match",
            message="The time selection differs from the recorded roles.",
            details={"field": "roles"},
        )
    origin = record.get("origin_source_sha256", current)
    previous = record.get("input_sha256", current)
    if origin != current:
        if temporal_result is None:
            raise refusal(
                ValueError("Changed input requires the verified temporal transition from the original decision"),
                "TIME_SELECTION_MISMATCH",
                variant="restore_or_match",
                message="The time selection differs from the recorded transition.",
                details={"field": "transition"},
            )
        reference = preview["derived_reference"]
        temporal = recorded_declaration(Path(reference["path"]) / "plan.json", "temporal_plan")
        if temporal["source"]["sha256"] != origin or previous not in {origin, current}:
            raise refusal(
                ValueError("Time selection origin/input does not match the verified temporal transition"),
                "TIME_SELECTION_MISMATCH",
                variant="restore_or_match",
                message="The time selection differs from the recorded origin.",
                details={"field": "origin"},
            )
        expected = record.get("grid")
        actual = temporal["request"]
        if record["kind"] == "regular_grid":
            if (
                not expected
                or actual["mode"] != expected["mode"]
                or _duration(actual["frequency"]) != _duration(expected["frequency"])
            ):
                raise refusal(
                    ValueError("Verified transformation differs from the confirmed grid"),
                    "TIME_SELECTION_MISMATCH",
                    variant="restore_or_match",
                    message="The time selection differs from the recorded grid.",
                    details={"field": "grid"},
                )
            expected_anchor = (
                formats.EPOCH if expected.get("origin", "epoch") == "epoch" else formats.instant(expected["origin"])
            )
            if (
                expected_anchor.tzinfo is None
                or int(expected_anchor.tz_convert("UTC").as_unit("ns").value) != temporal["origin_ns"]
            ):
                raise refusal(
                    ValueError("Verified transformation uses another grid origin"),
                    "TIME_SELECTION_MISMATCH",
                    variant="restore_or_match",
                    message="The time selection differs from the recorded grid origin.",
                    details={"field": "grid_origin"},
                )
            if (actual.get("reducers") or None) != (expected.get("reducers") or None) or (
                actual.get("drop_columns") or None
            ) != (expected.get("drop_columns") or None):
                raise refusal(
                    ValueError("Verified aggregation/exclusion differs from the confirmed choice"),
                    "TIME_SELECTION_MISMATCH",
                    variant="restore_or_match",
                    message="The time selection differs from the recorded aggregation.",
                    details={"field": "aggregation"},
                )
        elif actual["mode"] != "normalize":
            raise refusal(
                ValueError("Observation-index choice does not authorize a grid transformation"),
                "TIME_SELECTION_MISMATCH",
                variant="restore_or_match",
                message="The time selection differs from the recorded representation.",
                details={"field": "representation"},
            )
        if actual.get("timezone") != record.get("timezone"):
            raise refusal(
                ValueError("Verified timezone differs from the confirmed interpretation"),
                "TIME_SELECTION_MISMATCH",
                variant="restore_or_match",
                message="The time selection differs from the recorded timezone.",
                details={"field": "timezone"},
            )
    elif previous != current:
        raise refusal(
            ValueError("Time selection input does not match this source"),
            "TIME_SELECTION_MISMATCH",
            variant="restore_or_match",
            message="The time selection differs from the recorded source.",
            details={"field": "source"},
        )
    record.update(
        schema="timeseries-time-selection-v1",
        origin_source_sha256=origin,
        input_sha256=current,
        roles_sha256=role_hash,
        context=context,
        timezone=record.get("timezone"),
        horizon_unit="record_steps",
        future_wall_clock="unknown",
        inherited_fitted_state="none",
    )
    record["sha256"] = content_sha256(record)
    return record


def create_time_selection_plan(csv_path, supplied, legacy_arguments, *, _description=None):
    """Compose a v2 decision with the unchanged v1 split/window implementation."""
    from ..preparation.ingestion_plans import create_ingestion_plan

    request = copy.deepcopy(legacy_arguments)
    request["time_selection"] = declaration(supplied)
    value = {
        "version": 2,
        "status": "needs_clarification",
        "request": request,
        "unresolved": [],
        "errors": [],
    }
    try:
        declared = request["time_selection"]
        grid = declared.get("grid") or {}
        if not isinstance(grid, dict):
            raise refusal(
                ValueError("Grid declaration must be an object"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "grid"},
                message="The time-selection grid declaration is not an object.",
            )
        # After verified aggregation the output is already labelled on the grid;
        # do not propose aggregation for a second time just to inspect its clock.
        transitioned = declared.get("origin_source_sha256") not in (
            None,
            file_sha256(csv_path),
        )
        candidate = dict(grid)
        if transitioned and declared.get("kind") == "regular_grid":
            candidate = {key: item for key, item in candidate.items() if key not in ("reducers", "drop_columns")}
            candidate["mode"] = "regularize"
        preview = preview_time_basis(
            csv_path,
            request.get("roles"),
            timezone=declared.get("timezone"),
            temporal_result=request.get("temporal_result"),
            reshape_result=request.get("reshape_result"),
            merge_result=request.get("merge_result"),
            _plan_snapshot=True,
            _description=_description,
            **candidate,
        )
        value["time_preview"] = preview
        if "source" in preview:
            value["source"] = preview["source"]
        if preview["status"] != "ready":
            # The new outer plan carries the nested preview's structured entries, so its decisions are asked.
            value.update(
                status=preview["status"],
                unresolved=preview["unresolved"],
                errors=preview["errors"],
                **{key: preview[key] for key in ("diagnostics", "questions") if preview.get(key)},
            )
            value["sha256"] = content_sha256(value)
            return value
        selected = _selection(csv_path, declared, preview, request, _description=_description)
        request.update(roles=preview["roles"], time_selection=selected)
        value["time_selection"] = selected
        value["roles"] = preview["roles"]
        index = selected["kind"] == "observation_index"
        if not index and request["allow_irregular"]:
            raise refusal(
                ValueError("allow_irregular=True conflicts with regular_grid"),
                "TIME_SELECTION_MISMATCH",
                variant="restore_or_match",
                message="The time selection differs from the recorded allow irregular.",
                details={"field": "allow_irregular"},
            )
        if any(group["duplicate_rows"] for group in preview["entities"]):
            raise refusal(
                ValueError("Duplicate instants require a separately confirmed temporal duplicate policy"),
                "SOURCE_TIMESTAMP_MISMATCH",
                variant="choice",
                details={},
                message="Duplicate source instants lack a separately confirmed policy.",
            )
        if not index and not grid.get("frequency"):
            raise Clarification(
                "Declare the regular-grid frequency and origin",
                reason="GRID_FREQUENCY_UNDECLARED",
                why="The frequency decides the regular grid that every observation is placed on.",
                target="--frequency",
                details={"timestamp_column": preview["roles"]["timestamp_col"]},
                answer={"supply": "frequency", "value_type": "string"},
            )
        needs_normalize = preview["requires_normalization"]
        needs_grid = not index and (
            preview["grid"]["output_rows"] != preview["source"]["rows"]
            or (grid.get("mode", "regularize") == "aggregate" and not transitioned)
        )
        if needs_normalize or needs_grid:
            value.update(
                status="needs_preparation",
                next_step={
                    "operation": "temporal",
                    "mode": ("normalize" if needs_normalize and index else grid.get("mode", "regularize")),
                    "timezone": selected["timezone"],
                    "grid": selected.get("grid"),
                    "reason": "Use the existing plan/run/inspect, then pass the verified derived source; do not repeat the time choice.",
                },
            )
        else:
            arguments = {key: item for key, item in request.items() if key != "time_selection"}
            arguments["allow_irregular"] = index
            value = create_ingestion_plan(csv_path, **arguments, _description=_description)
            value.update(version=2, time_selection=selected, time_preview=preview)
            value["request"]["time_selection"] = selected
    except Clarification as error:
        value.update(status="needs_clarification", unresolved=[str(error)], **asked(error))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        blocked(value, error)
    value.pop("sha256", None)
    value["sha256"] = content_sha256(value)
    return value
