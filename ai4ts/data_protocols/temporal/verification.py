"""Independently verify saved temporal output and source lineage."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math

import pandas as pd

from ...refusals import digests, mapping, refusal, require_binding, require_record, require_typed, text
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import verified_result_identity
from ..preparation.registry import file_sha256
from . import formats
from .artifact_files import LIMITATIONS, _json, _read, _require
from .increments import SUFFIX
from .plans import RESULT_SCHEMA, TEMPORAL_RESULT_VERSIONS, validate_temporal_plan
from .sources import _role, _source, iso


def _expected_increments(plan, source, times, numbers, rows):
    """Recompute every increment cell from the source readings, pair by pair, keyed by (output row, counter).

    NUMBERS maps each retained source row to the number of the output row that holds it; ROWS counts the output
    rows. Each difference between consecutive present readings of an entity belongs to the row of its later reading.
    """
    cells, counts = {}, []
    restarts = plan["request"].get("counter_resets") or {}
    for name in plan["request"].get("increments") or []:
        tally = {"column": name, "resets": 0, "corrections": 0, "missing_increments": 0}
        for group in plan["groups"]:
            present = [
                row
                for row in sorted(group["retained"], key=lambda row: (times[row], row))
                if math.isfinite(float(source.at[row, name]))
            ]
            pairs = {}
            for before, after in zip([None, *present], present):
                pairs.setdefault(numbers[after], []).append((before, after))
            for number, found in pairs.items():
                differences, reason = [], None
                if found[0][0] is None:
                    reason = "first-reading"
                elif numbers[found[0][0]] != number - 1:
                    reason = "gap"
                for before, after in found:
                    if before is None:
                        continue
                    low, high = float(source.at[before, name]), float(source.at[after, name])
                    if high < low / 2 and high < low:
                        tally["resets"] += 1
                        if restarts.get(name) != "restart":
                            reason = reason or "reset"
                        differences.append(high)
                    else:
                        tally["corrections"] += high < low
                        differences.append(high - low)
                read = ([found[0][0]] if found[0][0] is not None else []) + [after for _, after in found]
                cells[number, name] = (math.nan if reason else math.fsum(differences), read, reason)
        for number in range(rows):
            cells.setdefault((number, name), (math.nan, [], "no-reading"))
            tally["missing_increments"] += math.isnan(cells[number, name][0])
        counts.append(tally)
    return cells, counts


def _verify_data(root):
    if root.is_symlink() or not root.is_dir():
        raise refusal(
            ValueError("Invalid temporal result directory"),
            "ANALYSIS_FILE_UNSAFE",
            variant="restore",
            details={"path": ".", "check": "bundle_directory"},
        )
    from ..preparation.composition import SCHEMA as DATE_PARTS_SCHEMA
    from ..preparation.composition import verify_composition
    from .entity_selection import SCHEMA as SELECTION_SCHEMA
    from .entity_selection import verify_selection

    saved = _json(root, "result.json")
    if saved.get("schema") == SELECTION_SCHEMA:
        return verify_selection(root, saved)
    if saved.get("schema") == DATE_PARTS_SCHEMA:
        return verify_composition(root, _read(root, "data.csv"), saved)
    _require(
        saved.get("schema") == RESULT_SCHEMA and saved.get("status") == "success",
        "Incomplete/unsupported result",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "schema", "check": "schema_status"},
    )
    fields = {"files": digests, "source_sha256": text, "derived_sha256": text, "plan_sha256": text}
    require_record(saved, {**fields, "roles": mapping, "summary": mapping, "split_status": text})
    required = {"source.csv", "plan.json", "data.csv", "lineage.jsonl", "report.md", "execution.json"}
    _require(
        required.issubset(saved["files"]),
        "Incomplete artifact inventory",
        reason="ANALYSIS_ARTIFACT_MISSING",
        variant="restore",
        details={"path": "result.json", "artifact": "artifact inventory", "check": "artifact_inventory"},
    )
    for name, digest in saved["files"].items():
        if file_sha256(_read(root, name)) != digest:
            raise refusal(
                ValueError("Artifact hash mismatch: " + name),
                "ARTIFACT_DIGEST_MISMATCH",
                variant="recover",
                details={"check": "temporal_artifact"},
                message="A temporal artifact differs from its manifest.",
            )
    execution = _json(root, "execution.json")
    expected_execution = {
        "status": "success",
        "temporal_runs": 1,
        "model_fit": 0,
        "model_predict": 0,
        "statistical_estimation": 0,
        "replay": 0,
        "provider": 0,
    }
    require_binding(execution == expected_execution, "Execution accounting differs", "execution_accounting")
    require_typed(execution, expected_execution, "execution", "execution.json")
    plan = _json(root, "plan.json")
    validate_temporal_plan(plan, _read(root, "source.csv"), verify=True)
    identity = verified_result_identity(saved, plan, TEMPORAL_RESULT_VERSIONS[0], plan.get("implementation"))
    require_binding(
        saved.get("reshape_result") == plan.get("reshape_result"), "Reshape parent reference differs", "reshape_parent"
    )
    require_binding(
        saved.get("merge_result") == plan.get("merge_result"), "Merge parent reference differs", "merge_parent"
    )
    require_binding(
        saved.get("temporal_result") == plan.get("temporal_result"),
        "Composition parent reference differs",
        "composition_parent",
    )
    from ..profiling.analysis_source import plan_readings

    source, roles, _, times = _source(
        root / "source.csv", plan["roles"], plan["request"]["timezone"], readings=plan_readings(plan)
    )
    data = pd.read_csv(_read(root, "data.csv"), dtype=str, keep_default_na=False)
    require_binding(
        list(data.columns) == plan["columns"] and len(data) == plan["preview"]["output_rows"],
        "Derived shape differs",
        "shape",
    )
    require_binding(
        file_sha256(root / "data.csv") == saved["derived_sha256"], "Derived source identity differs", "derived_identity"
    )
    counters = plan["request"].get("increments") or []
    added = [name + SUFFIX for name in counters]
    result_roles = dict(roles, feature_cols=roles["feature_cols"] + added) if added else roles
    require_binding(
        saved["source_sha256"] == plan["source"]["sha256"]
        and saved["plan_sha256"] == plan["sha256"]
        and saved["roles"] == result_roles,
        "Result identity/roles differ",
        "identity_roles",
    )
    require_typed(saved["roles"], result_roles, "roles")
    mode, step, origin = plan["request"]["mode"], plan["frequency_ns"], plan["origin_ns"]
    group_by_entity = {g["entity"]: g for g in plan["groups"]}
    expected_members = {}
    for group in plan["groups"]:
        for row in group["retained"]:
            tick = times[row] if mode != "aggregate" else origin + (times[row] - origin) // step * step
            expected_members.setdefault((group["entity"], tick), []).append(row)
    expected_order = []
    for group in plan["groups"]:
        points = (
            [times[i] for i in group["retained"]]
            if mode == "normalize"
            else range(group["first"], group["last"] + 1, step)
        )
        expected_order.extend((group["entity"], point) for point in points)
    numbers = {row: n for n, key in enumerate(expected_order) for row in expected_members.get(key, [])}
    increments, counts = _expected_increments(plan, source, times, numbers, len(expected_order))
    summary = {
        "output_missing": 0,
        "empty_buckets": 0,
        "all_missing_cells": 0,
        "original_missing_cells": 0,
        "last_missing_cells": 0,
        "grid_added_cells": 0,
    }
    seen = []
    inherited = {name: [] for name in ("train", "val", "test")}
    with _read(root, "lineage.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream):
            if number >= len(data):
                raise refusal(
                    ValueError("Too many lineage rows"),
                    "RESOURCE_LIMIT_EXCEEDED",
                    variant="artifact_limit",
                    details={"limit": "lineage_rows", "measured": number + 1, "maximum": len(data), "unit": "rows"},
                )
            item = json.loads(line)
            entity = item["entity"]
            require_binding(entity in group_by_entity, "Unknown lineage entity", "lineage_entity")
            group = group_by_entity[entity]
            label = formats.instant(data.at[number, roles["timestamp_col"]])
            require_binding(label.tzinfo is not None, "Derived timestamps need UTC", "timestamp_timezone")
            label = int(label.as_unit("ns").value)
            tick = label - step if mode == "aggregate" else label
            require_binding(
                item["row"] == number and item["time"] == iso(label),
                "Lineage position/time differs",
                "lineage_position_time",
            )
            require_typed(item["row"], number, "row", "lineage.jsonl")
            rows = expected_members.get((entity, tick), [])
            require_binding(item["source_rows"] == rows, "Source membership differs", "source_membership")
            require_typed(item["source_rows"], rows, "source_rows", "lineage.jsonl")
            if roles["sample_id_col"]:
                require_binding(
                    data.at[number, roles["sample_id_col"]] == entity, "Entity string differs", "entity_string"
                )
            seen.append((entity, tick))
            if mode == "aggregate":
                require_binding(
                    tick >= group["first"] and tick <= group["last"] and (tick - origin) % step == 0,
                    "Bucket is outside its declared grid",
                    "grid_bucket",
                )
                require_binding(
                    item["interval_start"] == iso(tick) and item["interval_end"] == iso(label),
                    "Interval differs",
                    "interval",
                )
                require_binding(
                    item["extends_before_observations"] == (tick < group["original_first"])
                    and item["extends_after_observations"] == (label > group["original_last"]),
                    "Edge scope differs",
                    "edge_scope",
                )
                require_typed(
                    item["extends_before_observations"], tick < group["original_first"], "edge", "lineage.jsonl"
                )
                require_typed(
                    item["extends_after_observations"], label > group["original_last"], "edge", "lineage.jsonl"
                )
                summary["empty_buckets"] += not bool(rows)
            elif mode == "regularize":
                require_binding(
                    group["first"] <= tick <= group["last"] and (tick - origin) % step == 0, "Grid differs", "grid"
                )
            else:
                require_binding(
                    bool(rows) and tick == times[rows[0]],
                    "Normalized row has no original observation",
                    "normalized_source",
                )
            unknown = [c for c in plan["metadata"] if not rows and c not in group["constants"]]
            require_binding(item["metadata_unknown"] == unknown, "Metadata unknown flags differ", "metadata_unknown")
            for column in plan["metadata"]:
                value = (
                    source.at[rows[0], column] if rows and mode != "aggregate" else group["constants"].get(column, "")
                )
                require_binding(data.at[number, column] == value, "Metadata differs", "metadata")
            require_binding(
                set(item["cells"]) == set(result_roles["feature_cols"]),
                "Feature support schema differs",
                "feature_support",
            )
            for name in counters:
                expected, read, reason = increments[number, name]
                cell = data.at[number, name + SUFFIX]
                require_binding(
                    (float(cell) == expected) if cell else math.isnan(expected), "Increment differs", "increment_value"
                )
                expected_cell = {"method": "increment", "contributors": read, "unknown_reason": reason}
                require_binding(
                    item["cells"][name + SUFFIX] == expected_cell, "Increment lineage differs", "increment_lineage"
                )
                require_typed(item["cells"][name + SUFFIX], expected_cell, "cells", "lineage.jsonl")
            for feature in roles["feature_cols"]:
                finite = [row for row in rows if math.isfinite(float(source.at[row, feature]))]
                method = plan["request"]["reducers"][feature] if mode == "aggregate" else "copy"
                chosen = rows[-1] if rows and method == "last" else rows[0] if rows and method == "copy" else None
                if chosen is not None:
                    expected = float(source.at[chosen, feature])
                    contributors = [chosen] if math.isfinite(expected) else []
                else:
                    values = [float(source.at[row, feature]) for row in finite]
                    expected = (
                        (math.fsum(values) / len(values) if method == "mean" else math.fsum(values))
                        if values
                        else math.nan
                    )
                    contributors = finite
                actual = float(data.at[number, feature]) if data.at[number, feature] else math.nan
                if method in ("copy", "last"):
                    require_binding(
                        actual == expected or math.isnan(actual) and math.isnan(expected),
                        "Copied value differs",
                        "copied_value",
                    )
                else:
                    require_binding(
                        math.isnan(actual)
                        and math.isnan(expected)
                        or math.isfinite(actual)
                        and math.isfinite(expected)
                        and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                        "Aggregate value differs",
                        "aggregate_value",
                    )
                reason = None
                if math.isnan(expected):
                    reason = (
                        "grid-added"
                        if mode == "regularize" and not rows
                        else (
                            "empty-bucket"
                            if not rows
                            else (
                                "original-missing"
                                if mode != "aggregate"
                                else "last-missing"
                                if method == "last" and finite
                                else "all-missing"
                            )
                        )
                    )
                    summary["output_missing"] += 1
                    key = {
                        "grid-added": "grid_added_cells",
                        "original-missing": "original_missing_cells",
                        "all-missing": "all_missing_cells",
                        "last-missing": "last_missing_cells",
                    }.get(reason)
                    if key:
                        summary[key] += 1
                expected_cell = {
                    "method": method,
                    "record_count": len(rows),
                    "finite_count": len(finite),
                    "contributors": contributors,
                    "selected_row": chosen,
                    "unknown_reason": reason,
                }
                require_binding(
                    item["cells"][feature] == expected_cell,
                    "Support/denominator/contributor differs",
                    "support_denominator_contributor",
                )
                require_typed(item["cells"][feature], expected_cell, "cells", "lineage.jsonl")
            role = _role(tick, group["boundary"]) if group["boundary"] else None
            require_binding(item["split"] == role, "Inherited role differs", "inherited_role")
            if role:
                inherited[role].append(number)
    require_binding(
        seen == expected_order and summary == saved["summary"],
        "Output coverage/summary differs",
        "output_coverage_summary",
    )
    require_typed(saved["summary"], summary, "summary")
    require_binding(saved.get("increments") == (counts if counters else None), "Increment counts differ", "increments")
    if plan["split"]:
        split = _json(root, "split.json")
        expected_split = {
            "schema": "timeseries-temporal-split-v1",
            "original_sha256": plan["source"]["sha256"],
            "derived_sha256": saved["derived_sha256"],
            "plan_sha256": plan["sha256"],
            "original_plan_sha256": plan["request"]["split_plan"]["sha256"],
            "split": plan["split"],
        }
        require_binding(
            split == expected_split and inherited == split["split"]["rows"], "Derived split differs", "derived_split"
        )
        require_typed(split, expected_split, "split", "split.json")
    else:
        require_binding(not (root / "split.json").exists(), "Unexpected split on unsplit data", "unexpected_split")
    semantics = prepare_feature_semantics(
        None, roles["feature_cols"], saved["derived_sha256"], unit_state=plan["feature_semantics"]
    )
    if semantics and counters:
        semantics["feature_columns"] = result_roles["feature_cols"]
        semantics["units"].update({name + SUFFIX: semantics["units"][name] for name in counters})
    if semantics:
        units = _json(root, "feature-semantics.json")
        require_binding(units == semantics, "Derived unit lineage differs", "unit_lineage")
        require_typed(units, semantics, "units", "feature-semantics.json")
    require_binding(
        saved["split_status"] == ("inherited" if plan["split"] else "unsplit"), "Split status differs", "split_status"
    )
    return dict(
        status="success",
        result_status=saved["status"],
        result=str(root),
        data=str(root / "data.csv"),
        report=str(root / "report.md"),
        verification="source_semantics_and_direct_arithmetic",
        summary=summary,
        roles=result_roles,
        split=plan["split"],
        feature_semantics=semantics,
        derived_sha256=saved["derived_sha256"],
        plan_sha256=plan["sha256"],
        split_status=saved["split_status"],
        limitations=LIMITATIONS,
        **identity,
    )
