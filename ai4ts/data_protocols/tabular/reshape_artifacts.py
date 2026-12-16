"""Long-to-wide production and independent cell/source verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import pandas as pd

from ...refusals import digests, mapping, refusal, require_binding, require_record, require_typed, text
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import producer_provenance, verified_result_identity
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256
from ..temporal.artifact_files import _json, _read, _require
from ..temporal.artifacts import write_json
from ..temporal.sources import iso
from .reshape import RESHAPE_RESULT_VERSIONS, RESHAPE_SEMANTICS, RESULT_SCHEMA, validate_reshape_plan
from .reshape_source import _read_long, cell_value

_IN_WORKER = False


_VERIFY_STACK = set()


LIMITATIONS = [
    "Long-to-wide preparation does not align nearby clocks, add a grid, impute or aggregate readings.",
    "Absent measurement records and recorded missing readings both remain NaN with different source reasons.",
    "The result is unsplit; no old evaluation, fitted scaler, model or threshold is inherited.",
    "Reshaping does not establish IID, distribution stability, model applicability or production qualification.",
]


def _produce(source_path, plan, root):
    validate_reshape_plan(plan, source_path)
    shutil.copyfile(source_path, root / "source.csv")
    validate_reshape_plan(plan, root / "source.csv")
    write_json(root / "plan.json", plan)
    source, roles, _, _ = _read_long(
        root / "source.csv", plan["roles"], plan["request"]["timezone"], plan["request"].get("timestamp_rule")
    )
    rule = (plan["request"].get("readings") or {}).get(roles["value_col"])
    variables = plan["request"]["variables"]
    retained = []
    with (
        (root / "data.csv").open("x", encoding="utf-8", newline="") as stream,
        (root / "lineage.jsonl").open("x", encoding="utf-8") as lineage,
    ):
        writer = csv.DictWriter(stream, fieldnames=plan["columns"])
        writer.writeheader()
        for number, row in enumerate(plan["rows"]):
            record = dict(row["metadata"])
            if roles["sample_id_col"]:
                record[roles["sample_id_col"]] = row["entity"]
            record[roles["timestamp_col"]] = iso(row["time_ns"])
            item = {"row": number, "entity": row["entity"], "time": iso(row["time_ns"]), "cells": {}}
            for variable in variables:
                cell = row["measurements"].get(variable, {"source_rows": [], "selected_row": None})
                chosen = cell["selected_row"]
                raw = source.at[chosen, roles["value_col"]] if chosen is not None else ""
                value = cell_value(raw, rule, roles["value_col"])
                finite = math.isfinite(value)
                record[variable] = format(value, ".17g") if finite else ""
                item["cells"][variable] = {
                    "source_rows": cell["source_rows"],
                    "selected_row": chosen,
                    "finite_count": int(finite),
                    "unknown_reason": (
                        None if finite else "recorded-missing" if chosen is not None else "absent-measurement"
                    ),
                }
                if chosen is not None:
                    retained.append(chosen)
            writer.writerow(record)
            lineage.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(
        root / "row-disposition.json",
        {"retained": sorted(retained), "discarded": plan["discarded"], "excluded": plan["excluded"]},
    )
    derived_sha = file_sha256(root / "data.csv")
    semantics = prepare_feature_semantics(None, variables, derived_sha, unit_state=plan["feature_semantics"])
    if semantics:
        write_json(root / "feature-semantics.json", semantics)
    summary = dict(
        plan["preview"], output_missing=plan["preview"]["absent_measurements"] + plan["preview"]["recorded_missing"]
    )
    with (root / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# Long-to-wide preparation\n\n"
            + json.dumps(summary, ensure_ascii=False, indent=2)
            + "\n\n"
            + "\n".join(LIMITATIONS)
            + "\n"
        )
    write_json(
        root / "execution.json",
        {
            "status": "success",
            "reshape_runs": 1,
            "model_fit": 0,
            "model_predict": 0,
            "statistical_estimation": 0,
            "scaler_fit": 0,
            "replay": 0,
            "provider": 0,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "status": "success",
        "source_sha256": plan["source"]["sha256"],
        "derived_sha256": derived_sha,
        "plan_sha256": plan["sha256"],
        "semantic_version": RESHAPE_SEMANTICS,
        "producer": producer_provenance(),
        "roles": plan["wide_roles"],
        "summary": summary,
        "split_status": "unsplit",
        "limitations": LIMITATIONS,
        "files": {p.name: file_sha256(p) for p in root.iterdir() if p.is_file()},
    }
    write_json(root / "pending-result.json", result)
    return {
        "status": "success",
        "result": str(root),
        "data": str(root / "data.csv"),
        "report": str(root / "report.md"),
        "summary": summary,
        "split_status": "unsplit",
        "semantic_version": result["semantic_version"],
        "producer": result["producer"],
    }


def _verify_data(root):
    if root.is_symlink() or not root.is_dir():
        raise refusal(
            ValueError("Invalid reshape result directory"),
            "ANALYSIS_FILE_UNSAFE",
            variant="restore",
            details={"path": ".", "check": "bundle_directory"},
        )
    saved = _json(root, "result.json")
    _require(
        saved.get("schema") == RESULT_SCHEMA and saved.get("status") == "success",
        "Incomplete/unsupported result",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "schema", "check": "schema_status"},
    )
    fields = {"files": digests, "source_sha256": text, "derived_sha256": text, "plan_sha256": text}
    require_record(saved, {**fields, "roles": mapping, "summary": mapping, "split_status": text})
    required = {
        "source.csv",
        "plan.json",
        "data.csv",
        "lineage.jsonl",
        "row-disposition.json",
        "execution.json",
        "report.md",
        "supervisor.json",
        "worker.stdout.log",
        "worker.stderr.log",
    }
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
                details={"check": "reshape_artifact"},
            )
    plan = _json(root, "plan.json")
    validate_reshape_plan(plan, _read(root, "source.csv"), verify=True)
    identity = verified_result_identity(saved, plan, RESHAPE_RESULT_VERSIONS[0], plan.get("implementation"))
    source, roles, _, times = _read_long(
        root / "source.csv", plan["roles"], plan["request"]["timezone"], plan["request"].get("timestamp_rule")
    )
    rule = (plan["request"].get("readings") or {}).get(roles["value_col"])
    inspect_csv(_read(root, "data.csv"))
    data = pd.read_csv(root / "data.csv", dtype=str, keep_default_na=False)
    require_binding(
        list(data.columns) == plan["columns"] and len(data) == plan["preview"]["output_rows"],
        "Derived shape differs",
        "shape",
    )
    require_binding(
        saved["source_sha256"] == file_sha256(root / "source.csv")
        and saved["derived_sha256"] == file_sha256(root / "data.csv")
        and saved["plan_sha256"] == plan["sha256"]
        and saved["roles"] == plan["wide_roles"],
        "Source/roles/plan identity differs",
        "identity_roles",
    )
    require_typed(saved["roles"], plan["wide_roles"], "roles")
    require_binding(
        saved["split_status"] == "unsplit" and not (root / "split.json").exists(),
        "Unexpected evaluation split",
        "unexpected_split",
    )
    _require(
        _json(root, "supervisor.json")["status"] == "success",
        "Supervisor did not complete",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"path": "supervisor.json", "field": "status", "check": "supervisor_status"},
    )
    execution = _json(root, "execution.json")
    expected_execution = {
        "status": "success",
        "reshape_runs": 1,
        "model_fit": 0,
        "model_predict": 0,
        "statistical_estimation": 0,
        "scaler_fit": 0,
        "replay": 0,
        "provider": 0,
    }
    require_binding(execution == expected_execution, "Execution accounting differs", "execution_accounting")
    require_typed(execution, expected_execution, "execution", "execution.json")
    variables, members, entities, excluded = plan["request"]["variables"], {}, {}, []
    chosen_names = set(variables)
    for index in source.index:
        variable = source.at[index, roles["variable_col"]]
        if variable not in chosen_names:
            excluded.append(int(index))
            continue
        entity = source.at[index, roles["sample_id_col"]] if roles["sample_id_col"] else "0"
        entities.setdefault(entity, len(entities))
        members.setdefault((entity, times[index]), {}).setdefault(variable, []).append(int(index))
    keys = sorted(members, key=lambda item: (entities[item[0]], item[1]))
    retained, discarded = [], []
    absent = missing = finite = 0
    with _read(root, "lineage.jsonl").open(encoding="utf-8") as stream:
        number = 0
        for number, line in enumerate(stream, start=1):
            require_binding(number <= len(keys), "Extra lineage row", "coverage")
            index = number - 1
            entity, instant = keys[index]
            item = json.loads(line)
            require_binding(
                item["row"] == index and item["entity"] == entity and item["time"] == iso(instant),
                "Lineage key/order differs",
                "lineage_position_time",
            )
            require_typed(item["row"], index, "row", "lineage.jsonl")
            require_binding(
                data.at[index, roles["timestamp_col"]] == iso(instant),
                "Derived physical time differs",
                "lineage_position_time",
            )
            if roles["sample_id_col"]:
                require_binding(
                    data.at[index, roles["sample_id_col"]] == entity, "Entity string differs", "entity_string"
                )
            require_binding(set(item["cells"]) == chosen_names, "Measurement columns differ", "feature_support")
            selected = []
            for variable in variables:
                indexes = members[(entity, instant)].get(variable, [])
                chosen = (
                    (indexes[-1] if plan["request"]["duplicate_policy"] == "keep-last" else indexes[0])
                    if indexes
                    else None
                )
                raw = source.at[chosen, roles["value_col"]] if chosen is not None else ""
                expected = cell_value(raw, rule, roles["value_col"])
                actual = float(data.at[index, variable]) if data.at[index, variable] else math.nan
                require_binding(
                    actual == expected or math.isnan(actual) and math.isnan(expected),
                    "Copied measurement differs",
                    "copied_value",
                )
                known = math.isfinite(expected)
                reason = None if known else "recorded-missing" if indexes else "absent-measurement"
                expected_cell = {
                    "source_rows": indexes,
                    "selected_row": chosen,
                    "finite_count": int(known),
                    "unknown_reason": reason,
                }
                require_binding(
                    item["cells"][variable] == expected_cell, "Measurement source/support differs", "source_mapping"
                )
                require_typed(item["cells"][variable], expected_cell, "cells", "lineage.jsonl")
                absent += int(not indexes)
                missing += int(bool(indexes) and not known)
                finite += int(known)
                if chosen is not None:
                    selected.append(chosen)
                    retained.append(chosen)
                    discarded.extend(
                        {"row": i, "retained": chosen, "reason": "unselected-duplicate"} for i in indexes if i != chosen
                    )
            for column in plan["metadata"]:
                labels = {source.at[i, column] for i in selected}
                require_binding(
                    len(labels) == 1 and data.at[index, column] == next(iter(labels)),
                    "Metadata/label differs",
                    "metadata",
                )
        require_binding(number == len(keys), "Incomplete lineage coverage", "coverage")
    expected_disposition = {"retained": sorted(retained), "discarded": discarded, "excluded": excluded}
    # Producer follows source variable appearance; compare duplicate dispositions by original row.
    disposition = _json(root, "row-disposition.json")
    require_record({"disposition": disposition}, {"disposition": mapping}, path="row-disposition.json")
    lists = {key: lambda v: isinstance(v, list) for key in ("retained", "discarded", "excluded")}
    require_record(disposition, lists, path="row-disposition.json")
    require_binding(
        disposition["retained"] == expected_disposition["retained"]
        and disposition["excluded"] == excluded
        and sorted(disposition["discarded"], key=lambda x: x["row"]) == sorted(discarded, key=lambda x: x["row"]),
        "Original row dispositions differ",
        "source_mapping",
    )
    require_typed(disposition["retained"], expected_disposition["retained"], "retained", "row-disposition.json")
    require_typed(disposition["excluded"], excluded, "excluded", "row-disposition.json")
    require_typed(
        sorted(disposition["discarded"], key=lambda x: x["row"]),
        sorted(discarded, key=lambda x: x["row"]),
        "discarded",
        "row-disposition.json",
    )
    summary = dict(
        plan["preview"],
        absent_measurements=absent,
        recorded_missing=missing,
        finite_measurements=finite,
        unselected_duplicates=len(discarded),
        excluded_variable_records=len(excluded),
        output_missing=absent + missing,
    )
    require_binding(saved["summary"] == summary, "Missingness/support summary differs", "summary")
    require_typed(saved["summary"], summary, "summary")
    semantics = prepare_feature_semantics(
        None, variables, saved["derived_sha256"], unit_state=plan["feature_semantics"]
    )
    if semantics:
        units = _json(root, "feature-semantics.json")
        require_binding(units == semantics, "Derived unit lineage differs", "unit_lineage")
        require_typed(units, semantics, "units", "feature-semantics.json")
    else:
        require_binding(not (root / "feature-semantics.json").exists(), "Unexpected unit claim", "unit_lineage")
    return dict(
        status="success",
        result_status=saved["status"],
        result=str(root),
        data=str(root / "data.csv"),
        report=str(root / "report.md"),
        roles=plan["wide_roles"],
        feature_semantics=semantics,
        split=None,
        split_status="unsplit",
        summary=summary,
        derived_sha256=saved["derived_sha256"],
        source_sha256=saved["source_sha256"],
        plan_sha256=plan["sha256"],
        verification="source_keys_and_independent_cell_copy",
        limitations=LIMITATIONS,
        **identity,
    )


def _verify(root):
    key = str(root.resolve())
    if key in _VERIFY_STACK:
        raise refusal(
            ValueError("Cyclic reshape references"),
            "ANALYSIS_FILE_UNSAFE",
            variant="restore",
            details={"path": ".", "check": "cyclic_reference"},
        )
    _VERIFY_STACK.add(key)
    try:
        return _verify_data(root)
    finally:
        _VERIFY_STACK.remove(key)


def _work(request):
    global _IN_WORKER
    before = _IN_WORKER
    _IN_WORKER = True
    try:
        if request["operation"] == "run":
            return _produce(Path(request["source"]), request["plan"], Path(request["output"]))
        return _verify(Path(request["source"]))
    except Exception as error:  # noqa: BLE001 - report worker failures as a failed result
        from ..contracts.entries import entry, verifier_entry

        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        if request["operation"] == "inspect":
            result.update(verifier_entry(error))
        elif getattr(error, "reason", None):
            result.update(entry(error))
        return result
    finally:
        _IN_WORKER = before
