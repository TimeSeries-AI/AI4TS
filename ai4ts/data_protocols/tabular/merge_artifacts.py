"""Supervised merge production and independent snapshot/value verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ...refusals import digests, mapping, refusal, require_binding, require_record, require_typed, sequence, text
from ..contracts.limits import REDUCE_TRANSFORM, enforce_limit
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import producer_provenance, verified_result_identity
from ..preparation.registry import file_sha256
from ..temporal.artifact_files import _json, _read, _require
from ..temporal.artifacts import LIMITATIONS, write_json
from ..temporal.sources import iso
from .merge import LIMITS, MERGE_RESULT_VERSIONS, MERGE_SEMANTICS, RESULT_SCHEMA, validate_merge_plan
from .merge_sources import _inputs, safe_path

MERGE_LIMITATIONS = [
    "Exact physical-time keys do not establish simultaneous availability, common sampling, IID or model readiness.",
    "No input evaluation split, fitted scaler, model, threshold or window state is inherited.",
    "Missing values remain missing; unmatched, original-empty and derived-parent gaps have distinct lineage.",
    "unknown is an explicit unknown unit, not an inferred unit or a conversion.",
]


def _reference_count(cell):
    return (
        1
        + len(cell.get("source_rows", cell.get("contributors", [])))
        + sum(1 + len(ancestor["evidence"].get("source_rows", [])) for ancestor in cell.get("ancestor_cells", []))
    )


def _missing_reason(cell):
    reason = cell.get("unknown_reason")
    ancestors = {entry["evidence"].get("unknown_reason") for entry in cell.get("ancestor_cells", [])}
    if reason in ("original-missing", "all-missing") and len(ancestors) == 1:
        ancestor = next(iter(ancestors))
        if ancestor in ("absent-measurement", "recorded-missing"):
            return ancestor
    return reason


def _parent_rows(items):
    rows = {}
    references = 0
    for item in items:
        derived = item["derived"]
        if not derived:
            continue
        root = safe_path(derived["reference"]["path"])
        parent_plan = _json(root, "plan.json")
        ancestor = parent_plan.get("reshape_result")
        ancestor_rows = []
        if ancestor:
            with _read(safe_path(ancestor["path"]), "lineage.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    ancestor_rows.append({f: row["cells"][f] for f in item["roles"]["feature_cols"]})
        values = []
        with _read(root, "lineage.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                value = json.loads(line)
                if value["row"] != len(values):
                    raise refusal(
                        ValueError("Parent lineage row order differs"),
                        "ANALYSIS_BINDING_MISMATCH",
                        variant="restore",
                        details={"check": "lineage_position_time"},
                    )
                values.append(value)
                for feature in item["roles"]["feature_cols"]:
                    cell = value["cells"][feature]
                    if ancestor and value["source_rows"]:
                        cell["ancestor_cells"] = [
                            {
                                "reference": ancestor,
                                "row": row,
                                "feature": feature,
                                "evidence": ancestor_rows[row][feature],
                            }
                            for row in value["source_rows"]
                        ]
                    references += _reference_count(cell)
                enforce_limit(
                    references,
                    LIMITS["contribution_references"],
                    "Parent cell contributions",
                    "references",
                    REDUCE_TRANSFORM,
                    budget="contribution_references",
                    bound=True,
                )
        if len(values) != len(item["frame"]):
            raise refusal(
                ValueError("Parent lineage shape differs"),
                "ANALYSIS_BINDING_MISMATCH",
                variant="restore",
                details={"check": "shape"},
            )
        rows[item["source_id"]] = values
    return rows


def _produce(_source, plan, root):
    validate_merge_plan(plan)
    snapshots = {}
    for source in plan["request"]["sources"]:
        folder = root / "sources" / source["source_id"]
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "source.csv"
        shutil.copyfile(source["path"], path)
        snapshots[source["source_id"]] = path
    validate_merge_plan(plan, snapshots=snapshots)
    write_json(root / "plan.json", plan)
    items = _inputs(plan["request"]["sources"], snapshots)
    by_id = {s["source_id"]: s for s in items}
    parent_rows = _parent_rows(items)
    count = 0
    with (
        (root / "data.csv").open("x", encoding="utf-8", newline="") as output,
        (root / "lineage.jsonl").open("x", encoding="utf-8") as lineage,
    ):
        writer = csv.DictWriter(output, fieldnames=plan["columns"])
        writer.writeheader()
        for number, row in enumerate(plan["rows"]):
            record = {c: "" for c in plan["columns"]}
            if plan["roles"]["sample_id_col"]:
                record[plan["roles"]["sample_id_col"]] = row["entity"]
            record[plan["roles"]["timestamp_col"]] = iso(row["time_ns"])
            primary = by_id[plan["primary"]]
            main_row = row["source_rows"][plan["primary"]]
            if main_row is not None:
                record.update({c: primary["frame"].at[main_row, c] for c in plan["retained"]})
            trace = {
                "row": number,
                "entity": row["entity"],
                "time": iso(row["time_ns"]),
                "cells": {},
                "metadata_unknown": list(plan["retained"]) if main_row is None else [],
            }
            for feature, sid in plan["feature_sources"].items():
                item = by_id[sid]
                source_row = row["source_rows"][sid]
                value = item["frame"].at[source_row, feature] if source_row is not None else np.nan
                cell = {
                    "source_id": sid,
                    "source_row": source_row,
                    "original_time": (
                        str(item["frame"].at[source_row, item["roles"]["timestamp_col"]])
                        if source_row is not None
                        else None
                    ),
                    "status": (
                        "unmatched-source"
                        if source_row is None
                        else "observed"
                        if np.isfinite(value)
                        else "original-missing"
                    ),
                }
                if source_row is not None and sid in parent_rows:
                    evidence = parent_rows[sid][source_row]["cells"][feature]
                    cell["parent"] = {
                        "reference": item["derived"]["reference"],
                        "row": source_row,
                        "feature": feature,
                        "evidence": evidence,
                    }
                    if _missing_reason(evidence):
                        cell["status"] = "parent-" + _missing_reason(evidence)
                    count += _reference_count(evidence)
                else:
                    count += source_row is not None
                enforce_limit(
                    count,
                    LIMITS["contribution_references"],
                    "Merge cell contributions",
                    "references",
                    REDUCE_TRANSFORM,
                    budget="contribution_references",
                )
                record[feature] = format(float(value), ".17g") if np.isfinite(value) else ""
                trace["cells"][feature] = cell
            writer.writerow(record)
            lineage.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
    enforce_limit(
        (root / "data.csv").stat().st_size,
        LIMITS["output_bytes"],
        "Merge output",
        "bytes",
        REDUCE_TRANSFORM,
        budget="output_bytes",
    )
    digest = file_sha256(root / "data.csv")
    semantics = prepare_feature_semantics(None, plan["roles"]["feature_cols"], digest, plan["feature_semantics"])
    write_json(root / "feature-semantics.json", semantics)
    disposition = {}
    for item in items:
        included = {
            r["source_rows"][item["source_id"]]: n
            for n, r in enumerate(plan["rows"])
            if r["source_rows"][item["source_id"]] is not None
        }
        disposition[item["source_id"]] = [
            {
                "source_row": i,
                "output_row": included.get(i),
                "status": "included" if i in included else "excluded-auxiliary-key",
            }
            for i in range(len(item["frame"]))
        ]
    write_json(root / "row-disposition.json", disposition)
    write_json(root / "match-summary.json", plan["preview"])
    with (root / "report.md").open("x", encoding="utf-8") as report:
        report.write(
            "# Exact multi-source merge\n\n"
            + json.dumps(plan["preview"], ensure_ascii=False, indent=2)
            + "\n\n"
            + "\n".join(MERGE_LIMITATIONS + LIMITATIONS)
            + "\n"
        )
    write_json(
        root / "execution.json",
        {
            "status": "success",
            "merge_runs": 1,
            "model_fit": 0,
            "model_predict": 0,
            "statistical_estimation": 0,
            "replay": 0,
            "provider": 0,
        },
    )
    identity = {"semantic_version": MERGE_SEMANTICS, "producer": producer_provenance()}
    write_json(
        root / "pending-result.json",
        dict(
            schema=RESULT_SCHEMA,
            status="success",
            derived_sha256=digest,
            plan_sha256=plan["sha256"],
            sources=plan["sources"],
            roles=plan["roles"],
            split_status="unsplit",
            limitations=MERGE_LIMITATIONS,
            **identity,
        ),
    )
    return dict(status="success", result=str(root), data=str(root / "data.csv"), **identity)


def _verify(root):
    root = safe_path(root)
    saved = _json(root, "result.json")
    _require(
        saved.get("schema") == RESULT_SCHEMA and saved.get("status") == "success",
        "Incomplete/unsupported merge result",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "schema", "check": "schema_status"},
    )
    fields = {"files": digests, "derived_sha256": text, "plan_sha256": text, "sources": sequence, "roles": mapping}
    require_record(saved, {**fields, "split_status": text})
    required = {
        "plan.json",
        "data.csv",
        "lineage.jsonl",
        "row-disposition.json",
        "match-summary.json",
        "feature-semantics.json",
        "execution.json",
        "report.md",
        "supervisor.json",
        "worker.stdout.log",
        "worker.stderr.log",
    }
    _require(
        required.issubset(saved["files"]),
        "Incomplete merge inventory",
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
                details={"check": "merge_artifact"},
            )
    plan = _json(root, "plan.json")
    snapshots = {s["source_id"]: _read(root, "sources/" + s["source_id"] + "/source.csv") for s in plan["sources"]}
    require_binding(
        all("sources/" + sid + "/source.csv" in saved["files"] for sid in snapshots),
        "Unbound snapshot",
        "source_mapping",
    )
    validate_merge_plan(plan, snapshots=snapshots, verify=True)
    identity = verified_result_identity(saved, plan, MERGE_RESULT_VERSIONS[0], plan.get("implementation"))
    items = _inputs(plan["request"]["sources"], snapshots)
    parents = _parent_rows(items)
    by_id = {s["source_id"]: s for s in items}
    main = by_id[plan["primary"]]
    keys = set(main["index"])
    if plan["request"]["join"] == "outer":
        keys |= {key for s in items for key in s["index"]}
    entities = list(
        dict.fromkeys(entity for s in [main, *(s for s in items if s is not main)] for entity, _ in s["index"])
    )
    order = {entity: i for i, entity in enumerate(entities)}
    keys = sorted(keys, key=lambda key: (order[key[0]], key[1]))
    data_path = _read(root, "data.csv")
    enforce_limit(
        data_path.stat().st_size,
        LIMITS["output_bytes"],
        "Merged CSV",
        "bytes",
        REDUCE_TRANSFORM,
        budget="output_bytes",
        bound=True,
    )
    data = pd.read_csv(data_path, dtype=str, keep_default_na=False)
    require_binding(
        list(data.columns) == plan["columns"] and len(data) == len(keys), "Merged shape/order differs", "shape"
    )
    digest = file_sha256(data_path)
    require_binding(
        digest == saved["derived_sha256"]
        and saved["plan_sha256"] == plan["sha256"]
        and saved["sources"] == plan["sources"]
        and saved["roles"] == plan["roles"]
        and saved["split_status"] == "unsplit",
        "Merge result identity differs",
        "identity_roles",
    )
    require_typed(saved["sources"], plan["sources"], "sources")
    require_typed(saved["roles"], plan["roles"], "roles")
    disposition = {s["source_id"]: [] for s in items}
    destinations = {key: i for i, key in enumerate(keys)}
    for s in items:
        reverse = {row: destinations.get(key) for key, row in s["index"].items()}
        disposition[s["source_id"]] = [
            {
                "source_row": i,
                "output_row": reverse[i],
                "status": "included" if reverse[i] is not None else "excluded-auxiliary-key",
            }
            for i in range(len(s["frame"]))
        ]
    recorded = _json(root, "row-disposition.json")
    require_binding(recorded == disposition, "Source row disposition differs", "source_mapping")
    require_typed(recorded, disposition, "disposition", "row-disposition.json")
    matched = _json(root, "match-summary.json")
    require_binding(matched == plan["preview"], "Match/support summary differs", "summary")
    require_typed(matched, plan["preview"], "summary", "match-summary.json")
    with _read(root, "lineage.jsonl").open(encoding="utf-8") as stream:
        for number, key in enumerate(keys):
            entity, time = key
            trace = json.loads(next(stream))
            actual = data.iloc[number]
            require_binding(
                trace["row"] == number and trace["entity"] == entity and trace["time"] == iso(time),
                "Lineage key differs",
                "lineage_position_time",
            )
            require_typed(trace["row"], number, "row", "lineage.jsonl")
            require_binding(
                actual[plan["roles"]["timestamp_col"]] == iso(time),
                "Output physical time differs",
                "lineage_position_time",
            )
            if plan["roles"]["sample_id_col"]:
                require_binding(
                    actual[plan["roles"]["sample_id_col"]] == entity, "Output entity differs", "entity_string"
                )
            row = main["index"].get(key)
            require_binding(
                trace["metadata_unknown"] == (list(plan["retained"]) if row is None else []),
                "Metadata unknown facts differ",
                "metadata_unknown",
            )
            for column in plan["retained"]:
                require_binding(
                    actual[column] == (str(main["frame"].at[row, column]) if row is not None else ""),
                    "Metadata/label differs",
                    "metadata",
                )
            require_binding(
                set(trace["cells"]) == set(plan["feature_sources"]),
                "Lineage feature coverage differs",
                "feature_support",
            )
            for feature, sid in plan["feature_sources"].items():
                source = by_id[sid]
                position = source["index"].get(key)
                value = source["frame"].at[position, feature] if position is not None else np.nan
                finite = np.isfinite(value)
                require_binding(
                    actual[feature] == ""
                    if not finite
                    else actual[feature] != "" and float(actual[feature]) == float(value),
                    "Merged cell differs from source snapshot",
                    "copied_value",
                )
                expected = {
                    "source_id": sid,
                    "source_row": position,
                    "original_time": (
                        str(source["frame"].at[position, source["roles"]["timestamp_col"]])
                        if position is not None
                        else None
                    ),
                    "status": "unmatched-source" if position is None else "observed" if finite else "original-missing",
                }
                if position is not None and sid in parents:
                    evidence = parents[sid][position]["cells"][feature]
                    expected["parent"] = {
                        "reference": source["derived"]["reference"],
                        "row": position,
                        "feature": feature,
                        "evidence": evidence,
                    }
                    if _missing_reason(evidence):
                        expected["status"] = "parent-" + _missing_reason(evidence)
                require_binding(trace["cells"][feature] == expected, "Cell provenance differs", "source_mapping")
                require_typed(trace["cells"][feature], expected, "cells", "lineage.jsonl")
        require_binding(next(stream, None) is None, "Extra lineage rows", "coverage")
    semantics = prepare_feature_semantics(None, plan["roles"]["feature_cols"], digest, plan["feature_semantics"])
    units = _json(root, "feature-semantics.json")
    require_binding(units == semantics, "Derived units differ", "unit_lineage")
    require_typed(units, semantics, "units", "feature-semantics.json")
    execution = _json(root, "execution.json")
    expected_execution = {
        "status": "success",
        "merge_runs": 1,
        "model_fit": 0,
        "model_predict": 0,
        "statistical_estimation": 0,
        "replay": 0,
        "provider": 0,
    }
    require_binding(
        execution == expected_execution,
        "Unexpected execution facts",
        "execution_accounting",
    )
    require_typed(execution, expected_execution, "execution", "execution.json")
    return dict(
        status="success",
        derived_sha256=digest,
        roles=plan["roles"],
        feature_semantics=semantics,
        split=None,
        split_status="unsplit",
        plan_sha256=saved["plan_sha256"],
        result=str(root),
        limitations=MERGE_LIMITATIONS,
        **identity,
    )


def _work(request):
    from ..temporal import artifacts as temporal_artifacts

    previous = temporal_artifacts._IN_WORKER
    temporal_artifacts._IN_WORKER = True
    try:
        if request["operation"] == "run":
            return _produce(None, request["plan"], Path(request["output"]))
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
        temporal_artifacts._IN_WORKER = previous
