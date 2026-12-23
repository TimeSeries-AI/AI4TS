"""Bounded temporal workers and independent saved-data verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ...refusals import refusal
from ..contracts.entries import PlanNotReady, entry, verifier_entry
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import producer_provenance
from ..preparation.registry import file_sha256
from .artifact_files import LIMITATIONS as LIMITATIONS
from .artifact_files import _json as _json
from .artifact_files import _read as _read
from .artifact_files import _require as _require
from .increments import SUFFIX, counter_increments
from .plans import RESULT_SCHEMA, TEMPORAL_SEMANTICS, validate_temporal_plan
from .sources import _role, _source, iso
from .verification import _verify_data as _verify_data

_IN_WORKER = False


_VERIFY_STACK = set()


def write_json(path, value):
    """Create one finite JSON file without overwriting existing evidence."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _rows(plan):
    mode = plan["request"]["mode"]
    step, anchor, times = plan["frequency_ns"], plan["origin_ns"], plan["times_ns"]
    number = 0
    for group in plan["groups"]:
        members = {}
        for row in group["retained"]:
            point = times[row] if mode != "aggregate" else anchor + (times[row] - anchor) // step * step
            members.setdefault(point, []).append(row)
        points = (
            [times[i] for i in group["retained"]]
            if mode == "normalize"
            else range(group["first"], group["last"] + 1, step)
        )
        for point in points:
            label = point + step if mode == "aggregate" else point
            yield number, group, point, label, members.get(point, [])
            number += 1


def _increments(plan, source):
    """Each counter's increment cell by output row number, and its counts, as the plan's mode places the rows."""
    counters = plan["request"].get("increments") or []
    by_entity = {}
    for number, group, _, _, rows in _rows(plan):
        by_entity.setdefault(group["entity"], []).append((number, rows))
    cells, counts = {}, []
    for name in counters:
        found = {"column": name, "resets": 0, "corrections": 0, "missing_increments": 0}
        for positions in by_entity.values():
            values, tally = counter_increments(
                [rows for _, rows in positions], source[name], (plan["request"]["counter_resets"] or {}).get(name)
            )
            for (number, _), cell in zip(positions, values, strict=True):
                cells[number, name] = cell
            for key, value in tally.items():
                found[key] += value
        counts.append(found)
    return counters, cells, counts


def _produce(source_path, plan, root):
    validate_temporal_plan(plan, source_path)
    shutil.copyfile(source_path, root / "source.csv")
    validate_temporal_plan(plan, root / "source.csv")
    write_json(root / "plan.json", plan)
    from ..profiling.analysis_source import plan_readings

    source, roles, _, _ = _source(
        root / "source.csv", plan["roles"], plan["request"]["timezone"], readings=plan_readings(plan)
    )
    features, mode = roles["feature_cols"], plan["request"]["mode"]
    counters, increments, counts = _increments(plan, source)
    summary = {
        "output_missing": 0,
        "empty_buckets": 0,
        "all_missing_cells": 0,
        "original_missing_cells": 0,
        "last_missing_cells": 0,
        "grid_added_cells": 0,
    }
    with (
        (root / "data.csv").open("x", encoding="utf-8", newline="") as output,
        (root / "lineage.jsonl").open("x", encoding="utf-8") as lineage,
    ):
        writer = csv.DictWriter(output, fieldnames=plan["columns"])
        writer.writeheader()
        for number, group, start, label, rows in _rows(plan):
            record = {column: "" for column in plan["columns"]}
            if rows and mode != "aggregate":
                record.update({column: source.at[rows[0], column] for column in plan["metadata"]})
            else:
                record.update(group["constants"])
            if roles["sample_id_col"]:
                record[roles["sample_id_col"]] = group["entity"]
            record[roles["timestamp_col"]] = iso(label)
            item = {
                "row": number,
                "entity": group["entity"],
                "time": iso(label),
                "source_rows": rows,
                "cells": {},
                "split": _role(start, group["boundary"]) if group["boundary"] else None,
                "metadata_unknown": [c for c in plan["metadata"] if not rows and c not in group["constants"]],
            }
            if mode == "aggregate":
                item.update(
                    interval_start=iso(start),
                    interval_end=iso(label),
                    extends_before_observations=start < group["original_first"],
                    extends_after_observations=label > group["original_last"],
                )
                summary["empty_buckets"] += not bool(rows)
            for feature in features:
                finite = [row for row in rows if np.isfinite(source.at[row, feature])]
                method = plan["request"]["reducers"][feature] if mode == "aggregate" else "copy"
                selected = rows[-1] if rows and method == "last" else rows[0] if rows and method == "copy" else None
                if selected is not None:
                    value = float(source.at[selected, feature])
                    contributors = [selected] if np.isfinite(value) else []
                elif finite:
                    values = source.loc[finite, feature].to_numpy()
                    total = math.fsum(float(value) for value in values)
                    value = total / len(values) if method == "mean" else total
                    contributors = finite
                else:
                    value, contributors = np.nan, []
                if np.isinf(value):
                    raise ValueError("Aggregation overflowed finite numerical output")
                reason = None
                if np.isnan(value):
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
                    counter = {
                        "grid-added": "grid_added_cells",
                        "original-missing": "original_missing_cells",
                        "all-missing": "all_missing_cells",
                        "last-missing": "last_missing_cells",
                    }.get(reason)
                    if counter:
                        summary[counter] += 1
                record[feature] = "" if np.isnan(value) else format(value, ".17g")
                item["cells"][feature] = {
                    "method": method,
                    "record_count": len(rows),
                    "finite_count": len(finite),
                    "contributors": contributors,
                    "selected_row": selected,
                    "unknown_reason": reason,
                }
            for name in counters:
                value, contributors, reason = increments[number, name]
                record[name + SUFFIX] = "" if reason else format(value, ".17g")
                item["cells"][name + SUFFIX] = {
                    "method": "increment",
                    "contributors": contributors,
                    "unknown_reason": reason,
                }
            writer.writerow(record)
            lineage.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    derived_sha = file_sha256(root / "data.csv")
    split_record = None
    if plan["split"]:
        split_record = {
            "schema": "timeseries-temporal-split-v1",
            "original_sha256": plan["source"]["sha256"],
            "derived_sha256": derived_sha,
            "plan_sha256": plan["sha256"],
            "original_plan_sha256": plan["request"]["split_plan"]["sha256"],
            "split": plan["split"],
        }
        write_json(root / "split.json", split_record)
    semantics = prepare_feature_semantics(None, features, derived_sha, unit_state=plan["feature_semantics"])
    if semantics and counters:
        # An increment has the unit of its level.
        semantics["feature_columns"] = features + [name + SUFFIX for name in counters]
        semantics["units"].update({name + SUFFIX: semantics["units"][name] for name in counters})
    if semantics:
        write_json(root / "feature-semantics.json", semantics)
    report = [
        "# Temporal preprocessing",
        "",
        f"Mode: {mode}",
        f"Source rows: {plan['source']['rows']}",
        f"Output rows: {plan['preview']['output_rows']}",
        f"Preview: {json.dumps(plan['preview'])}",
        f"Missingness: {json.dumps(summary)}",
        f"Timezone: {plan['request']['timezone'] or 'source offsets'}",
        f"Frequency: {plan['request']['frequency']}; origin: {iso(plan['origin_ns'])}",
        f"Reducers: {json.dumps(plan['request']['reducers'])}",
        *([f"Increments: {json.dumps(counts)}"] if counters else []),
        "",
        *LIMITATIONS,
    ]
    with (root / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
    write_json(
        root / "execution.json",
        {
            "status": "success",
            "temporal_runs": 1,
            "model_fit": 0,
            "model_predict": 0,
            "statistical_estimation": 0,
            "replay": 0,
            "provider": 0,
        },
    )
    files = {p.name: file_sha256(p) for p in root.iterdir() if p.is_file()}
    result = {
        "schema": RESULT_SCHEMA,
        "status": "success",
        "source_sha256": plan["source"]["sha256"],
        "derived_sha256": derived_sha,
        "plan_sha256": plan["sha256"],
        "semantic_version": TEMPORAL_SEMANTICS,
        "producer": producer_provenance(),
        "files": files,
        "summary": summary,
        "roles": dict(roles, feature_cols=features + [name + SUFFIX for name in counters]) if counters else roles,
        "split_status": "inherited" if split_record else "unsplit",
        "limitations": LIMITATIONS,
    }
    if counters:
        result["increments"] = counts
    for parent in ("temporal_result", "reshape_result", "merge_result"):
        if plan.get(parent):
            result[parent] = plan[parent]
    write_json(root / "pending-result.json", result)
    return {
        "status": "success",
        "result": str(root),
        "data": str(root / "data.csv"),
        "report": str(root / "report.md"),
        "summary": summary,
        "split_status": result["split_status"],
        "semantic_version": result["semantic_version"],
        "producer": result["producer"],
    }


def _verify(root):
    key = str(root.resolve())
    if key in _VERIFY_STACK:
        raise refusal(
            ValueError("Cyclic temporal source references"),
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
    previous = _IN_WORKER
    _IN_WORKER = True
    try:
        if request["operation"] == "run":
            return _produce(Path(request["source"]), request["plan"], Path(request["output"]))
        return _verify(Path(request["source"]))
    except Exception as error:  # noqa: BLE001 - report worker and publication failures as a failed result
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        if request["operation"] == "inspect":
            result.update(verifier_entry(error))
        elif getattr(error, "reason", None):
            result.update(entry(error))
        return result
    finally:
        _IN_WORKER = previous


def valid_timeout(timeout, operation):
    """Use the same resource predicate at invocation and library boundaries."""
    maximum = 60 if operation == "run" else 30
    return math.isfinite(timeout) and 0 < timeout <= maximum


def timeout_refusal(message, seconds, limit, *, variant="rerun"):
    """A worker stopped at its time limit (LIMIT seconds) after SECONDS: never retried, never a result."""
    details = {"limit_seconds": float(limit)}
    if isinstance(seconds, float) and math.isfinite(seconds):
        details["seconds"] = seconds
    return refusal(
        TimeoutError(message),
        "WORKER_TIME_LIMIT_EXCEEDED",
        variant=variant,
        message="The worker was stopped at its time limit; nothing was retried.",
        details=details,
    )


def supervise(operation, source, plan, output, timeout, *, kind="temporal"):
    """Run one owned worker; read-only verification creates no result files."""
    maximum = 60 if operation == "run" else 30
    if kind not in ("temporal", "reshape", "merge"):
        raise ValueError("Unsupported preparation worker")
    if not valid_timeout(timeout, operation):
        details = {"parameter": "timeout", "minimum": 0, "maximum": maximum}
        if math.isfinite(timeout):
            details["actual"] = float(timeout)
        else:
            details["actual_type"] = "nonfinite"
        raise refusal(
            ValueError(f"Budget must be in (0,{maximum}] seconds"),
            "RESOURCE_DECLARATION_INVALID",
            variant="correct_timeout",
            details=details,
        )
    root = None
    if operation == "run":
        if kind == "temporal" and not any(
            plan.get(key) for key in ("temporal_result", "reshape_result", "merge_result")
        ):
            validate_temporal_plan(plan, source)
        elif plan.get("schema") != f"timeseries-{kind}-plan-v1":
            raise refusal(
                ValueError("A ready supported preparation plan is required"),
                "PLAN_KIND_MISMATCH",
                variant="matching",
                message="The supplied plan does not describe the requested operation or a supported plan kind.",
                details={"expected_kind": "preparation"},
            )
        elif plan.get("status") != "ready":
            raise PlanNotReady(plan, kind)
        root = Path(output).absolute()
        if root.exists() or root.is_symlink():
            raise refusal(
                FileExistsError("Output exists; choose a new directory"),
                "OUTPUT_OCCUPIED",
                variant="rerun",
                message="The requested output destination already exists.",
                details={"output_kind": "preparation"},
            )
        root.mkdir(parents=True, exist_ok=False)
    request = {
        "operation": operation,
        "source": str(Path(source).absolute()),
        "plan": plan,
        "output": str(root) if root else None,
    }
    worker_module = "temporal.artifacts" if kind == "temporal" else f"tabular.{kind}_artifacts"
    code = (
        "import contextlib,json,sys\nwith contextlib.redirect_stdout(sys.stderr):\n"
        f" from ai4ts.data_protocols.{worker_module} import _work\n"
        " result=_work(json.load(sys.stdin))\nprint(json.dumps(result,allow_nan=False))\n"
    )
    start = time.monotonic()
    stdout = stderr = ""
    try:
        process = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            input=json.dumps(request, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=timeout,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        stdout, stderr = process.stdout, process.stderr
        if process.returncode:
            # Name the worker's own failure: an empty stdout would otherwise surface as a JSON decode error.
            last = (stderr.strip().splitlines() or [""])[-1][:300]
            raise ValueError(
                f"{kind.capitalize()} worker failed (exit {process.returncode}); see worker.stderr.log: {last}"
            )
        result = json.loads(stdout)
    except subprocess.TimeoutExpired as error:
        stdout = (
            (error.stdout or b"").decode(errors="replace") if isinstance(error.stdout, bytes) else error.stdout or ""
        )
        stderr = (
            (error.stderr or b"").decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr or ""
        )
        result = {
            "status": "failed",
            "error": f"{kind.capitalize()} worker timed out; no automatic retry",
            "timed_out": True,
        }
    except Exception as error:  # noqa: BLE001 - report worker and publication failures as a failed result
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    elapsed = time.monotonic() - start
    if operation == "inspect" and result["status"] == "failed" and not result.get("diagnostics"):
        failure = (
            timeout_refusal(result["error"], elapsed, timeout, variant="check") if result.get("timed_out") else None
        )
        result.update(verifier_entry(failure or RuntimeError(result["error"])))
    result["worker_seconds"] = elapsed
    if root:
        try:
            with (root / "worker.stdout.log").open("x", encoding="utf-8") as stream:
                stream.write(stdout)
            with (root / "worker.stderr.log").open("x", encoding="utf-8") as stream:
                stream.write(stderr)
            write_json(
                root / "supervisor.json",
                {
                    "status": result["status"],
                    "wall_seconds": result["worker_seconds"],
                    "timeout_seconds": timeout,
                    "timed_out": result.get("timed_out", False),
                },
            )
            if result["status"] == "success":
                completed = _json(root, "pending-result.json")
                inventory = root.rglob("*") if kind == "merge" else root.iterdir()
                completed["files"] = {
                    str(p.relative_to(root)): file_sha256(_read(root, str(p.relative_to(root))))
                    for p in inventory
                    if p.is_file() and p.name != "pending-result.json"
                }
                write_json(root / "result.json", completed)
                (root / "pending-result.json").unlink()
        except Exception as error:  # noqa: BLE001 - report worker and publication failures as a failed result
            result.update(status="failed", error=f"Result publication failed: {type(error).__name__}: {error}")
        if result["status"] != "success":
            if (root / "result.json").exists():
                (root / "result.json").rename(root / "incomplete-result.json")
            try:
                write_json(root / "failure.json", result)
            except OSError:
                pass
            result["partial_evidence"] = str(root)
    return result
