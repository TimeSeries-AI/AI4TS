"""Present data results for tsa-cli/1: compositions, preparation runs, inspections and frame exports.

The facts are collected while the command runs, before the summary is built: the exclusive output this invocation
created, the record it wrote or verified, and the bytes it read. Presentation only shapes them.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path

import click

from .next_steps import offer_step, option_value
from .query_payloads import _columns, _path

COMMANDS = (
    "data compose",
    "data select-entities",
    "data temporal run",
    "data reshape run",
    "data merge run",
    "data inspect",
    "data export-tsfm",
)
RUNS = {"data temporal run": "temporal", "data reshape run": "reshape", "data merge run": "merge"}
SCHEMAS = {
    "timeseries-entity-selection-v1": "selection",
    "timeseries-composition-v1": "compose",
    "timeseries-temporal-result-v1": "temporal",
    "timeseries-reshape-result-v1": "reshape",
    "timeseries-merge-result-v1": "merge",
}
HEX = frozenset("0123456789abcdef")
# Runtime identity, verification method, explanatory prose and the units a result records: display only, never
# result identity; the units stay in the saved bundle.
UNSTABLE = (
    "semantic_version",
    "producer",
    "verification",
    "limitations",
    "worker_seconds",
    "notes",
    "feature_semantics",
)
# The files a failed run's supervisor writes, in the order it writes them.
SUPERVISED = (
    ("worker_log", "worker.stdout.log"),
    ("worker_log", "worker.stderr.log"),
    ("supervisor", "supervisor.json"),
)


def _meta():
    return click.get_current_context().meta


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX


def _count(value):
    return type(value) is int and value >= 0


def same(left, right):
    """Equal as JSON documents: unlike ==, false is not 0 and 1.0 is not 1."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _file(role, path, shown=None, *, access="written", usable=True, content=None, **extra):
    """An artifact row; the digest and size are of the same bytes, read once (CONTENT when already read)."""
    item = {"role": role, "access": access, "path": _path(path if shown is None else shown), **extra}
    try:
        content = Path(path).read_bytes() if content is None else content
    except OSError:
        return dict(item, exists=False, usable=False)
    return dict(item, exists=True, usable=usable, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def claim(output):
    """Note, before the command writes, whether OUTPUT is free: only then are the files found there this run's."""
    from .agent_contract import machine_requested

    if machine_requested():
        _meta()["result_output"] = (output, not os.path.lexists(output))


def _owned():
    output, fresh = _meta().get("result_output", (None, False))
    root = Path(output) if output is not None else None
    return (output, root) if fresh and root is not None and root.is_dir() and not root.is_symlink() else (None, None)


def _invalid(field, check, path="result.json"):
    from ..refusals import refusal

    return refusal(
        ValueError(f"The saved record's {field} is not as its writer records it"),
        "ANALYSIS_RECORD_INVALID",
        variant="restore",
        message="A saved record has a field of the wrong type or value.",
        details={"path": path, "field": field, "check": check},
    )


def _fail(error):
    _meta().setdefault("result_errors", []).append(error)


def _leftovers(root, output, known=()):
    """Every file in an output this invocation created, as left and unusable: none of it is a result."""
    rows, seen = [], set()
    for role, name in known:
        rows.append(_file(role, root / name, Path(output) / name, access="left", usable=False))
        seen.add(name)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        name = path.relative_to(root).as_posix()
        if name not in seen:
            role = "failure" if name == "failure.json" else "incomplete_result"
            rows.append(_file(role, path, Path(output) / name, access="left", usable=False))
    return rows


def _run_record(root, kind, plan):
    """The record this run published, checked against what it wrote: (record, result.json digest) or a refusal."""
    path = root / "result.json"
    try:
        content = path.read_bytes()
        record = json.loads(content)
    except (OSError, ValueError):
        return _invalid("result", "readable"), None
    if not isinstance(record, dict) or record.get("schema") != f"timeseries-{kind}-result-v1":
        return _invalid("schema", "schema"), None
    if record.get("status") != "success":
        return _invalid("status", "status"), None
    files = record.get("files")
    if not isinstance(files, dict) or not all(isinstance(k, str) and _sha(v) for k, v in files.items()):
        return _invalid("files", "type"), None
    found = root.rglob("*") if kind == "merge" else root.iterdir()
    inventory = {p.relative_to(root).as_posix() for p in found if p.is_file() and p.name != "result.json"}
    if set(files) != inventory:
        return _invalid("files", "inventory"), None
    for name, digest in files.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            return _invalid("files", "digest"), None
    if not _sha(record.get("derived_sha256")) or record["derived_sha256"] != files.get("data.csv"):
        return _invalid("derived_sha256", "binding"), None
    if not _sha(record.get("plan_sha256")) or record["plan_sha256"] != plan.get("sha256"):
        return _invalid("plan_sha256", "binding"), None
    if "plan.json" not in files or not same(json.loads((root / "plan.json").read_bytes()), plan):
        return _invalid("plan_sha256", "binding"), None
    if kind == "merge":
        if not same(record.get("sources"), plan["sources"]) or any(
            files.get(f"sources/{source['source_id']}/source.csv") != source["source"]["sha256"]
            for source in plan["sources"]
        ):
            return _invalid("sources", "binding"), None
    elif (
        not _sha(record.get("source_sha256"))
        or record["source_sha256"] != files.get("source.csv")
        or record["source_sha256"] != plan["source"]["sha256"]
    ):
        return _invalid("source_sha256", "binding"), None
    inherited = kind == "temporal" and bool(plan.get("split"))
    if record.get("split_status") != ("inherited" if inherited else "unsplit"):
        return _invalid("split_status", "value"), None
    if kind in {"temporal", "reshape"} and (
        ("split.json" in files) != inherited or os.path.lexists(root / "split.json") != inherited
    ):
        return _invalid("split.json", "binding"), None
    if kind != "merge":
        summary = record.get("summary")
        if not isinstance(summary, dict) or not _count(summary.get("output_missing")):
            return _invalid("summary.output_missing", "type"), None
    digest = hashlib.sha256(content).hexdigest()
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        return _invalid("result", "read"), None
    return record, digest


def run_still_bound(*, kind=None):
    """Before publishing a continuation, recheck the claimed output against the producer's verified digests."""
    from ai4ts.data_protocols.preparation.registry import file_sha256

    if not (binding := _meta().get("run_binding")):
        return True
    output, expected = binding
    claimed, root = _owned()
    if output != claimed or root is None:
        return False
    # The verifiers also require the split path to be absent for an unsplit result. An unexpected
    # directory or dangling link is not in the digest inventory, but still invalidates the continuation.
    if kind in {"temporal", "reshape"} and os.path.lexists(root / "split.json") != ("split.json" in expected):
        return False
    try:
        for name, digest in expected.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not _sha(digest):
                return False
            path = root
            for part in relative.parts:
                path = path / part
                if path.is_symlink():
                    return False
            if not path.is_file() or file_sha256(path) != digest:
                return False
    except OSError:
        return False
    return True


def collect_run(value, kind, plan, seconds):
    """Machine mode: the evidence of a supervised run, read from the exclusive output it created."""
    from .agent_contract import machine_requested

    if not machine_requested():
        return value
    output, root = _owned()
    meta = _meta()
    if root is None:
        return value  # refused before anything was written
    if value.get("status") == "success":
        record, digest = _run_record(root, kind, plan)
        if isinstance(record, dict):
            shown = Path(output)
            files = [_file("result", root / "result.json", shown / "result.json")]
            files.append(_file("data", root / "data.csv", shown / "data.csv"))
            if kind != "merge":
                files.append(_file("report", root / "report.md", shown / "report.md"))
            reference = {"path": _path(output), "result_sha256": digest, "derived_sha256": record["derived_sha256"]}
            if kind == "reshape":
                reference["source_sha256"] = record["source_sha256"]
            evidence = {
                "stage": "success",
                "artifacts": files,
                "derived_result": reference,
                "plan_sha256": record["plan_sha256"],
                "split_status": record["split_status"],
            }
            if kind != "merge":
                evidence["output_missing"] = record["summary"]["output_missing"]
            expected = {**record["files"], "result.json": digest}
            if (
                value.get("result") != str(root.absolute())
                or value.get("timed_out")
                or any(
                    not row["usable"] or row["sha256"] != expected.get(Path(row["path"]["path"]).name) for row in files
                )
            ):
                _fail(_source_changed())
                meta["result_evidence"] = {"artifacts": _leftovers(root, output)}
                return value
            meta["result_evidence"] = evidence
            if kind in RUNS.values():
                meta["run_binding"] = (output, expected)
                offer_step(
                    ["ai4ts-cli", "data", "inspect", *option_value("--result", output), "--json"],
                    why=f"Verify the newly written {kind} result and its source bindings.",
                    requires_approval=False,
                )
            return value
        _fail(record)
        meta["result_evidence"] = {"artifacts": _leftovers(root, output)}
        return value
    # A failed run: the worker's own failure, unless it stated one, then its record if it matches what was written.
    if value.get("timed_out") is True:
        from ai4ts.data_protocols.temporal.artifacts import timeout_refusal

        _fail(timeout_refusal(str(value.get("error")), value.get("worker_seconds"), seconds))
    elif not any(item.get("severity") == "error" for item in value.get("diagnostics") or ()):
        from .agent_contract import CommandError

        _fail(CommandError(str(value.get("error") or "The worker failed."), category="INTERNAL"))
    evidence = {"artifacts": _leftovers(root, output, (*SUPERVISED, ("failure", "failure.json")))}
    try:
        saved = json.loads((root / "failure.json").read_bytes())
    except (OSError, ValueError):
        saved = None
    written = {key: item for key, item in value.items() if key != "partial_evidence"}
    if saved is None:
        from ..refusals import refusal

        details = {"path": "failure.json", "artifact": "failure record", "check": "failure_record"}
        _fail(refusal(ValueError("No failure record"), "ANALYSIS_ARTIFACT_MISSING", variant="restore", details=details))
    elif not same(saved, written) or saved.get("status") != "failed":
        _fail(_invalid("failure", "binding", "failure.json"))
    else:
        evidence["stage"] = "failed"
    meta["result_evidence"] = evidence
    return value


def _source_changed():
    from ..refusals import refusal

    return refusal(
        ValueError("Result changed while reading"),
        "SOURCE_CHANGED",
        variant="during_read",
        message="The result's files changed while they were read, so its facts are not reported.",
        details={"check": "during_read", "stage": "result"},
    )


def _bound(describe, path, digest):
    """Run DESCRIBE(observed), the account read of PATH, and keep it only if every read saw DIGEST, before and after.

    A mismatch is never redeemed by a later read or a later failure (as cli/plan_payloads.bind_sources).
    """
    observed = []

    def changed():
        try:
            current = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return True
        return current != digest or any(seen != digest for _, seen in observed)

    if changed():
        return None
    try:
        value = describe(observed)
    except Exception:
        if not changed():
            raise
        return None
    return None if changed() or not observed else value


def _selection_facts(value):
    keys = (
        "selected",
        "population",
        "n_entities",
        "max_entities",
        "seed",
        "sample_id_col",
        "timestamp_col",
        "source_sha256",
    )
    return {key: value[key] for key in keys}


def collect_selection(value, source):
    """Report a created and verified child or the unchanged parent, never the full ID list on stdout."""
    from .agent_contract import machine_requested

    facts = _selection_facts(value)
    if not machine_requested():
        output = click.get_current_context().params["output"]
        return dict(facts, status="success", **({"result": output} if value["selected"] else {}))
    meta = _meta()
    meta["selection_source"] = (Path(source), value["source_sha256"])
    if value["selected"]:
        output, root = _owned()
        if root is None:
            _fail(_source_changed())
            return {"status": "failed"}
        content = (root / "result.json").read_bytes()
        if not same(json.loads(content), value):
            _fail(_source_changed())
            return {"status": "failed"}
        result = _file("result", root / "result.json", content=content)
        data = _file("data", root / "data.csv")
        meta["run_binding"] = (output, {"result.json": result["sha256"], "data.csv": value["derived_sha256"]})
        if data.get("sha256") != value["derived_sha256"] or not run_still_bound():
            _fail(_source_changed())
            return {"status": "failed"}
        facts.update(
            stage="success",
            artifacts=[result, data],
            derived_result={
                "path": _path(output),
                "result_sha256": result["sha256"],
                "derived_sha256": data["sha256"],
            },
        )
        offer_step(
            ["ai4ts-cli", "data", "inspect", *option_value("--result", output), "--json"],
            why="Verify the newly written entity selection and its full parent.",
            requires_approval=False,
        )
    meta["result_evidence"] = facts
    return {"status": "success"}


def collect_compose(value):
    """Machine mode: a composition this invocation published, checked against the record it wrote."""
    from .agent_contract import machine_requested
    from .source_account import describe_result

    if not machine_requested() or value.get("status") != "success":
        return describe_result(value)  # a question before publication has no result
    output, root = _owned()
    meta = _meta()
    record = {key: item for key, item in value.items() if key not in ("data", "result", "command")}
    try:
        content = (root / "result.json").read_bytes()
        saved = json.loads(content)
    except (OSError, TypeError, ValueError):
        content = saved = None
    data = _file("data", root / "data.csv", Path(output) / "data.csv") if root else {}
    if root is None or not same(saved, record) or data.get("sha256") != record.get("derived_sha256"):
        _fail(_invalid("result", "binding"))
        meta["result_evidence"] = {"artifacts": _leftovers(root, output)} if root else {}
        return describe_result(value)
    result = _file("result", root / "result.json", Path(output) / "result.json", content=content)
    described = _bound(lambda observed: describe_result(value, observed=observed), root / "data.csv", data["sha256"])
    if described is None or not _still(root / "result.json", content):
        _fail(_source_changed())
        meta["result_evidence"] = {"artifacts": _leftovers(root, output)}
        return value
    meta["result_evidence"] = {
        "stage": "success",
        "artifacts": [result, data],
        "derived_result": {"path": _path(output), "result_sha256": result["sha256"], "derived_sha256": data["sha256"]},
        "columns": list(_columns(described["column_account"], {})),
        "rows": record["rows"],
        "output_timestamp": record["output_timestamp"],
        "sample_id_col": record.get("sample_id_col"),
        "timezone": record["timezone"],
        # Rows declared to stand in for time leave the composition without a clock.
        **({"rows_are_time": True} if record.get("rows_are_time") else {}),
        # Dates without a time of day, read as calendar days without a declared zone.
        **({"calendar_days": True} if record.get("calendar_days") else {}),
        **(
            {"duplicate_policy": record["duplicate_policy"], "unselected_duplicates": len(record["discarded"])}
            if record.get("duplicate_policy")
            else {}
        ),
        **{
            key: record[key]
            for key in ("repeated_hour", "repeated_hour_rows", "frequency", "grid_added_rows", "sample_id_reading")
            if key in record
        },
    }
    return described


def _still(path, content):
    """Whether PATH still holds CONTENT."""
    try:
        return Path(path).read_bytes() == content
    except OSError:
        return False


def bound_raw(path, read):
    """Machine mode: READ() inspects the CSV at PATH; its facts are kept only if every read saw the same bytes."""
    from .agent_contract import machine_requested

    if not machine_requested():
        return read()

    def digest():
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None

    before = digest()
    try:
        facts, frame = read()
    except Exception as error:
        if before is not None and digest() != before:
            raise _source_changed() from error
        raise
    if not before == facts["sha256"] == digest():
        raise _source_changed()
    return facts, frame


def collect_raw(value, path, facts, frame):
    """The facts of a raw CSV inspection, all from the one bound read: every column, never a preview."""
    from .agent_contract import machine_requested

    if not machine_requested():
        return value
    account = value.get("column_account") or facts["column_account"]
    missing = [int(count) for count in frame.isna().sum()]
    columns = list(_columns(account, {}))
    if len(missing) != len(columns):
        raise ValueError("The table and its column account disagree")
    for column, count in zip(columns, missing, strict=True):
        column["missing_cells"] = count
    _meta()["result_evidence"] = {
        "artifacts": [
            {
                "role": "input",
                "access": "read",
                "path": _path(path),
                "exists": True,
                "usable": True,
                "sha256": facts["sha256"],
                "bytes": facts["bytes"],
            }
        ],
        "columns": columns,
        "rows": int(frame.shape[0]),
        "missing_cells": sum(missing),
        "targets": list(value["targets"]),
    }
    return value


def inspect_result(result, verify, roles, shown=None):
    """Verify a saved result with VERIFY() and account for its columns; in machine mode, collect its facts.

    The data and report are read before the verifier and again after every read. The record is read after the
    verifier accepted it (the receipt reader reads it once before that, and a faulty record is refused on that one
    read) and every fact published from it must be one the verifier returned; it must still be the same at the end.
    """
    from .agent_contract import machine_requested
    from .source_account import describe_result

    if not machine_requested():
        return describe_result(verify(), roles)
    root, shown = Path(result), Path(result if shown is None else shown)
    names = (("data", "data.csv"), ("report", "report.md"))
    pins = [_file(role, root / name, shown / name, access="read") for role, name in names]
    value = verify()
    if value.get("status") != "success":
        return describe_result(value, roles)  # the verifier's own diagnostics; no stage
    try:
        content = (root / "result.json").read_bytes()
        record = json.loads(content)
        kind = SCHEMAS[record["schema"]]
    except (KeyError, OSError, TypeError, ValueError):
        _fail(_source_changed())
        return value
    data = pins[0]
    if not _agrees(record, value, kind) or not (
        data.get("sha256") == value.get("derived_sha256") == record.get("derived_sha256")
    ):
        _fail(_source_changed())
        return value
    described = _bound(
        lambda observed: describe_result(value, roles, observed=observed), root / "data.csv", data["sha256"]
    )
    now = [_file(role, root / name, access="read").get("sha256") for role, name in names]
    if described is None or not _still(root / "result.json", content) or now != [row.get("sha256") for row in pins]:
        _fail(_source_changed())
        return value
    evidence = {
        "stage": "success",
        "kind": kind,
        "artifacts": [
            _file("result", root / "result.json", shown / "result.json", access="read", content=content),
            data,
        ],
        "derived_result": {
            "path": _path(shown),
            "result_sha256": hashlib.sha256(content).hexdigest(),
            "derived_sha256": data["sha256"],
        },
        "columns": list(_columns(described["column_account"], {})),
    }
    if kind in ("temporal", "reshape"):
        evidence["artifacts"].append(pins[1])
    if problem := _record_facts(record, kind, evidence):
        _fail(_invalid(*problem))
        return value
    _meta()["result_evidence"] = evidence
    return described


def _agrees(record, verified, kind):
    """Whether the record read now states what the verifier accepted, wherever the verifier returns it."""
    if kind in ("compose", "selection"):  # the verifier returns the whole record, beside its paths and timing
        return (
            isinstance(record, dict) and set(record) <= set(verified) and same(record, {k: verified[k] for k in record})
        )
    keys = {"temporal": ("plan_sha256", "split_status"), "reshape": ("plan_sha256", "split_status", "source_sha256")}
    if not all(same(record.get(key), verified.get(key)) for key in keys.get(kind, ("plan_sha256", "split_status"))):
        return False
    if kind in ("temporal", "reshape"):
        return same((record.get("summary") or {}).get("output_missing"), verified["summary"].get("output_missing"))
    return True


def _record_facts(record, kind, evidence):
    """Copy the typed facts of the payload from a verified RECORD; (field, check) when one is not as recorded."""
    if kind == "selection":
        evidence.update(_selection_facts(record), rows=record["rows"])
        return None
    if kind == "compose":
        if not _count(record.get("rows")):
            return "rows", "type"
        for key in ("output_timestamp", "sample_id_col", "timezone"):
            item = record.get(key)
            if key == "output_timestamp":
                valid = item is None if record.get("rows_are_time") is True else isinstance(item, str)
            else:
                valid = item is None or isinstance(item, str)
            if not valid:
                return key, "type"
            evidence[key] = item
        evidence["rows"] = record["rows"]
        return None
    if not _sha(record.get("plan_sha256")):
        return "plan_sha256", "type"
    if record.get("split_status") not in (("unsplit", "inherited") if kind == "temporal" else ("unsplit",)):
        return "split_status", "value"
    evidence.update(plan_sha256=record["plan_sha256"], split_status=record["split_status"])
    if kind == "reshape":
        if not _sha(record.get("source_sha256")):
            return "source_sha256", "type"
        evidence["derived_result"]["source_sha256"] = record["source_sha256"]
    if kind in ("temporal", "reshape"):
        summary = record.get("summary")
        if not isinstance(summary, dict) or not _count(summary.get("output_missing")):
            return "summary.output_missing", "type"
        evidence["output_missing"] = summary["output_missing"]
    return None


def collect_export(manifest):
    """Machine mode: the frames this invocation exported, checked against the manifest it wrote."""
    from .agent_contract import machine_requested

    if not machine_requested():
        return manifest
    meta = _meta()
    output, root = _owned()
    if manifest.get("status") != "success":
        meta["result_evidence"] = {}  # a question before any write: nothing to report, and no earlier files
        return manifest
    shown = Path(output)
    try:
        content = (root / "manifest.json").read_bytes()
        saved = json.loads(content)
    except (OSError, ValueError):
        content = saved = None
    rows = [
        _file("data", root / "context.csv", shown / "context.csv", part="context"),
        _file("data", root / "future.csv", shown / "future.csv", part="future"),
        _file("result", root / "manifest.json", shown / "manifest.json", content=content),
    ]
    files = manifest.get("files") or {}
    if not same(saved, manifest) or [r.get("sha256") for r in rows[:2]] != [
        files.get(n) for n in ("context.csv", "future.csv")
    ]:
        _fail(_invalid("manifest", "binding", "manifest.json"))
        meta["result_evidence"] = {"artifacts": _leftovers(root, output)}
        return manifest
    consequences = {key: item for entry in manifest["consequences"] for key, item in entry.items()}
    roles = manifest["covariates"]
    evidence = {
        "artifacts": rows,
        "covariate_roles": [dict(column=name, **roles[name]) for name in manifest["feature_columns"] if name in roles],
        "unselected_context_columns": consequences["unselected_context_columns"],
    }
    for key in (
        "sample_id_col",
        "timestamp_col",
        "feature_columns",
        "target_features",
        "n_pred_steps",
        "frequency",
        "time_basis",
        "timezone",
        "source_sha256",
        "future_source_sha256",
    ):
        evidence[key] = manifest[key]
    if "generated_future_rows" in consequences:
        evidence["generated_future_rows"] = consequences["generated_future_rows"]
    if "generated_entity_id" in consequences:
        evidence["generated_entity_id"] = consequences["generated_entity_id"]["value"]
    meta["result_evidence"] = evidence
    return manifest


def result_data(command, data, ctx):
    """The declared data from the collected evidence; the legacy record and display facts beside it."""
    if command == "data select-entities" and (source := ctx.meta.get("selection_source")):
        from ai4ts.data_protocols.preparation.registry import file_sha256

        path, digest = source
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest or not run_still_bound():
            _fail(_source_changed())
            ctx.meta.pop("result_evidence", None)
    if command in RUNS and not run_still_bound(kind=RUNS[command]):
        _fail(_source_changed())
        return {}
    evidence = ctx.meta.get("result_evidence")
    if evidence is None:
        output, root = _owned()
        evidence = {"artifacts": _leftovers(root, output)} if root is not None else {}
        if not evidence.get("artifacts"):
            evidence = {}
    out = {key: item for key, item in evidence.items()}
    if command == "data export-tsfm" and not evidence:
        return out  # a question about the input: no fields, not even display ones
    if (detail := (data.get("artifacts") or {}).get("detail")) and not ctx.meta.get("result_errors"):
        path = ctx.meta.get("record_output") or detail["path"]
        usable = data.get("status") in ("success", "needs_clarification")
        out.setdefault("artifacts", []).append(_file("record", path, usable=usable))
    for key in (*UNSTABLE, "column_account"):
        if key in data and key not in out:
            out[key] = data[key]
    if isinstance(account := out.get("column_account"), dict):
        out["column_account"] = {key: item for key, item in account.items() if key != "decisions"}
    return out
