"""Present the analyze commands for tsa-cli/1: capabilities, plans, runs and inspections (round 8 §5.1).

As for data results (cli/result_payloads.py), the facts are collected while the command runs, from the plan or bundle
this invocation wrote or verified; presentation only shapes them.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

from .next_steps import offer_step, option_value
from .query_payloads import _columns, _path
from .result_payloads import _bound, _fail, _file, _invalid, _meta, _owned, _sha, _source_changed, run_still_bound, same

COMMANDS = ("analyze capabilities", "analyze plan", "analyze run", "analyze inspect")
PLAN_STAGES = ("ready", "needs_clarification", "blocked")
# The files of an analysis bundle, in the order a reader opens them; figures and the manifest follow.
BUNDLE = (
    ("result", "analysis.json"),
    ("evidence", "results.json"),
    ("report", "report.md"),
    ("plan", "plan.json"),
    ("input", "source.csv"),
    ("evidence", "calls.jsonl"),
    ("evidence", "arrays.npz"),
)
RECORD_KEYS = ("entity", "feature", "method", "backend", "unit", "status", "finite_observations")
PROFILE_KEYS = ("observations", "missing_cells", "missing_rate", "all_missing", "constant")
SCORE_KEYS = ("mae", "scored_positions", "excluded_positions")
# Runtime provenance and display routes only (round 8 §8).
UNSTABLE = ("producer", "notes")


def _machine():
    from .agent_contract import machine_requested

    return machine_requested()


def collect_plan(result, output):
    """Machine mode: the plan this invocation wrote, read back and checked against the one it sealed."""
    if not _machine():
        return
    root = Path(output)
    try:
        saved = json.loads((root / "plan.json").read_bytes())
    except (OSError, ValueError):
        saved = None
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256

    unsigned = {key: item for key, item in (saved or {}).items() if key != "sha256"}
    if (
        not same(saved, result)
        or saved.get("status") not in PLAN_STAGES
        or not _sha(saved.get("sha256"))
        or content_sha256(unsigned) != saved["sha256"]
    ):
        _fail(_invalid("plan", "binding", "plan.json"))
        return
    usable = saved["status"] != "blocked"
    request = saved["request"]
    evidence = {
        "stage": saved["status"],
        "artifacts": [
            _file("plan", root / "plan.json", usable=usable),
            _file("preview", root / "preview.md", usable=usable),
        ],
        "plan_sha256": saved["sha256"],
        "kind": request["kind"],
        "semantic_version": request["execution_identity"]["semantic_version"],
    }
    if isinstance(saved.get("budget"), dict):
        evidence["budget"] = saved["budget"]  # only a computed budget; a question before it leaves none
    _meta()["result_evidence"] = evidence


def _bundle(root, shown, access, manifest, figures=()):
    """The bundle's files as rows, each digest checked against the verified manifest; None when one differs."""
    names = [*BUNDLE, *(("evidence", figure) for figure in figures)]
    rows = [_file(role, root / name, shown / name, access=access) for role, name in names]
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return None
    for (_, name), row in zip(names, rows, strict=True):
        if not isinstance(files.get(name), dict) or row.get("sha256") != files[name].get("sha256"):
            return None
    return [*rows, _file("evidence", root / "complete.json", shown / "complete.json", access=access)]


def _records(records):
    """The typed facts of each method record, in the verified order (round 8 §6.3); method-specific detail stays in
    results.json."""
    rows = []
    for record in records:
        row = {key: record[key] for key in RECORD_KEYS}
        for key in ("version", "reason"):
            if key in record:
                row[key] = record[key]
        for key in ("warnings", "selected"):
            if key in record:
                row[key] = record[key]
        if record["method"] == "profile" and record["status"] == "succeeded":
            row["profile"] = {key: record["result"][key] for key in PROFILE_KEYS}
        if isinstance(record.get("validation"), dict):
            row["validation"] = {key: record["validation"][key] for key in SCORE_KEYS}
        if isinstance(record.get("test"), dict):
            row["test"] = {key: record["test"][key] for key in (*SCORE_KEYS, "evaluated")}
        rows.append(row)
    return rows


def _verification(verified):
    keys = ("status", "verification_scope", "statistical_recomputation", "closed_form_baseline_verified")
    calls = verified["recorded_calls"]
    counts = ("statistical_estimation", "baseline_prepare", "baseline_predict")
    return {**{key: verified[key] for key in keys}, "recorded_calls": {key: calls[key] for key in counts}}


def _missing_methods(records):
    from ..refusals import refusal

    names = list(dict.fromkeys(r["method"] for r in records if r["status"] != "succeeded"))
    return refusal(
        ValueError("Some planned methods produced no result"),
        "ANALYSIS_METHODS_MISSING",
        variant="inspect",
        message="The analysis completed, but some planned methods were skipped, unsupported, unavailable or failed.",
        details={"methods": [name[:64] for name in names[:20]], "methods_total": len(names)},
    )


def _facts(value, shown):
    """The verified facts an inspection returned, shaped once for a run and an inspection."""
    facts = {
        "analysis": _path(shown),
        "kind": value["kind"],
        "verification": _verification(value["verification"]),
        "production_supported": False,
        "records": _records(value["records"]),
    }
    if "semantic_version" in value:
        facts["semantic_version"] = value["semantic_version"]
    return facts


def _matches_run(root, value, plan, manifest):
    """Bind the run's verified method records to the bundle still on disk, even if its manifest was replaced."""
    if manifest["files"]["source.csv"]["sha256"] != plan["source"]["sha256"]:
        return False
    try:
        saved = json.loads((root / "plan.json").read_bytes())
        results = json.loads((root / "results.json").read_bytes())
    except (OSError, ValueError):
        return False
    if not same(saved, plan) or not isinstance(results, dict) or not isinstance(results.get("records"), list):
        return False
    # The summary returned by inspect_analysis omits these two array references.
    records = results["records"]
    if not records or not all(isinstance(row, dict) for row in records):
        return False
    shown = [{k: v for k, v in row.items() if k not in ("row_indices", "arrays")} for row in records]
    return same(shown, value.get("records")) and all(row.get("status") == "succeeded" for row in records)


def collect_run(value, plan):
    """Machine mode: the bundle this run published, or the record of its failure, from the output it created."""
    if not _machine():
        return value
    output, root = _owned()
    if root is None:
        return value  # refused before anything was written
    shown = Path(output)
    stage = value.get("status")
    try:
        meta = json.loads((root / "analysis.json").read_bytes())
    except (OSError, ValueError):
        meta = None
    bound = (
        isinstance(meta, dict)
        and meta.get("schema") == "timeseries-analysis-v1"
        and meta.get("kind") == plan["request"]["kind"]
        and meta.get("plan_sha256") == plan["sha256"]
        and meta.get("source_sha256") == plan["source"]["sha256"]
        and same(meta.get("execution_identity"), plan["request"]["execution_identity"])
    )
    if stage in ("success", "partial"):
        # The producer verified the bundle it published (analysis/artifacts.py); the rows are checked against it.
        try:
            content = (root / "complete.json").read_bytes()
            manifest = json.loads(content)
        except (OSError, ValueError):
            manifest = None
        figures = [str(Path(path).relative_to(root.absolute())) for path in value.get("figures", ())]
        rows = _bundle(root, shown, "written", manifest, figures)
        if (
            not bound
            or rows is None
            or meta.get("status") != stage
            or value.get("result_status") != stage
            or value.get("analysis") != str(root.absolute())
            or value.get("verification", {}).get("status") != "passed"
            or manifest.get("schema") != meta["schema"]
            or manifest.get("status") != stage
            or rows[-1].get("sha256") != hashlib.sha256(content).hexdigest()
            or (stage == "success" and not _matches_run(root, value, plan, manifest))
        ):
            _fail(_invalid("analysis", "binding", "analysis.json"))
            _meta()["result_evidence"] = {"analysis": _path(output), "artifacts": _left(root, shown, meta)}
            return value
        evidence = {"stage": stage, "artifacts": rows, **_facts(value, shown)}
        if stage == "partial":
            _fail(_missing_methods(evidence["records"]))
        else:
            expected = {name: item["sha256"] for name, item in manifest["files"].items()}
            expected["complete.json"] = rows[-1]["sha256"]
            _meta()["run_binding"] = (output, expected)
            offer_step(
                ["ai4ts-cli", "analyze", "inspect", *option_value("--analysis", output), "--json"],
                why="Check the completed analysis and review method status without recomputing it.",
                requires_approval=False,
            )
        _meta()["result_evidence"] = evidence
        return value
    from .agent_contract import CommandError

    # The worker's own failure text, which states its guidance; nothing is retried. An unexplained worker failure is
    # INTERNAL, which carries no fix.
    _fail(CommandError(str(value.get("error") or "The analysis failed."), category="INTERNAL"))
    evidence = {"analysis": _path(output), "artifacts": _left(root, shown, meta)}
    if bound and (
        meta.get("status") == "running" or (meta.get("status") == "failed" and meta.get("error") == value.get("error"))
    ):
        evidence["stage"] = meta["status"]  # a failure rewrite that failed leaves the validated running record
    _meta()["result_evidence"] = evidence
    return value


def _left(root, shown, meta):
    """Every file of an analysis output this run created, as left and unusable: none of it is a result."""
    failed = isinstance(meta, dict) and meta.get("status") == "failed"
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        name = path.relative_to(root).as_posix()
        role = (
            "failure"
            if name == "analysis.json" and failed
            else "worker_log"
            if path.suffix == ".log"
            else "incomplete_result"
        )
        rows.append(_file(role, path, shown / name, access="left", usable=False))
    return rows


def inspect_bound(analysis, output, inspect, describe):
    """Run INSPECT(export) and DESCRIBE(value, observed); in machine mode, collect the verified facts of ANALYSIS and
    its view exported to OUTPUT.

    The manifest read back must be the one the verifier accepted (its digest), the bundle's files are checked against
    it, and the column account read is bound to the source digest the analysis recorded. A destination refused after
    verification keeps the verified stage.
    """
    if not _machine():
        return describe(inspect(True), None)
    observed = {}
    try:
        value = inspect(True, observed)
    except Exception as error:
        if getattr(error, "reason", None) != "OUTPUT_OCCUPIED":
            raise
        observed = {}
        _collect_inspection(analysis, None, inspect(False, observed), None, observed)  # verified without the view
        raise
    described = _collect_inspection(analysis, output, value, describe, observed)
    return described if described is not None else value


def _collect_inspection(analysis, output, value, describe, observed):
    root, shown = Path(value["analysis"]), Path(analysis)
    try:
        content = (root / "complete.json").read_bytes()
        manifest = json.loads(content)
        meta = json.loads((root / "analysis.json").read_bytes())
    except (OSError, ValueError):
        _fail(_source_changed())
        return None
    if hashlib.sha256(content).hexdigest() != observed.get("complete.json"):
        _fail(_source_changed())  # not the manifest the verifier accepted
        return None
    figures = [str(Path(path).relative_to(root)) for path in value.get("figures", ())]
    rows = _bundle(root, shown, "read", manifest, figures)
    if rows is None or not isinstance(meta, dict) or meta.get("status") != value.get("result_status"):
        _fail(_source_changed())
        return None
    evidence = {
        "stage": value["result_status"],
        "artifacts": rows,
        **_facts(value, shown),
        "view": value["view"],
        "matched": value["matched"],
    }
    if export := value.get("export"):
        target, shown_target = Path(export), Path(output)
        try:
            ready = json.loads((target / "ready.json").read_bytes())
        except (OSError, ValueError):
            ready = None
        if ready != {"status": "ready", "source_analysis": str(root), "view": value["view"]}:
            _fail(_source_changed())  # the view this invocation exported was replaced before it was read back
            return None
        names = (("evidence", "view.json"), ("report", "view.md"), ("evidence", "ready.json"))
        exported = [_file(role, target / name, shown_target / name) for role, name in names]
        if not all(row["exists"] for row in exported):
            _fail(_source_changed())  # an export counts only with all of its files
            return None
        evidence["export"] = _path(shown_target)
        evidence["artifacts"].extend(exported)
    if describe is None:
        _meta()["result_evidence"] = evidence
        return None
    source = meta.get("source_sha256")
    described = (
        _bound(lambda observed: describe(value, observed), root / "source.csv", source) if _sha(source) else None
    )
    if described is None:
        _fail(_source_changed())
        return None
    evidence["columns"] = list(_columns(described["column_account"], {}))
    _meta()["result_evidence"] = evidence
    return described


def analyze_data(command, data, ctx):
    """The declared data from the collected evidence; the legacy record and display facts beside it."""
    if command == "analyze run" and not run_still_bound():
        _fail(_source_changed())
        return {}
    out = dict(ctx.meta.get("result_evidence") or {})
    if command == "analyze capabilities" and isinstance(data.get("methods"), dict):
        out["methods"] = [dict(method=name, **facts) for name, facts in data["methods"].items()]
        out.update(backend_imports=data["backend_imports"], backend_calls=data["backend_calls"])
    if command == "analyze plan" and "stage" in out and isinstance(account := data.get("column_account"), dict):
        out["columns"] = list(_columns(account, {}))
    if (detail := (data.get("artifacts") or {}).get("detail")) and not ctx.meta.get("result_errors"):
        path = ctx.meta.get("record_output") or detail["path"]
        out.setdefault("artifacts", []).append(_file("record", path))
    for key in UNSTABLE:
        if key in data and key not in out:
            out[key] = data[key]
    if isinstance(account := data.get("column_account"), dict):
        out["column_account"] = {key: item for key, item in account.items() if key != "decisions"}
    return out
