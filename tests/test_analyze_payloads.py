"""Exercise the real analyze producers and compare their verified full responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import agent_contract, cli
from ai4ts.tsa_cli_core import load_child

GOLDEN = Path(__file__).with_name("golden")
SERIES = "id,time,x\n" + "".join(f"001,2024-01-{1 + h // 24:02}T{h % 24:02}:00:00Z,{(h * 7) % 5}\n" for h in range(20))
# A repeated clock with no entity: the plan is ready, and its column account asks which column is the entity.
REPEATED = "time,x\n" + "".join(f"2024-01-01T{h // 2:02}:00:00Z,{h}\n" for h in range(8))
ROLES = "--sample-id id --timestamp time --features x"
BASELINES = f"{ROLES} --kind forecast-baselines --targets x --split-policy chronological --candidates last-value"
CASES = {
    "capabilities": ("capabilities", "ok", ""),
    "capabilities-record": ("capabilities", "ok", "--record-output cat.json"),
    "capabilities-record-error": ("capabilities", "error", "--record-output missing/cat.json"),
    "plan-ready": ("plan", "ok", f"--input x.csv {ROLES} --output out"),
    "plan-baselines": ("plan", "ok", f"--input x.csv {BASELINES} --output out"),
    "plan-ask": ("plan", "needs_input", "--input x.csv --output out"),
    "plan-ready-asks": ("plan", "needs_input", "--input repeated.csv --timestamp time --features x --output out"),
    "plan-blocked": ("plan", "error", f"--input x.csv {ROLES} --period 1 --output out"),
    "plan-occupied": ("plan", "error", f"--input x.csv {ROLES} --output taken"),
    "plan-bad-confirmation": ("plan", "error", f"--input x.csv {ROLES} --confirmed-plan bad.json --output out"),
    "plan-changed": ("plan", "error", f"--input x.csv {ROLES} --output out"),
    "run-diagnostics": ("run", "ok", "--input x.csv --plan dp/plan.json --output out"),
    "run-baselines": ("run", "ok", "--input x.csv --plan bp/plan.json --output out"),
    "run-partial": ("run", "error", "--input x.csv --plan ap/plan.json --output out"),
    "run-failed": ("run", "error", "--input x.csv --plan dp/plan.json --output out"),
    "run-running": ("run", "error", "--input x.csv --plan dp/plan.json --output out"),
    "run-occupied": ("run", "error", "--input x.csv --plan dp/plan.json --output taken"),
    "run-malformed-plan": ("run", "error", "--input x.csv --plan bad.json --output out"),
    "inspect-diagnostics": ("inspect", "ok", "--analysis dr"),
    "inspect-method": ("inspect", "ok", "--analysis br --view method --method last-value"),
    "inspect-unmatched": ("inspect", "ok", "--analysis br --view method --method seasonal-naive"),
    "inspect-export": ("inspect", "ok", "--analysis br --output view"),
    "inspect-export-occupied": ("inspect", "error", "--analysis br --output taken"),
    "inspect-partial": ("inspect", "ok", "--analysis ar"),
    "inspect-asks": ("inspect", "needs_input", "--analysis rr"),
    "inspect-malformed": ("inspect", "error", "--analysis dr"),
    "inspect-changed": ("inspect", "error", "--analysis dr"),
}
INJECTED = {"plan-changed", "run-failed", "run-running", "inspect-changed"}
GOLDEN_CASES = {
    "capabilities",
    "plan-ready",
    "plan-ready-asks",
    "plan-blocked",
    "run-baselines",
    "run-partial",
    "run-running",
    "inspect-method",
    "inspect-export",
    "inspect-malformed",
}
TRANSPORTS = ("in-process", "subprocess", "compact")
REMOVED = {
    "status",
    "summary_schema",
    "truncated",
    "error",
    "errors",
    "unresolved",
    "notices",
    "result_status",
    "plan",
    "preview",
    "report",
    "figures",
    "missing",
    "next_action",
}
STAGED = {
    "plan-ready": "ready",
    "plan-baselines": "ready",
    "plan-ask": "needs_clarification",
    "plan-ready-asks": "ready",
    "plan-blocked": "blocked",
    "plan-changed": "ready",
    "run-diagnostics": "success",
    "run-baselines": "success",
    "run-partial": "partial",
    "run-failed": "failed",
    "run-running": "running",
    "inspect-diagnostics": "success",
    "inspect-method": "success",
    "inspect-unmatched": "success",
    "inspect-export": "success",
    "inspect-export-occupied": "success",
    "inspect-partial": "partial",
    "inspect-asks": "success",
}
REASONS = {
    "capabilities-record-error": [None],
    "plan-blocked": [None],
    "plan-occupied": ["OUTPUT_OCCUPIED"],
    "plan-bad-confirmation": ["ANALYSIS_RECORD_INVALID"],
    "plan-changed": ["SOURCE_CHANGED"],
    "run-partial": ["ANALYSIS_METHODS_MISSING"],
    "run-failed": [None],
    "run-running": [None],
    "run-occupied": ["OUTPUT_OCCUPIED"],
    "run-malformed-plan": ["ANALYSIS_RECORD_INVALID"],
    "inspect-export-occupied": ["OUTPUT_OCCUPIED"],
    "inspect-malformed": ["ANALYSIS_RECORD_INVALID"],
    "inspect-changed": ["SOURCE_CHANGED"],
}


def _cli(args):
    CliRunner().invoke(cli, args.split())


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """Plans and verified bundles made once per module; the cases copy what they read."""
    root = tmp_path_factory.mktemp("analyses")
    cwd = os.getcwd()
    os.chdir(root)
    try:
        _write(root)
        _cli(f"analyze plan --input x.csv {ROLES} --output dp")
        _cli("analyze run --input x.csv --plan dp/plan.json --output dr")
        _cli(f"analyze plan --input x.csv {BASELINES} --output bp")
        _cli("analyze run --input x.csv --plan bp/plan.json --output br")
        # A unit-root test on twenty rows is skipped: a partial analysis.
        _cli(f"analyze plan --input x.csv {ROLES} --methods adf --output ap")
        _cli("analyze run --input x.csv --plan ap/plan.json --output ar")
        _cli("analyze plan --input repeated.csv --timestamp time --features x --output rp")
        _cli("analyze run --input repeated.csv --plan rp/plan.json --output rr")
    finally:
        os.chdir(cwd)
    for name in ("dp", "dr", "bp", "br", "ap", "ar", "rp", "rr"):
        assert (root / name).is_dir(), name
    return root


def _write(root):
    (root / "x.csv").write_text(SERIES)
    (root / "repeated.csv").write_text(REPEATED)


def _setup(case, saved):
    command, _, options = CASES[case]
    _write(Path.cwd())
    for name in ("dp", "dr", "bp", "br", "ap", "ar", "rp", "rr"):
        if f" {name}/" in f" {options}" or f" {name} " in f" {options} ":
            shutil.copytree(saved / name, name)
    if "taken" in options:
        Path("taken").mkdir()
    if case in ("plan-bad-confirmation", "run-malformed-plan"):
        # A sealed plan whose status is no plan state: its digest is consistent, its content is not.
        from ai4ts.data_protocols.contracts.fingerprints import content_sha256

        plan = json.loads((saved / "dp" / "plan.json").read_text())
        plan.pop("sha256")
        plan["status"] = "success"
        Path("bad.json").write_text(json.dumps(dict(plan, sha256=content_sha256(plan))))
    if case == "inspect-malformed":
        # A rehashed bundle that claims production support.
        meta = json.loads(Path("dr/analysis.json").read_text())
        Path("dr/analysis.json").write_text(json.dumps(dict(meta, production_supported="yes")))
        manifest = json.loads(Path("dr/complete.json").read_text())
        content = Path("dr/analysis.json").read_bytes()
        manifest["files"]["analysis.json"] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        Path("dr/complete.json").write_text(json.dumps(manifest))
    return ["analyze", command, *options.split(), "--json"]


def _inject(case, monkeypatch):
    """Change the source, or fail the worker, while CASE runs; the subprocess transport applies the same change."""
    from ai4ts.analysis import artifacts
    from ai4ts.data_protocols.preparation import ingestion_plans

    if case in ("plan-changed", "inspect-changed"):
        # The source read by the column account grows by a row while it is read.
        target = Path("x.csv" if case == "plan-changed" else "dr/source.csv")
        original = ingestion_plans.inspect_csv

        def changed(path, *args, **kwargs):
            if Path(path).resolve() == target.resolve():
                content = target.read_bytes()
                target.write_bytes(content + content.splitlines(keepends=True)[-1])
            return original(path, *args, **kwargs)

        monkeypatch.setattr(ingestion_plans, "inspect_csv", changed)
    if case in ("run-failed", "run-running"):
        # The computation worker exits nonzero; for run-running the failure cannot be recorded either.
        def worker(*args, **kwargs):
            return subprocess.CompletedProcess(args, 1)

        monkeypatch.setattr(artifacts.subprocess, "run", worker)
        if case == "run-running":
            original_write = artifacts.write_json

            def write(path, value):
                if Path(path).name == "analysis.json" and value.get("status") == "failed":
                    raise OSError("injected write failure")
                return original_write(path, value)

            monkeypatch.setattr(artifacts, "write_json", write)


def _invoke(case, transport, monkeypatch, saved):
    status = CASES[case][1]
    args = _setup(case, saved)
    if transport == "subprocess":
        script = "from ai4ts.cli import cli; "
        if case in INJECTED:
            script += f"from test_analyze_payloads import _inject, pytest; _inject({case!r}, pytest.MonkeyPatch()); "
        result = subprocess.run(
            [sys.executable, "-c", script + "cli.main()", *args],
            check=False,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(GOLDEN.parent), *sys.path])},
            timeout=300,
        )
        stdout, code = result.stdout, result.returncode
    else:
        if case in INJECTED:
            _inject(case, monkeypatch)
        if transport == "compact":
            monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
        result = CliRunner().invoke(cli, args)
        stdout, code = result.stdout_bytes, result.exit_code
    if transport == "compact":
        assert json.loads(stdout)["complete"] is False and set(json.loads(stdout)["data"]) <= {"stage"}
    response = load_child(stdout)
    assert (code, response["status"]) == (int(status == "error"), status), response
    assert response["payloads"] == 1
    return response


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify(case, response):
    """Identity first: every presented fact is checked against the files it names (round 8 §11)."""
    command, outcome, _ = CASES[case]
    data = response["data"]
    unstable = data.get("unstable", {})
    assert REMOVED.isdisjoint(data) and REMOVED.isdisjoint(unstable), sorted(REMOVED & {*data, *unstable})
    for item in data.get("artifacts", []):
        path = Path(item["path"]["path"])
        assert item["path"]["base"] == ("absolute" if path.is_absolute() else "cwd")
        assert item["exists"] == path.is_file()
        if item["exists"]:
            assert item["sha256"] == _digest(path) and item["bytes"] == path.stat().st_size
        if item["access"] == "left":
            assert not item["usable"]
    assert data.get("stage") == STAGED.get(case), data
    if case in {"run-diagnostics", "run-baselines"}:
        (step,) = response["next_steps"]
        assert step["argv"] == ["ai4ts-cli", "analyze", "inspect", "--analysis", "out", "--json"]
        assert step["requires_approval"] is False and step["why"]
    else:
        assert not response["next_steps"]
    reasons = [item.get("reason") for item in response["diagnostics"] if item["severity"] == "error"]
    assert reasons == REASONS.get(case, []), response["diagnostics"]
    options = CASES[case][2].split()
    if command == "plan" and "stage" in data:
        plan = json.loads(Path(data["artifacts"][0]["path"]["path"]).read_text())
        assert data["stage"] == plan["status"]
        assert all(item["usable"] == (plan["status"] != "blocked") for item in data["artifacts"])
        if outcome != "error":  # an error publishes only the stage and the files
            assert data["plan_sha256"] == plan["sha256"] and data["kind"] == plan["request"]["kind"]
            assert data.get("budget") == plan.get("budget")
            header = Path(options[options.index("--input") + 1]).read_text().splitlines()[0]
            assert [row["column"] for row in data["columns"]] == header.split(",")
    if command in ("run", "inspect") and data.get("stage") in ("success", "partial"):
        root = Path(data["analysis"]["path"])
        meta = json.loads((root / "analysis.json").read_text())
        manifest = json.loads((root / "complete.json").read_text())
        assert data["stage"] == meta["status"] == manifest["status"]
        for item in data["artifacts"]:
            path = Path(item["path"]["path"])
            if root in path.parents and (name := path.relative_to(root).as_posix()) in manifest["files"]:
                assert item["sha256"] == manifest["files"][name]["sha256"]
        assert all(item["usable"] for item in data["artifacts"])  # a verified partial bundle is usable evidence
    if command in ("run", "inspect") and outcome != "error" and "records" in data:
        results = json.loads((root / "results.json").read_text())
        assert data["kind"] == meta["kind"]
        keys = [(r["entity"], r["feature"], r["method"]) for r in data["records"]]
        assert len(keys) == len(set(keys)) and all(
            r["entity"] == ("0" if root.name == "rr" else "001") for r in data["records"]
        )
        saved = {(r["entity"], r["feature"], r["method"]): r for r in results["records"]}
        for row in data["records"]:
            facts = saved[(row["entity"], row["feature"], row["method"])]
            assert (row["status"], row["finite_observations"]) == (facts["status"], facts["finite_observations"])
        assert data["production_supported"] is False and data["verification"]["status"] == "passed"
    if case == "run-partial":
        (missing,) = response["diagnostics"]
        assert missing["details"] == {"methods": ["adf"], "methods_total": 1}
    if case in ("run-failed", "run-running"):
        meta = json.loads(Path("out/analysis.json").read_text())
        assert meta["status"] == data["stage"]
        roles = {Path(item["path"]["path"]).name: item["role"] for item in data["artifacts"]}
        assert roles["analysis.json"] == ("failure" if case == "run-failed" else "incomplete_result")
        assert roles["compute.stderr.log"] == "worker_log"
    if case in (
        "capabilities-record-error",
        "plan-occupied",
        "plan-bad-confirmation",
        "run-occupied",
        "run-malformed-plan",
        "inspect-malformed",
        "inspect-changed",
    ):
        assert data == {}
    if case == "plan-bad-confirmation":
        assert response["diagnostics"][0]["details"] == {"path": "--confirmed-plan", "field": "status", "check": "type"}
    if case == "run-malformed-plan":
        assert response["diagnostics"][0]["details"] == {"path": "plan.json", "field": "status", "check": "type"}
        assert not Path("out").exists()
    if case == "inspect-malformed":
        assert response["diagnostics"][0]["details"]["field"] == "production_supported"
    if case == "inspect-unmatched":
        assert data["matched"] is False and data["records"] == []
    if case == "inspect-export":
        assert data["export"] == {"path": "view", "base": "cwd"}
        assert [Path(item["path"]["path"]).name for item in data["artifacts"][-3:]] == [
            "view.json",
            "view.md",
            "ready.json",
        ]
    if case in ("plan-ready-asks", "inspect-asks"):
        assert [q["reason"] for q in response["questions"]] == ["ENTITY_UNDECLARED"]
    if case == "capabilities-record":
        (record,) = data["artifacts"]
        assert record["role"] == "record" and record["path"] == {"path": "cat.json", "base": "cwd"}
    if command == "capabilities" and outcome == "ok":
        methods = [row["method"] for row in data["methods"]]
        assert len(methods) == len(set(methods)) and data["backend_imports"] is False and data["backend_calls"] == 0


def _normalize(response):
    """Mask what the producer's code, environment or clock fixes, after _verify checked it."""
    response = json.loads(json.dumps(response).replace(os.getcwd(), "<cwd>"))
    data = response["data"]
    for item in data.get("artifacts", []):
        name = Path(item["path"]["path"]).name
        # Records holding the producer's code digest, timings, figures or logs; data files keep their digests.
        if name not in ("x.csv", "source.csv", "repeated.csv") and "sha256" in item:
            item.update(sha256="<verified>", bytes="<verified>")
        if item["role"] == "record" and item["path"]["base"] == "absolute":
            item["path"]["path"] = "<temporary>"  # the automatic detail record, in a new temporary directory
    if "plan_sha256" in data:
        data["plan_sha256"] = "<verified>"
    for row in data.get("methods", []):
        row["version"] = "<environment>"
    for row in data.get("records", []):
        if "version" in row:
            row["version"] = "<environment>"
    for key in ("producer",):
        if key in data.get("unstable", {}):
            data["unstable"][key] = "<environment>"
    for item in response["diagnostics"]:
        if item.get("category") == "INTERNAL":
            item["message"] = "<environment>"
    return response


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_analyze_payload(tmp_path, monkeypatch, saved, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    with witness(case, transport):
        response = _invoke(case, transport, monkeypatch, saved)
    _verify(case, response)
    if case in GOLDEN_CASES:
        golden = GOLDEN / f"analyze-{case}.json"
        if os.environ.get("AI4TS_WRITE_GOLDEN") and transport == "in-process":
            golden.write_text(json.dumps(_normalize(response), indent=2, ensure_ascii=False) + "\n")
        from golden_index import assert_golden

        assert_golden(golden, _normalize(response))


@pytest.mark.parametrize("command", [["capabilities"], ["plan"], ["run"], ["inspect"]])
@pytest.mark.parametrize("option", ["--help", "--unknown-option"])
def test_controls(command, option):
    result = CliRunner().invoke(cli, ["analyze", *command, option, "--json"])
    assert result.exit_code == (0 if option == "--help" else 2)
    assert "payloads" not in load_child(result.stdout)


def test_records_are_unchanged_by_machine_mode(tmp_path, monkeypatch):
    """Presentation reads the records; the plan, preview and results written are the human path's bytes."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path)
    for mode, suffix in (([], "h"), (["--json"], "m")):
        _cli(f"analyze plan --input x.csv {BASELINES} --output p{suffix} {' '.join(mode)}")
        _cli(f"analyze run --input x.csv --plan p{suffix}/plan.json --output r{suffix} {' '.join(mode)}")
    for name in ("ph/plan.json", "ph/preview.md", "rh/results.json", "rh/plan.json", "rh/source.csv"):
        assert Path(name).read_bytes() == Path(name.replace("h/", "m/", 1)).read_bytes(), name


# Review fixes: malformed records are typed refusals, the verified manifest is the one read back, and an export
# counts only with all of its files.


def _review(tmp_path, monkeypatch, saved, args, names=(), prepare=None):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path)
    for name in names:
        shutil.copytree(saved / name, name)
    if prepare:
        prepare()
    return load_child(CliRunner().invoke(cli, ["analyze", *args.split(), "--json"]).stdout_bytes)


def _seal(root, name, change):
    """Rewrite ROOT/NAME through CHANGE and record its digest and size in ROOT/complete.json."""
    file = Path(root, name)
    file.write_text(json.dumps(change(json.loads(file.read_text()))))
    manifest = json.loads(Path(root, "complete.json").read_text())
    content = file.read_bytes()
    manifest["files"][name] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    Path(root, "complete.json").write_text(json.dumps(manifest))


def _manifest(root, change):
    file = Path(root, "complete.json")
    file.write_text(json.dumps(change(json.loads(file.read_text()))))


def _refused(doc, *reasons):
    assert doc["status"] == "error" and "stage" not in doc["data"], doc
    assert {item.get("reason") for item in doc["diagnostics"]} & set(reasons), doc["diagnostics"]


def _unevaluated(value):
    record = next(r for r in value["records"] if isinstance(r.get("test"), dict) and r["test"].get("scored_positions"))
    record["test"]["evaluated"] = False
    return value


def _float_bytes(manifest):
    manifest["files"]["analysis.json"]["bytes"] = float(manifest["files"]["analysis.json"]["bytes"])
    return manifest


BUNDLES = {
    "unevaluated-test": ("br", lambda: _seal("br", "results.json", _unevaluated)),
    "float-bytes": ("dr", lambda: _manifest("dr", _float_bytes)),
    "no-files": ("dr", lambda: _manifest("dr", lambda m: {k: v for k, v in m.items() if k != "files"})),
    "results-list": ("dr", lambda: _seal("dr", "results.json", lambda value: [])),
    "record-list": ("dr", lambda: _seal("dr", "results.json", lambda v: dict(v, records=[[], *v["records"][1:]]))),
    "no-figures": ("dr", lambda: _seal("dr", "results.json", lambda v: {k: x for k, x in v.items() if k != "figures"})),
}


@pytest.mark.parametrize("case", BUNDLES)
def test_malformed_bundle_is_a_typed_refusal(tmp_path, monkeypatch, saved, case):
    name, prepare = BUNDLES[case]
    _refused(
        _review(tmp_path, monkeypatch, saved, f"inspect --analysis {name}", [name], prepare), "ANALYSIS_RECORD_INVALID"
    )


def _confirmed(case, saved):
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256

    if case == "source-list":
        plan = json.loads((saved / "dp" / "plan.json").read_text())
        plan.pop("sha256")
        plan["source"] = []
        return dict(plan, sha256=content_sha256(plan))
    return {"empty": {}, "list": [], "numbers": [1, 2]}[case]


@pytest.mark.parametrize("case", ["empty", "list", "numbers", "source-list"])
def test_malformed_confirmed_plan_is_a_typed_refusal(tmp_path, monkeypatch, saved, case):
    doc = _review(
        tmp_path,
        monkeypatch,
        saved,
        f"plan --input x.csv {ROLES} --confirmed-plan conf.json --output out",
        prepare=lambda: Path("conf.json").write_text(json.dumps(_confirmed(case, saved))),
    )
    assert doc["status"] == "error" and not Path("out").exists()
    assert "ANALYSIS_RECORD_INVALID" in [item.get("reason") for item in doc["diagnostics"]], doc["diagnostics"]


@pytest.mark.parametrize(
    "plan, reason",
    [
        ([], "PLAN_KIND_MISMATCH"),
        ({}, "PLAN_KIND_MISMATCH"),
        ({"schema": "timeseries-analysis-plan-v1", "status": "ready", "request": []}, "ANALYSIS_RECORD_INVALID"),
    ],
)
def test_malformed_run_plan_is_a_typed_refusal(tmp_path, monkeypatch, saved, plan, reason):
    doc = _review(
        tmp_path,
        monkeypatch,
        saved,
        "run --input x.csv --plan bad.json --output out",
        prepare=lambda: Path("bad.json").write_text(json.dumps(plan)),
    )
    assert doc["status"] == "error" and reason in [item.get("reason") for item in doc["diagnostics"]], doc


def test_manifest_replaced_after_verification(tmp_path, monkeypatch, saved):
    from ai4ts.cli import analyze_payloads

    original = analyze_payloads._collect_inspection

    def swap(*args):
        _seal("dr", "analysis.json", lambda meta: dict(meta, production_supported=True))
        return original(*args)

    monkeypatch.setattr(analyze_payloads, "_collect_inspection", swap)
    _refused(_review(tmp_path, monkeypatch, saved, "inspect --analysis dr", ["dr"]), "SOURCE_CHANGED")


def test_exported_view_removed_before_read_back(tmp_path, monkeypatch, saved):
    from ai4ts.cli import analyze_payloads

    original = analyze_payloads._collect_inspection

    def remove(*args):
        Path("view/view.json").unlink()
        return original(*args)

    monkeypatch.setattr(analyze_payloads, "_collect_inspection", remove)
    _refused(_review(tmp_path, monkeypatch, saved, "inspect --analysis br --output view", ["br"]), "SOURCE_CHANGED")


def test_failed_run_states_its_guidance_in_the_message(tmp_path, monkeypatch, saved):
    from ai4ts.analysis import artifacts

    monkeypatch.setattr(artifacts.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 1))
    doc = _review(tmp_path, monkeypatch, saved, "run --input x.csv --plan dp/plan.json --output out", ["dp"])
    (error,) = [item for item in doc["diagnostics"] if item["severity"] == "error"]
    # An unexplained worker failure is INTERNAL: its guidance is in the message, and it carries no fix.
    assert error["category"] == "INTERNAL" and "compute.stderr.log" in error["message"] and "fix" not in error


@pytest.mark.parametrize("change", [None, "late", "rehashed"])
def test_analysis_continuation_bound_to_current_bundle(tmp_path, monkeypatch, saved, change):
    from ai4ts import analysis
    from ai4ts.cli import analyze_payloads

    monkeypatch.chdir(tmp_path)
    args = _setup("run-baselines", saved)
    output = "--sensor 'load' = 2"
    args[args.index("out")] = output
    present = analyze_payloads.analyze_data
    compute = analysis.compare_baselines

    def replace_results(*args):
        verified = compute(*args)
        path = Path(output) / "results.json"
        results = json.loads(path.read_bytes())
        results["records"][0]["method"] = "different"
        path.write_text(json.dumps(results))
        marker = Path(output) / "complete.json"
        manifest = json.loads(marker.read_bytes())
        manifest["files"]["results.json"] = {"sha256": _digest(path), "bytes": path.stat().st_size}
        marker.write_text(json.dumps(manifest))
        return verified

    if change == "rehashed":
        monkeypatch.setattr(analysis, "compare_baselines", replace_results)

    def check_bundle(*args):
        if change == "late":
            (Path(output) / "complete.json").write_text("{}")
        return present(*args)

    monkeypatch.setattr(analyze_payloads, "analyze_data", check_bundle)
    result = CliRunner().invoke(cli, args)
    response = load_child(result.stdout)
    if change:
        assert result.exit_code == 1 and not response["next_steps"]
        reason = "SOURCE_CHANGED" if change == "late" else "ANALYSIS_RECORD_INVALID"
        assert response["diagnostics"][0]["reason"] == reason
        return
    (step,) = response["next_steps"]
    assert step["argv"] == ["ai4ts-cli", "analyze", "inspect", f"--analysis={output}", "--json"]
    assert step["requires_approval"] is False
    follow = CliRunner().invoke(cli, step["argv"][1:])
    assert follow.exit_code == 0 and not load_child(follow.stdout)["next_steps"]
