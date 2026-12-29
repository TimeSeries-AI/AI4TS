"""Real frozen-selection and test-access refusal witnesses."""

import json
from pathlib import Path

from ai4ts.analysis.verify import verify_analysis
from ai4ts.evaluation import receipts
from ai4ts.evaluation.anomaly import build_plan, build_positions, score
from ai4ts.evaluation.tables import prediction_table
from tests.test_analysis_execution import csv, reseal, saved_bundle  # noqa: F401
from tests.test_anomaly_evaluation import source_for
from tests.test_forecast_evaluation import _receipt_run
from tests.test_round7b_fingerprints import _cli, _library
from tests.test_tsa_cli_reasons import REGISTRY, assert_producing_coverage


def test_frozen_producers(tmp_path):
    cases = set()

    def witness(call, reason, variant, details=None):
        pair = _library(call, reason, variant, details)
        if variant is not None:
            cases.add(pair)

    root = tmp_path / "run"
    root.mkdir()
    manifest_path = root / "manifest.json"
    for reader in (receipts.read_run, receipts.read_receipts):
        witness(lambda reader=reader: reader(root), "RUN_MANIFEST_MISSING", "restore", {"path": "manifest.json"})
    manifest = _receipt_run(root)
    manifest["version"] = 1
    receipts.write_json(manifest_path, manifest)
    for reader in (receipts.read_run, receipts.read_receipts):
        witness(
            lambda reader=reader: reader(root), "RUN_RECEIPT_LEGACY", "choice", {"version": 1, "required_version": 2}
        )
    for version in (3, "1", None, -1):
        manifest["version"] = version
        receipts.write_json(manifest_path, manifest)
        witness(
            lambda: receipts.read_receipts(root),
            "ANALYSIS_RECORD_INVALID",
            "restore",
            {"path": "manifest.json", "field": "version", "check": "unsupported_version"},
        )
    manifest.update(version=2, selection_status="incomplete")
    receipts.write_json(manifest_path, manifest)
    witness(lambda: receipts.read_receipts(root), "SELECTION_NOT_DONE", "blocked")
    receipts.write_json(root / "run.json", {"identity": {"budget_seconds": 30}, "commands": [["backtest", "select"]]})
    (root / "progress.jsonl").write_text(json.dumps({"budget_used_seconds": 10}) + "\n")
    for reader in (receipts.read_run, receipts.read_receipts):
        witness(lambda reader=reader: reader(root), "SELECTION_NOT_DONE", "resume")
    (root / "progress.jsonl").write_text(json.dumps({"budget_used_seconds": 30}) + "\n")
    witness(lambda: receipts.read_receipts(root), "SELECTION_NOT_DONE", "blocked")
    root = tmp_path / "attempts"
    root.mkdir()
    _receipt_run(root)
    witness(lambda: receipts.begin_test(root, mode="wrong"), "TEST_ATTEMPT_DECLARATION_INVALID", "recover")
    witness(
        lambda: receipts.begin_test(root, mode="first", reason="unexpected"),
        "TEST_ATTEMPT_DECLARATION_INVALID",
        "recover",
    )
    witness(lambda: receipts.begin_test(root, mode="retry"), "TEST_ATTEMPT_NOT_READY", None)
    witness(lambda: receipts.begin_test(root, mode="exploratory", reason="check"), "TEST_ATTEMPT_NOT_READY", None)
    attempt = receipts.begin_test(root, mode="first")
    witness(lambda: receipts.complete_test(root, attempt, {}), "CONFIRMATORY_RESULT_MISSING", "recover")
    witness(lambda: receipts.complete_test(root, {**attempt, "number": 5}, {}), "TEST_ATTEMPT_NOT_READY", None)
    receipts.fail_test(root, attempt, ValueError("failed before metrics"))
    witness(lambda: receipts.begin_test(root, mode="first"), "TEST_ATTEMPT_NOT_READY", "retry_allowed")
    attempt = receipts.begin_test(root, mode="retry")
    for name in receipts.TEST_ARTIFACTS:
        (root / name).write_text("{}")
    receipts.complete_test(root, attempt, {})
    witness(lambda: receipts.begin_test(root, mode="first"), "TEST_ALREADY_USED", "choice")
    attempt = receipts.begin_test(root, mode="exploratory", reason="check")
    witness(lambda: receipts.complete_test(root, attempt, {}), "TEST_ATTEMPT_NOT_READY", None)
    receipts.fail_test(root, attempt, ValueError("failed before metrics"))
    (root / "test.json").unlink()
    witness(lambda: receipts.read_receipts(root, test=True), "CONFIRMATORY_RESULT_MISSING", "recover")
    root = tmp_path / "cas"
    root.mkdir()
    _receipt_run(root)
    witness(
        lambda: receipts.commit_selection(root, {}, selector="test", prior_sha256="0" * 64),
        "SELECTION_CHANGED",
        "restore",
    )
    source = source_for(tmp_path, "point", n=1)
    plan = build_plan(source, quantile=0.75)
    tested, _ = build_positions(source, plan, "test")
    table = prediction_table(tested, [0, 2, 3, 1])
    witness(lambda: score(table, tested), "VALIDATION_THRESHOLD_MISSING", "used_or_unknown", {})
    assert_producing_coverage(REGISTRY, cases, ["frozen_selection_test_access"])


def test_frozen_bundle_both_modes(saved_bundle):  # noqa: F811
    verify_analysis(saved_bundle)
    path = saved_bundle / "results.json"
    result = json.loads(path.read_text())
    result["records"][0]["validation"] = None
    receipts.write_json(path, result)
    reseal(saved_bundle)
    details = {"check": "validation_evidence"}
    _library(lambda: verify_analysis(saved_bundle), "SELECTION_CHANGED", "restore", details)
    _cli(["analyze", "inspect", "--analysis", saved_bundle], "SELECTION_CHANGED", "restore", 1, details)


def test_frozen_ast_coverage():
    from tests.round7b_frozen_coverage import snapshot
    from tests.test_tsa_cli_reasons import PACKAGE, core, coverage_problems

    actual, required = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_frozen_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "frozen_selection_test_access" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path


def test_read_only_recovery_evidence(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    manifest = _receipt_run(root)
    manifest.update(selection_status="incomplete")
    receipts.write_json(root / "manifest.json", manifest)
    assert not receipts.selection_resume_allowed(root, manifest)
    receipts.write_json(root / "run.json", {"identity": {"budget_seconds": 30}, "commands": [["backtest", "select"]]})
    (root / "progress.jsonl").write_text(json.dumps({"budget_used_seconds": 10}) + "\n")
    before = receipts.artifact_hashes(root)
    assert receipts.selection_resume_allowed(root, manifest)
    assert before == receipts.artifact_hashes(root)

    manifest["selection_status"] = "completed"
    manifest["artifacts"] = receipts.artifact_hashes(root, ("manifest.json",))
    receipts.write_json(root / "manifest.json", manifest)
    attempt = receipts.begin_test(root, mode="first")
    receipts.fail_test(root, attempt, RuntimeError("Failed before metrics."))
    manifest = receipts.read_json(root / "manifest.json")
    before = (root / "manifest.json").read_bytes()
    _, state = receipts.inspect_test_state(root, manifest)
    assert state["retry_allowed"] and not state["used"]
    assert (root / "manifest.json").read_bytes() == before
    journal = root / ".selection-commit.json"
    journal.write_text("Unsettled selection commit.")
    assert receipts.inspect_test_state(root, manifest) == (None, None)
    assert journal.read_text() == "Unsettled selection commit."
    assert (root / "manifest.json").read_bytes() == before
