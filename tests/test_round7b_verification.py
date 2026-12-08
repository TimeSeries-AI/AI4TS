"""Real replay refusals, with unchanged artifacts and both CLI modes."""

import json
from pathlib import Path

import pytest

from ai4ts.analysis import artifacts as a
from ai4ts.analysis.verify import inspect_analysis, verify_analysis
from ai4ts.tsa_cli_core import from_error
from tests.test_analysis_execution import (
    csv,  # noqa: F401 - fixture
    reseal,
    saved_bundle,  # noqa: F401 - fixture
)
from tests.test_round7b_fingerprints import _cli
from tests.test_tsa_cli_reasons import PACKAGE, REGISTRY, assert_produced, assert_producing_coverage

CASES = [
    ("missing", "ANALYSIS_ARTIFACT_MISSING", "restore", "file_missing"),
    ("unsafe", "ANALYSIS_FILE_UNSAFE", "restore", "path_escape"),
    ("binding", "ANALYSIS_BINDING_MISMATCH", "restore", "kind"),
    ("repeated_call", "ANALYSIS_CALL_ORDER_INVALID", None, "repeated_call"),
    ("call_kind", "ANALYSIS_CALL_ORDER_INVALID", None, "forecast_call_kind"),
    ("record", "ANALYSIS_RECORD_INVALID", "restore", "schema_status"),
    ("view", "ANALYSIS_VIEW_INVALID", "selector", None),
    ("oversized", "RESOURCE_LIMIT_EXCEEDED", "artifact_limit", None),
]


@pytest.mark.parametrize(("fault", "reason", "variant", "check"), CASES)
def test_verification_producer(saved_bundle, fault, reason, variant, check):  # noqa: F811 - fixture
    root = saved_bundle
    args = ["analyze", "inspect", "--analysis", root]
    if fault == "missing":
        (root / "report.md").unlink()
    elif fault == "unsafe":
        complete = a.read_json(root / "complete.json")
        complete["files"]["../outside"] = {"bytes": 0, "sha256": "0" * 64}
        a.write_json(root / "complete.json", complete)
    elif fault == "binding":
        meta = a.read_json(root / "analysis.json")
        meta["kind"] = "diagnostics"
        a.write_json(root / "analysis.json", meta)
        reseal(root)
    elif fault in ("repeated_call", "call_kind"):
        ledger = root / "calls.jsonl"
        lines = ledger.read_text().splitlines()
        if fault == "repeated_call":
            index = next(i for i, line in enumerate(lines) if json.loads(line)["operation"] == "selection")
            lines.insert(index + 1, lines[index])
        else:
            row = json.loads(lines[0])
            row["operation"] = "statistical_estimation"
            lines[0] = json.dumps(row)
        ledger.write_text("\n".join(lines) + "\n")
        reseal(root)
    elif fault == "record":
        complete = a.read_json(root / "complete.json")
        complete["schema"] = "unsupported"
        a.write_json(root / "complete.json", complete)
    elif fault == "view":
        args += ["--view", "feature"]
    elif fault == "oversized":
        with (root / "report.md").open("ab") as stream:
            stream.truncate(32 * 1024 * 1024 + 1)

    before = {p.relative_to(root): a.sha(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError) as caught:
        if fault == "view":
            inspect_analysis(root, "feature")
        else:
            verify_analysis(root)
    diagnostic = assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, reason, variant)
    if check is not None:
        assert diagnostic["details"]["check"] == check
    _cli(args, reason, variant, 1, diagnostic.get("details"))
    assert before == {p.relative_to(root): a.sha(p) for p in root.rglob("*") if p.is_file()}


def test_verification_producing_coverage():
    assert_producing_coverage(
        REGISTRY, {(r, v) for _, r, v, _ in CASES if r != "RESOURCE_LIMIT_EXCEEDED"}, ["verification_findings"]
    )


def test_verification_ast_coverage():
    from tests.round7b_verification_coverage import snapshot

    actual, _ = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_verification_sites.json").read_text())
    assert {row[2] for rows in actual.values() for row in rows} == {
        name for name, entry in REGISTRY["reasons"].items() if "verification_findings" in entry["groups"]
    }
