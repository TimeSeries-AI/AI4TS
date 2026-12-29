"""Producing tests for the lifecycle and output-binding refusals."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

from click.testing import CliRunner

from ai4ts.cli import cli
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, fix_reference_problems

CASES = [
    ("OUTPUT_OCCUPIED", "rerun"),
    ("OUTPUT_OCCUPIED", "record"),
    ("PLAN_KIND_MISMATCH", "matching"),
    ("PLAN_KIND_MISMATCH", "matching_run"),
    ("PLAN_NOT_READY", "bound_or_unknown"),
]


def invoke(*args, code=1):
    args = list(map(str, args))
    result = CliRunner().invoke(cli, [*args, "--json"])
    assert result.exit_code == code, result.output
    return json.loads(result.stdout)


def test_lifecycle_producing_coverage():
    assert_producing_coverage(REGISTRY, CASES, ["lifecycle_confirmation"])


def test_output_occupied(tmp_path, monkeypatch):
    monkeypatch.setenv("TIMESERIESAI_HOME", str(tmp_path))
    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n")
    destination = tmp_path / "draft"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("unchanged")
    args = [
        "data",
        "temporal",
        "plan",
        "--input",
        source,
        "--mode",
        "normalize",
        "--timestamp",
        "clock",
        "--features",
        "x",
        "--output",
        destination,
    ]
    document = invoke(*args)
    primary = assert_produced(document, REGISTRY, "OUTPUT_OCCUPIED", "rerun", details={"output_kind": "temporal_plan"})
    assert primary["message"] == "The requested output destination already exists."
    assert sentinel.read_text() == "unchanged"
    assert set(destination.iterdir()) == {sentinel}
    assert not fix_reference_problems(document, {"ai4ts-cli": cli})


def test_an_occupied_record_is_refused_before_the_command_runs(tmp_path):
    source, record = tmp_path / "source.csv", tmp_path / "record.json"
    source.write_text("x\n1\n2\n")
    record.write_text("unchanged")
    document = invoke("data", "profile", "--input", source, "--record-output", record)
    assert_produced(document, REGISTRY, "OUTPUT_OCCUPIED", "record", details={"output_kind": "record"})
    assert record.read_text() == "unchanged"
    assert not fix_reference_problems(document, {"ai4ts-cli": cli})


def test_wrong_plan_kind(tmp_path, monkeypatch):
    monkeypatch.setenv("TIMESERIESAI_HOME", str(tmp_path))
    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2024-01-01T00:00:00Z,1\n")
    plan = tmp_path / "wrong.json"
    plan.write_text(json.dumps({"schema": "other-plan", "status": "ready"}))
    before = plan.read_bytes()
    output = tmp_path / "run"
    args = ["data", "temporal", "run", "--input", source, "--plan", plan, "--output", output]
    document = invoke(*args)
    assert_produced(document, REGISTRY, "PLAN_KIND_MISMATCH", "matching", details={"expected_kind": "temporal"})
    assert not output.exists() and plan.read_bytes() == before
    assert not fix_reference_problems(document, {"ai4ts-cli": cli})


def test_saved_nonready_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("TIMESERIESAI_HOME", str(tmp_path))
    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n")
    output = tmp_path / "draft"
    planned = invoke(
        "data",
        "temporal",
        "plan",
        "--input",
        source,
        "--mode",
        "regularize",
        "--timestamp",
        "clock",
        "--features",
        "x",
        "--output",
        output,
        code=0,
    )
    assert planned["status"] == "needs_input"
    plan = output / "plan.json"
    before = plan.read_bytes()
    target = tmp_path / "run"
    document = invoke("data", "temporal", "run", "--input", source, "--plan", plan, "--output", target)
    refused = assert_produced(document, REGISTRY, "PLAN_NOT_READY", "bound_or_unknown")
    assert refused["details"]["open_total"] == 1
    assert refused["details"]["open"][0]["reason"] == "GRID_FREQUENCY_UNDECLARED"
    assert plan.read_bytes() == before and not target.exists()
    assert not fix_reference_problems(document, {"ai4ts-cli": cli})


def test_sample_verifier_wrong_run(tmp_path):
    import pytest

    from ai4ts.data_protocols.preparation.registry import file_sha256
    from ai4ts.evaluation.receipts import write_json
    from ai4ts.evaluation.samples import verify_run
    from ai4ts.tsa_cli_core import from_error

    source = tmp_path / "source.json"
    source.write_text("{}")
    plan = tmp_path / "plan.json"
    write_json(plan, {"protocol": "classification"})
    write_json(tmp_path / "run.json", {"source": str(source)})
    write_json(
        tmp_path / "manifest.json",
        {
            "version": 2,
            "selection_status": "completed",
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(plan),
            "test_access": [],
            "test_attempt_version": 1,
            "artifacts": {"plan.json": file_sha256(plan)},
            "task": "classification",
            "classification_protocol": {},
        },
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError) as raised:
        verify_run(tmp_path, task="clustering")
    assert_produced(
        from_error(raised.value, "ai4ts-cli"),
        REGISTRY,
        "PLAN_KIND_MISMATCH",
        "matching_run",
        details={"expected_kind": "clustering", "plan_kind": "classification"},
    )
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
