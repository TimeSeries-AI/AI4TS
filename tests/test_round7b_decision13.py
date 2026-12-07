"""First actual refusal from read-only result inspection."""

import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.registry import file_sha256
from tests import test_merge, test_reshape, test_temporal_preprocessing
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


@pytest.mark.parametrize("kind", ["temporal", "reshape", "merge"])
@pytest.mark.parametrize("fault", ["missing", "digest", "binding", "record"])
def test_first_verifier_failure(tmp_path, kind, fault):
    if kind == "temporal":
        _, root, _, _ = test_temporal_preprocessing.execute(
            tmp_path,
            test_temporal_preprocessing.source(
                tmp_path, "001,2024-01-01T00:00:00Z,1,2,k\n001,2024-01-01T01:00:00Z,3,4,k\n"
            ),
            mode="regularize",
            frequency="1h",
        )
    elif kind == "reshape":
        path = test_reshape.source(tmp_path, "001,2024-01-01T00:00:00Z,a,1,k\n001,2024-01-01T00:00:00Z,b,2,k\n")
        _, root, _, _ = test_reshape.execute(tmp_path, path)
    else:
        root = tmp_path / "merged"
        assert test_merge.api().run_merge(test_merge.plan(test_merge.sources(tmp_path)), root)["status"] == "success"
    saved_path = root / "result.json"
    saved = json.loads(saved_path.read_text())
    if fault == "missing":
        del saved["files"]["report.md"]
        reason, variant = "ANALYSIS_ARTIFACT_MISSING", "restore"
    elif fault == "digest":
        with (root / "data.csv").open("a") as stream:
            stream.write("\n")
        reason, variant = "ARTIFACT_DIGEST_MISMATCH", "recover"
    elif fault == "record":
        target = root / "plan.json"
        target.write_text("{")
        saved["files"]["plan.json"] = file_sha256(target)
        reason, variant = "ANALYSIS_RECORD_INVALID", "restore"
    else:
        target = root / "lineage.jsonl"
        rows = target.read_text().splitlines()
        row = json.loads(rows[0])
        row["row"] = 999
        rows[0] = json.dumps(row)
        target.write_text("\n".join(rows) + "\n")
        saved["files"]["lineage.jsonl"] = file_sha256(target)
        reason, variant = "ANALYSIS_BINDING_MISMATCH", "restore"
    saved_path.write_text(json.dumps(saved))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    args = ["data", "inspect", "--result", str(root)]
    human = CliRunner().invoke(cli, args)
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert human.exit_code == machine.exit_code == 1, (human.output, machine.output, machine.exception)
    response = json.loads(machine.stdout)
    assert len(response["diagnostics"]) == 1
    assert_produced(response, REGISTRY, reason, variant)
    assert "checks" not in response["data"]
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["malformed", "unsupported", "absent", "denied"])
def test_named_result_manifest_refusal(tmp_path, monkeypatch, fault):
    from pathlib import Path

    from ai4ts.derived_sources import result_manifest

    manifest = tmp_path / "result.json"
    if fault != "absent":
        manifest.write_text("{" if fault == "malformed" else '{"schema": "unsupported"}')
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    if fault == "denied":
        original = Path.open

        def denied(path, *args, **kwargs):
            if path == manifest:
                raise PermissionError(13, "Permission denied", str(path))
            return original(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", denied)
            assert result_manifest(tmp_path) is None
            human = CliRunner().invoke(cli, ["data", "inspect", "--result", str(tmp_path)])
            machine = CliRunner().invoke(cli, ["data", "inspect", "--result", str(tmp_path), "--json"])
    else:
        human = CliRunner().invoke(cli, ["data", "inspect", "--result", str(tmp_path)])
        machine = CliRunner().invoke(cli, ["data", "inspect", "--result", str(tmp_path), "--json"])
    assert human.exit_code == machine.exit_code == 1, (human.output, machine.output, machine.exception)
    reply = json.loads(machine.stdout)
    if fault == "denied":
        assert_produced(reply, REGISTRY, "FILE_INACCESSIBLE", "restore_access", details={"path": "result.json"})
    else:
        assert_produced(
            reply, REGISTRY, "DECLARATION_INVALID", "recover", details={"field": "result_kind", "path": "result.json"}
        )
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
