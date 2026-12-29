"""Machine-readable CLI summaries retain their full evidence on disk."""

import json
import warnings
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.tsa_cli_core import load_child


def invoke(*args, code=0):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert result.exit_code == code, result.output[-2000:]
    assert len(result.stdout_bytes) <= 8192
    response = json.loads(result.stdout)
    assert response["schema"] == "tsa-cli/1"
    if response["complete"] is False:
        response = load_child(result.stdout)  # machine data are whole; a large response's are in its detail file
    reply = response["data"]
    if "payloads" in response:
        # An active command lists its files with their identity (round 8 §6.1).
        assert response["payloads"] == 1
        for artifact in reply.get("artifacts", []):
            path = Path(artifact["path"]["path"])
            assert artifact["exists"] and artifact["bytes"] == path.stat().st_size
            assert file_sha256(path) == artifact["sha256"]
        if response["command"] in ("data profile", "data time-basis"):
            assert response["status"] == ("error" if code else "ok")
            assert all(item["role"] == "record" and item["usable"] for item in reply.get("artifacts", []))
        return reply, result
    assert {"status", "errors", "notices", "artifacts"} <= reply.keys()
    for artifact in reply["artifacts"].values():
        assert file_sha256(artifact["path"]) == artifact["sha256"]
    return reply, result


@pytest.mark.parametrize("entities,steps", [(2, 12), (150, 48), (2, 1500)])
def test_time_preview_summary_preserves_full_detail(tmp_path, entities, steps):
    source = tmp_path / "series.csv"
    with source.open("w") as stream:
        stream.write("SAMPLE_ID,TIMESTAMP,x\n")
        for entity in range(entities):
            for step in range(steps):
                stream.write(f"{entity},2024-01-{step // 60 + 1:02}T00:{step % 60:02}:00Z,{step}\n")
    path = tmp_path / "preview.json"
    summary, _ = invoke(
        "data",
        "time-basis",
        "--input",
        source,
        "--sample-id",
        "SAMPLE_ID",
        "--timestamp",
        "TIMESTAMP",
        "--features",
        "x",
        "--frequency",
        "1min",
        "--record-output",
        path,
    )
    assert summary["entity_count"] == entities
    assert summary["source"]["rows"] == entities * steps
    assert summary["grid"]["frequency_ns"] == 60_000_000_000
    grid_rows = ((steps - 1) // 60 * 1440 + (steps - 1) % 60 + 1) * entities
    assert summary["grid"]["output_rows"] == grid_rows
    assert summary["grid"]["features"][0]["missing_rate"] == pytest.approx(1 - entities * steps / grid_rows)
    assert "times_ns" not in summary["entities"][0]
    detail = json.loads(path.read_bytes())
    assert detail["schema"] == "timeseries-time-preview-v1"
    assert len(detail["entities"]) == entities
    assert len(detail["entities"][-1]["times_ns"]) == steps
    assert summary["artifacts"][0]["path"]["path"] == str(path)


def test_profile_machine_data_are_whole_and_stdout_is_json_only(tmp_path, monkeypatch):
    from ai4ts.data_protocols import profile as profile_module

    analyze = profile_module.analyze_dataset

    def noisy_analyze(*args, **kwargs):
        print("this diagnostic belongs on stderr")
        for _ in range(2):
            warnings.warn("repeated diagnostic", UserWarning)
        return analyze(*args, **kwargs)

    monkeypatch.setattr(profile_module, "analyze_dataset", noisy_analyze)
    source = tmp_path / "wide.csv"
    source.write_text(
        "SAMPLE_ID,"
        + ",".join(f"x{i}" for i in range(100))
        + "\n"
        + "".join(f"{entity}," + "1," * 99 + "1\n" for entity in range(200))
    )
    path = tmp_path / "profile.json"
    summary, result = invoke("data", "profile", "--input", source, "--sample-id", "SAMPLE_ID", "--record-output", path)
    assert summary["dataset_stats"]["n_features"] == 100
    assert summary["dataset_stats"]["n_samples"] == 200
    profiles = {row["column"]: row["profile"] for row in summary["columns"] if "profile" in row}
    assert len(profiles) == 100
    assert profiles["x0"]["feature_type"] == "numeric"
    assert profiles["x0"]["value_domain"]["constant"] is True
    assert profiles["x0"]["missing_rate"] == 0
    assert json.loads(path.read_bytes())["dataset_stats"]["per_feature_missing_rate"]["x99"] == 0
    assert "this diagnostic belongs on stderr" in result.stderr
    assert result.stderr.count("UserWarning: repeated diagnostic") == 1
    data, failure = invoke("data", "profile", "--input", source, "--record-output", path, code=1)
    assert data == {} and load_child(failure.stdout)["diagnostics"][0]["severity"] == "error"


def test_plan_summary_agrees_with_fresh_plan(tmp_path):
    source = tmp_path / "series.csv"
    source.write_text("x\n" + "".join(f"{step}\n" for step in range(100)))
    folder = tmp_path / "plan output"
    args = (
        "data",
        "plan",
        "--input",
        source,
        "--task",
        "imputation",
        "--features",
        "x",
        "--split-policy",
        "row_order",
        "--window-size",
        "2",
        "--output",
        folder,
    )
    summary, result = invoke(*args)
    path = folder / "plan.json"
    plan = json.loads(path.read_bytes())
    assert summary["windows"] == {role: facts["windows"] for role, facts in plan["preview"].items()}
    assert summary["plan_sha256"] == plan["sha256"]
    assert f"'{path}'" in json.loads(result.stdout)["next_steps"][0]["command"]
    source.unlink()
    inspected, _ = invoke("data", "plan-summary", "--plan", path)
    assert inspected["windows"] == summary["windows"]
    identity = [
        {key: item[key] for key in ("path", "sha256", "bytes")}
        for reply in (inspected, summary)
        for item in reply["artifacts"]
        if item["role"] == "plan"
    ]
    assert identity[0] == identity[1]
    path.write_text(json.dumps(dict(plan, status="blocked")))
    _, result = invoke("data", "plan-summary", "--plan", path, code=1)
    assert json.loads(result.stdout)["diagnostics"][0]["reason"] == "PLAN_CHANGED"


def test_json_usage_errors_are_bounded():
    unknown = "--" + "é" * 6000
    result = CliRunner().invoke(cli, ["data", "time-basis", unknown, "--json"])
    assert result.exit_code == 2
    assert len(result.stdout_bytes) <= 8192
    response = json.loads(result.stdout)
    assert response["status"] == "error"
    assert response["complete"] is False
    full = json.loads(Path(response["detail"]["path"]).read_bytes())
    assert full["diagnostics"][0]["category"] == "USAGE"
    assert unknown in full["diagnostics"][0]["message"]


def test_capabilities_detail_available(tmp_path):
    path = tmp_path / "methods.json"
    reply, _ = invoke("analyze", "capabilities", "--record-output", path)
    assert reply["methods"]
    (record,) = reply["artifacts"]
    assert record["role"] == "record" and record["path"] == {"path": str(path), "base": "absolute"}
    assert json.loads(Path(path).read_bytes())["methods"]


def test_detail_output_is_the_full_response(tmp_path):
    path = tmp_path / "response.json"
    result = CliRunner().invoke(cli, ["analyze", "capabilities", "--detail-output", str(path)])
    printed = json.loads(result.stdout)
    full = json.loads(path.read_bytes())
    assert result.exit_code == 0
    assert full["schema"] == "tsa-cli/1" and full["complete"] is True
    assert printed["detail"]["path"] == str(path)
    assert printed["detail"]["sha256"] == file_sha256(path)
    again = CliRunner().invoke(cli, ["analyze", "capabilities", "--detail-output", str(path)])
    refusal = json.loads(again.stdout)["diagnostics"][0]
    assert again.exit_code == 1
    assert (refusal["category"], refusal["reason"]) == ("STATE", "DETAIL_OUTPUT_OCCUPIED")
