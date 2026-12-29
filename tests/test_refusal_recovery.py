"""Recoverable input mistakes at the producer and command boundaries."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.cli.agent_contract import diagnostic
from ai4ts.data_protocols.profiling.dataset import analyze_dataset
from ai4ts.evaluation import anomaly, sample_data


@pytest.mark.parametrize("command", ["version", "config set-key"])
def test_usage(command):
    result = CliRunner().invoke(cli, [*command.split(), "--json", "--typo"])
    item = json.loads(result.output)["diagnostics"][0]
    assert item["category"] == "USAGE" and not item["requires_approval"]
    assert f"ai4ts-cli {command} --help" in item["fix"]


@pytest.mark.parametrize(
    "task,count,reason",
    [
        ("classification", None, "TRAINING_CLASSES_INVALID"),
        ("clustering", None, "CLUSTER_COUNT_INVALID"),
        ("clustering", 100, "CLUSTER_COUNT_INVALID"),
        ("anomaly", None, "ANOMALY_RATE_INVALID"),
    ],
)
def test_manifest(tmp_path, task, count, reason):
    source = tmp_path / "source.json"
    np.save(tmp_path / "values.npy", np.ones((30, 4, 1)))
    data = {"values": "values.npy"}
    if task == "classification":
        data["labels"] = [1] * 30
    if task == "anomaly":
        data = {"mode": "point", "entities": {"a": {}}}
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError) as caught:
        if task == "anomaly":
            anomaly.build_plan(source, anomaly_rate=0.1)
        else:
            sample_data.create_plan(source, task, n_clusters=count)
    item = diagnostic(caught.value)
    assert item["reason"] == reason and item["fix"] and item["requires_approval"]


def test_missing_columns(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("flow\n1\n")
    with pytest.raises(ValueError) as caught:
        analyze_dataset(path, schema_mapping={"feature_cols": [f"level{i}" for i in range(30)]})
    item = diagnostic(caught.value)
    assert item["details"]["columns_total"] == 30
    assert len(item["details"]["columns"]) == 5
    assert "level0" in item["message"] and "30 total" in item["message"]


@pytest.mark.parametrize(
    "command,options,reason",
    [
        ("data plan", "--task anomaly_detection --anomaly-rate nan", "ANOMALY_RATE_INVALID"),
        ("analyze plan", "--kind diagnostics --expected-frequency hourly", "FREQUENCY_INVALID"),
        ("data temporal plan", "--mode regularize --frequency 1h --origin yesterday", "PLAN_OPTIONS_INVALID"),
    ],
)
def test_invalid_option(tmp_path, command, options, reason):
    source = tmp_path / "data.csv"
    source.write_text("time,flow\n" + "".join(f"2024-01-01 {i:02}:00:00,{i}\n" for i in range(24)))
    args = ["--input", str(source), "--output", str(tmp_path / "plan")]
    args += ["--features", "flow", "--timestamp", "time", "--timezone", "UTC"]
    result = CliRunner().invoke(cli, [*command.split(), *args, *options.split(), "--json"])
    item = json.loads(result.stdout)["diagnostics"][0]
    assert result.exit_code and item.get("reason") == reason and item.get("fix"), item
