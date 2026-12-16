"""The no-grid recovery comes from a live projection, never a saved command or a source limit."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from shlex import join

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli, json_output
from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.data_protocols.preparation import ingestion_plans
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.data_protocols.temporal import plans, time_basis
from ai4ts.tsa_cli_core import load_child

PARENT = "--sensor's records"
ROLES = ["--sample-id", "meter", "--timestamp", "time", "--features=--load", "--label", "alert", "--timezone", "UTC"]
GRID = ["--frequency", "30min", "--origin", "epoch", "--grid-mode", "aggregate", "--reducers=--load=mean"]


@pytest.fixture
def result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path("sensors.csv")
    source.write_text("time,meter,--load,alert\n2024-01-01T00:00:00Z,a,10,0\n2024-01-01T01:00:00Z,a,15,0\n")
    compose_sources([source], output=PARENT, timestamp_column="time", sample_id="meter")
    return Path(PARENT).absolute()


def _request(*parent):
    args = ["data", "time-basis", *parent, *ROLES, *GRID, "--record-output", "record.json", "--json"]
    reply = CliRunner().invoke(cli, args)
    assert reply.exit_code == 1, reply.output
    response = load_child(reply.stdout)
    assert response["status"] == "error" and response["next_steps"] == []
    record = json.loads(Path("record.json").read_bytes())
    assert all("fix_commands" not in entry for entry in record["diagnostics"])
    digest = record.pop("sha256")
    assert digest == content_sha256(record)
    assert all("fix_commands" not in d for d in response["diagnostics"] if d["severity"] != "error")
    return [d for d in response["diagnostics"] if d["severity"] == "error"], record


@pytest.mark.parametrize(
    "budget", ["output_rows", "feature_cells", "contribution_references", "source_cells", "output_bytes"]
)
def test_grid_projection_has_one_approval_gated_retry(result, monkeypatch, budget):
    if budget == "source_cells":
        # Grid requires 12 cells; the existing CSV has only 8.
        monkeypatch.setattr(plans, "MAX_SOURCE_CELLS", 8)
    elif budget == "output_bytes":
        monkeypatch.setattr(plans, "MAX_DERIVED_CSV_BYTES", 1)
    else:
        monkeypatch.setitem(plans.LIMITS, budget, 1)
    (diagnostic,), record = _request(f"--result={PARENT}")
    assert diagnostic["details"]["limit"] == budget
    assert diagnostic["requires_approval"] is True
    (retry,) = diagnostic.pop("fix_commands")
    assert record["diagnostics"] == [diagnostic]
    assert retry["requires_approval"] is True
    assert retry["argv"] == ["ai4ts-cli", "data", "time-basis", f"--result={PARENT}", *ROLES, "--json"]
    # The historical display string is deliberately not the machine vector.
    assert record["next_steps"] == [
        join(
            [
                "ai4ts-cli",
                "data",
                "time-basis",
                "--result",
                PARENT,
                "--sample-id",
                "meter",
                "--timestamp",
                "time",
                "--features",
                "--load",
                "--label",
                "alert",
                "--timezone",
                "UTC",
                "--json",
            ]
        )
    ]
    replay = CliRunner().invoke(cli, retry["argv"][1:])
    assert replay.exit_code == 0, replay.output
    assert load_child(replay.stdout)["status"] == "ok"


def test_raw_source_budget_keeps_historical_hint_but_no_retry(result, monkeypatch):
    monkeypatch.setattr(ingestion_plans, "MAX_SOURCE_CELLS", 7)
    (diagnostic,), record = _request("--input", str(result / "data.csv"))
    assert diagnostic["details"]["limit"] == "source_cells"
    assert record["next_steps"] and record["diagnostics"] == [diagnostic]
    assert "fix_commands" not in diagnostic


@pytest.mark.parametrize("path", ["result.json", "data.csv", "../sensors.csv"])
def test_grid_retry_requires_current_result_after_record_write(result, monkeypatch, path):
    monkeypatch.setitem(plans.LIMITS, "output_rows", 1)
    summarize = json_output.summarize

    def changed(*args, **kwargs):
        payload = summarize(*args, **kwargs)
        with (result / path).open("ab") as target:
            target.write(b"\n")
        return payload

    monkeypatch.setattr(json_output, "summarize", changed)
    (diagnostic,), record = _request("--input", str(result / "data.csv"))
    assert record["next_steps"] and record["diagnostics"] == [diagnostic]
    assert "fix_commands" not in diagnostic


@pytest.mark.parametrize("fault", ["unverified", "different_measurement", "competing_error"])
def test_grid_retry_needs_the_only_exact_live_refusal(result, monkeypatch, fault):
    monkeypatch.setitem(plans.LIMITS, "output_rows", 1)
    preview = time_basis.preview_time_basis

    def changed(*args, **kwargs):
        value = preview(*args, **kwargs)
        entry = value["diagnostics"][0]
        if fault == "unverified":
            kwargs["_scan"].verified = False
        elif fault == "different_measurement":
            entry["details"]["measured"] += 1
        else:
            value["diagnostics"].append(dict(entry))
        return value

    monkeypatch.setattr(time_basis, "preview_time_basis", changed)
    diagnostics, record = _request("--input", str(result / "data.csv"))
    assert record["next_steps"] and record["diagnostics"] == diagnostics
    assert all("fix_commands" not in entry for entry in diagnostics)


def test_nested_competing_blocker_survives_first_refusal_projection(result, monkeypatch):
    monkeypatch.setitem(plans.LIMITS, "output_rows", 1)
    plan = time_basis.create_temporal_plan

    def competing(*args, **kwargs):
        value = plan(*args, **kwargs)
        value["diagnostics"].append(dict(value["diagnostics"][0]))
        return value

    monkeypatch.setattr(time_basis, "create_temporal_plan", competing)
    (diagnostic,), record = _request("--input", str(result / "data.csv"))
    assert record["next_steps"] and record["diagnostics"] == [diagnostic]
    assert "fix_commands" not in diagnostic


def test_no_grid_retry_for_raw_csv(result, monkeypatch):
    monkeypatch.setitem(plans.LIMITS, "output_rows", 1)
    (diagnostic,), record = _request("--input", str(result.parent / "sensors.csv"))
    assert diagnostic["details"]["limit"] == "output_rows"
    assert not record.get("next_steps")
    assert "fix_commands" not in diagnostic
