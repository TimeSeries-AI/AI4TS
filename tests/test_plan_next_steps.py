"""Only verified, representable choices from this data plan can offer an executable prerequisite."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from tests.test_plan_payloads import READY, SERIES
from tests.test_result_payloads import saved  # noqa: F401
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

GRID = ["--time-basis", "regular_grid", "--frequency", "30min", "--time-confirmation", "Confirmed-gaps"]


def invoke(*args, code=0):
    result = CliRunner().invoke(cli, ["data", *args, "--json"])
    assert result.exit_code == code, result.output
    return json.loads(result.stdout)


def preparation(response, variant):
    assert response["status"] == "error" and response["next_steps"] == []
    assert response["data"]["stage"] == "needs_preparation"
    (entry,) = [item for item in response["diagnostics"] if item["severity"] == "error"]
    diagnostic = dict(entry)
    commands = diagnostic.pop("fix_commands", None)
    assert_produced(diagnostic, REGISTRY, "TIME_GRID_PREPARATION_REQUIRED", variant)
    if variant == "manual":
        assert commands is None and diagnostic["requires_approval"] is True
        return None
    (step,) = commands
    assert diagnostic["requires_approval"] is step["requires_approval"] is False
    return step["argv"]


@pytest.mark.parametrize(
    ("kind", "source", "roles"),
    [
        ("c", ["--result", "parent"], ["--timestamp", "time", "--features", "y,x"]),
        ("r", ["--input", "parent/data.csv"], ["--timestamp", "time", "--features", "a,b"]),
        ("m", ["--result", "parent"], ["--sample-id", "id", "--timestamp", "time", "--features", "a,b"]),
        ("t", ["--result", "parent"], None),
        ("t", ["--input", "parent/data.csv"], None),
    ],
)
def test_verified_parent(tmp_path, monkeypatch, saved, kind, source, roles):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    shutil.copytree(saved / kind, "parent")
    declared = ["--features", "y, x"] if kind == "c" else []
    response = invoke("plan", *source, *declared, "--output", "out", "--task", "imputation", *GRID, code=1)
    if kind == "t":
        preparation(response, "manual")  # the temporal run shares an internal slot with a composition
        return
    parent = str(tmp_path / "parent") if source[0] == "--input" else "parent"
    argv = preparation(response, "prepare")
    assert argv == [
        "ai4ts-cli",
        "data",
        "temporal",
        "plan",
        "--mode",
        "regularize",
        "--result",
        parent,
        *roles,
        "--frequency",
        "30min",
        "--origin",
        "epoch",
        "--output",
        "temporal-plan",
        "--json",
    ]
    assert invoke(*argv[2:-1])["data"]["stage"] == "ready"
    assert "fix_commands" not in Path("out/plan.json").read_text()


def test_flag_shaped_literals_and_pending_detail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("--result").write_text(SERIES.replace("time,y,x", "--output,--json,x"))
    args = ["--input=--result", "--timestamp=--output", "--features=--json, x", "--task", "imputation"]
    response = invoke("plan", *args, *GRID, "--detail-output", "temporal-plan", "--output", "ingestion", code=1)
    argv = preparation(response, "prepare")
    assert argv == [
        "ai4ts-cli",
        "data",
        "temporal",
        "plan",
        "--mode",
        "regularize",
        "--input=--result",
        "--timestamp=--output",
        "--features=--json,x",
        "--frequency",
        "30min",
        "--origin",
        "epoch",
        "--output",
        "temporal-plan-2",
        "--json",
    ]
    assert invoke(*argv[2:-1])["data"]["stage"] == "ready"


def test_plan_inspection_only_when_ready(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    response = invoke("plan", *READY.split(), "--output", "my plan")
    (step,) = response["next_steps"]
    assert step["argv"] == [
        "ai4ts-cli",
        "data",
        "plan-summary",
        "--plan",
        str(tmp_path / "my plan/plan.json"),
        "--json",
    ]
    assert step["requires_approval"] is False and step["why"]
    assert invoke(*step["argv"][2:-1])["next_steps"] == []
    asking = invoke("plan", "--input", "source.csv", "--task", "forecasting", "--output", "ask")
    assert asking["status"] == "needs_input" and not asking["next_steps"]
    failed = invoke("plan", *READY.split(), "--output", "my plan", code=1)
    assert not failed["next_steps"]


def test_changed_source_cannot_draft_a_new_transformation(tmp_path, monkeypatch):
    from ai4ts.data_protocols.preparation import plan_files

    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    write = plan_files.write_ingestion_plan

    def change(*args, **kwargs):
        output = write(*args, **kwargs)
        Path("source.csv").write_text(SERIES.replace(",0,0", ",1,1"))
        return output

    monkeypatch.setattr(plan_files, "write_ingestion_plan", change)
    response = invoke("plan", *READY.split(), *GRID, "--output", "out", code=1)
    assert not response["next_steps"] and not any("fix_commands" in item for item in response["diagnostics"])


@pytest.mark.parametrize(
    ("features", "drops", "reducers"),
    [
        (["x,y"], None, None),
        (["x"], ["fault,code"], None),
        (["x=y"], None, {"x=y": "sum"}),
        (["x"], None, {"x": "last,y=mean"}),
    ],
)
def test_nonrepresentable_names(features, drops, reducers):
    from ai4ts.cli.plan_steps import _options

    mode = "aggregate" if reducers else "regularize"
    grid = {"frequency": "1h", "drop_columns": drops, "reducers": reducers}
    choice = {"operation": "temporal", "mode": mode, "grid": grid}
    roles = {"timestamp_col": "time", "feature_cols": features}
    assert _options(choice, roles) is None


@pytest.mark.parametrize("column", ["maintenance code", "maintenance,code"])
def test_saved_grid_preserves_or_withholds_drop_column(tmp_path, monkeypatch, column):
    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES.replace("time,y,x", f'time,y,"{column}"'))
    selection = {
        "kind": "regular_grid",
        "reason": "Confirmed two-hour averages",
        "impact_acknowledged": True,
        "grid": {"frequency": "2h", "mode": "aggregate", "reducers": {"y": "mean"}, "drop_columns": [column]},
    }
    Path("choice.json").write_text(json.dumps(selection))
    args = ["--input", "source.csv", "--task", "imputation", "--timestamp", "time", "--features", "y"]
    response = invoke("plan", *args, "--time-selection", "choice.json", "--output", "out", code=1)
    if "," in column:
        preparation(response, "manual")
        return
    argv = preparation(response, "prepare")
    assert argv == [
        "ai4ts-cli",
        "data",
        "temporal",
        "plan",
        "--mode",
        "aggregate",
        "--input",
        "source.csv",
        "--timestamp",
        "time",
        "--features",
        "y",
        "--frequency",
        "2h",
        "--reducers",
        "y=mean",
        "--drop-columns",
        column,
        "--output",
        "temporal-plan",
        "--json",
    ]
    assert invoke(*argv[2:-1])["data"]["stage"] == "ready"


def test_normalization_keeps_timezone_and_skips_occupied_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES.replace("Z,", ","))
    Path("temporal-plan-2").symlink_to("missing")
    args = ["--time-basis", "observation_index", "--time-confirmation", "Confirmed", "--timezone", "UTC"]
    response = invoke("plan", *READY.split(), *args, "--output", "temporal-plan", code=1)
    argv = preparation(response, "prepare")
    assert argv == [
        "ai4ts-cli",
        "data",
        "temporal",
        "plan",
        "--mode",
        "normalize",
        "--input",
        "source.csv",
        "--timestamp",
        "time",
        "--features",
        "y,x",
        "--timezone",
        "UTC",
        "--output",
        "temporal-plan-3",
        "--json",
    ]
    assert invoke(*argv[2:-1])["data"]["stage"] == "ready"


def test_swapped_verified_parent_does_not_fall_back_to_raw_input(tmp_path, monkeypatch, saved):  # noqa: F811
    from ai4ts.data_protocols.preparation import plan_files

    monkeypatch.chdir(tmp_path)
    shutil.copytree(saved / "c", "parent")
    write = plan_files.write_ingestion_plan

    def change(*args, **kwargs):
        output = write(*args, **kwargs)
        receipt = Path("parent/result.json")
        receipt.write_text(receipt.read_text() + " ")
        return output

    monkeypatch.setattr(plan_files, "write_ingestion_plan", change)
    response = invoke(
        "plan",
        "--input",
        "parent/data.csv",
        "--features",
        "y,x",
        "--task",
        "imputation",
        "--output",
        "out",
        *GRID,
        code=1,
    )
    preparation(response, "manual")


@pytest.mark.parametrize("kind", ["composition", "reshape", "merge"])
def test_parent_replay_files_cannot_change_after_plan_write(tmp_path, monkeypatch, saved, kind):  # noqa: F811
    from ai4ts.data_protocols.preparation import plan_files

    monkeypatch.chdir(tmp_path)
    if kind == "composition":
        Path("source.csv").write_text(SERIES)
        invoke(
            "compose", "--input", "source.csv", "--timestamp-column", "time", "--single-series", "--output", "parent"
        )
        lost = Path("source.csv")
        declared = ["--features", "y,x"]
    else:
        shutil.copytree(saved / ("r" if kind == "reshape" else "m"), "parent")
        lost = Path("parent/plan.json")
        declared = []
    assert lost.is_file()
    outputs = [Path("parent/result.json"), Path("parent/data.csv")]
    original = [path.read_bytes() for path in outputs]
    write = plan_files.write_ingestion_plan

    def change(*args, **kwargs):
        output = write(*args, **kwargs)
        lost.unlink()
        return output

    monkeypatch.setattr(plan_files, "write_ingestion_plan", change)
    response = invoke("plan", "--result", "parent", *declared, "--task", "imputation", "--output", "out", *GRID, code=1)
    preparation(response, "manual")
    assert [path.read_bytes() for path in outputs] == original


@pytest.mark.parametrize("mutation", ["missing", "resealed", "symlink"])
@pytest.mark.parametrize("needs_preparation", [False, True])
def test_changed_written_plan_withholds_commands(tmp_path, monkeypatch, mutation, needs_preparation):
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256
    from ai4ts.data_protocols.preparation import plan_files

    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    write = plan_files.write_ingestion_plan

    def change(*args, **kwargs):
        output = write(*args, **kwargs)
        plan = output / "plan.json"
        if mutation == "missing":
            plan.unlink()
        elif mutation == "resealed":
            value = json.loads(plan.read_text())
            value.pop("sha256")
            value["unresolved"].append("Not the plan this invocation wrote.")
            value["sha256"] = content_sha256(value)
            plan.write_text(json.dumps(value))
        else:
            plan.rename(plan.with_name("replacement.json"))
            plan.symlink_to("replacement.json")
        return output

    monkeypatch.setattr(plan_files, "write_ingestion_plan", change)
    args = [*READY.split(), *(GRID if needs_preparation else []), "--output", "out"]
    response = invoke("plan", *args, code=1)
    assert response["status"] == "error" and not response["next_steps"]
    diagnostic = response["diagnostics"][0]
    assert_produced(diagnostic, REGISTRY, "PLAN_CHANGED", "bound_or_unknown", details=diagnostic["details"])
    assert diagnostic["details"]["check"] == "write_binding"
    assert not any("fix_commands" in item for item in response["diagnostics"])
    assert all(not item["usable"] for item in response["data"].get("artifacts", ()) if item["role"] == "plan")
