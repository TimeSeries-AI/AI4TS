"""CLI-only remedies, compatible piped JSON, and quiet terminal output."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.cli.json_output import cli_diagnostics


def test_recoveries_are_stated_where_refusals_are_raised():
    from ai4ts.cli import guidance
    from ai4ts.refusals import shown, stated

    assert not hasattr(guidance, "REMEDIES")  # no table matches message text
    error = stated(ValueError("Rows must be integer offsets."), "Use --rows START:STOP.")
    assert (error.fix, error.requires_approval) == ("Use --rows START:STOP.", True)
    assert shown(error) == "Rows must be integer offsets. Use --rows START:STOP."
    assert shown(ValueError("Plain.")) == "Plain."


@pytest.mark.parametrize(
    ("command", "reason", "expected"),
    [
        (["data", "plan", "--task", "forecasting"], "HORIZON_UNDECLARED", "--n-pred-steps"),
        (["data", "plan", "--task", "forecasting"], "TARGETS_UNDECLARED", "--target-features"),
        (["data", "temporal", "plan", "--mode", "regularize"], "ROLES_UNDECLARED", "--features"),
        (["data", "reshape", "plan"], "ROLES_UNDECLARED", None),
        (["analyze", "plan"], "ROLES_UNDECLARED", "--features"),
    ],
)
def test_open_declarations_are_questions_without_editing_saved_plans(tmp_path, command, reason, expected):
    source = tmp_path / "some source.csv"
    source.write_text("TIMESTAMP,x\n2024-01-01T00:00:00Z,1\n")
    output = tmp_path / "plan"
    detail = tmp_path / "response.json"
    args = [*command, "--input", str(source), "--output", str(output), "--json", "--detail-output", str(detail)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    response = json.loads(detail.read_text())
    question = next(item for item in response["questions"] if item["reason"] == reason)
    if expected is None:
        assert "answer" not in question  # user-guided: the long-table roles need several declarations
    else:
        assert question["answer"]["option"] == expected
    saved = json.loads((output / "plan.json").read_text())
    assert reason in {item["reason"] for item in saved["questions"]} and saved["unresolved"]


@pytest.mark.parametrize(
    "old",
    [
        "--sample_id",
        "--split_policy",
        "--window_size",
        "--n_pred_steps",
        "--target_features",
        "--n_clusters",
        "--clustering_model",
        "--anomaly_rate",
        "--allow_irregular",
    ],
)
def test_underscore_plan_options_are_refused_with_the_hyphen_spelling(tmp_path, old):
    source = tmp_path / "source.csv"
    source.write_text("time,x\n2024-01-01T00:00:00Z,1\n")
    value = [] if old == "--allow_irregular" else ["2"]
    args = ["data", "plan", "--input", str(source), "--task", "forecasting", "--output", str(tmp_path / "p")]
    result = CliRunner().invoke(cli, ["--json", *args, old, *value])
    assert result.exit_code == 2, result.output
    response = json.loads(result.stdout)
    assert (response["schema"], response["command"], response["status"]) == ("tsa-cli/1", "data plan", "error")
    (diagnostic,) = response["diagnostics"]
    assert diagnostic["category"] == "USAGE"
    assert old.replace("_", "-") in diagnostic["message"]
    assert not (tmp_path / "p").exists()


@pytest.mark.parametrize(
    ("command", "check", "remedy"),
    [
        (["analyze", "plan", "--rows", "bad"], "integer offsets", "--rows START:STOP"),
        (["analyze", "plan", "--period-range", "bad"], "confirmed physical durations", "--period-range LOWER,UPPER"),
        (
            ["data", "compose", "--date-parts", "yr,yr,day,hour", "--timezone", "UTC"],
            "Declare distinct",
            "--date-parts YEAR,MONTH,DAY[,HOUR]",
        ),
    ],
)
def test_refusals_carry_their_fix_without_editing_saved_plans(tmp_path, command, check, remedy):
    source = tmp_path / "some source.csv"
    source.write_text("TIMESTAMP,x\n2024-01-01T00:00:00Z,1\n")
    output = tmp_path / "plan"
    detail = tmp_path / "response.json"
    args = [*command, "--input", str(source), "--output", str(output), "--json", "--detail-output", str(detail)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code in (1, 2), result.output
    response = json.loads(detail.read_text())
    primary = response["diagnostics"][0]
    assert check in primary["message"]
    if command[:2] == ["analyze", "plan"]:
        assert primary["category"] == "USAGE"
        assert remedy in primary["message"]
        assert "ai4ts-cli analyze plan --help" in primary["fix"] and not primary["requires_approval"]
    else:
        assert remedy in primary.get("fix", primary["message"])
    plan = output / "plan.json"
    if plan.exists():
        assert remedy not in plan.read_text() and remedy not in (output / "preview.md").read_text()


def test_text_line_budget_for_wide_data(tmp_path):
    source = tmp_path / "wide.csv"
    columns = [f"x{i}" for i in range(140)]
    source.write_text(",".join(columns) + "\n" + ",".join(["1"] * len(columns)) + "\n")
    runner = CliRunner()
    profile = runner.invoke(cli, ["data", "profile", "--input", str(source)])
    inspect = runner.invoke(cli, ["data", "inspect", str(source)])
    for result in (profile, inspect):
        assert result.exit_code == 0, result.output
        assert len(result.stdout.splitlines()) <= 35
        assert "x139" not in result.stdout
    assert "--record-output PROFILE.json" in profile.stdout
    assert "--all-columns" in inspect.stdout
    assert "x139" in runner.invoke(cli, ["data", "inspect", str(source), "--all-columns"]).stdout


def test_terminal_summary_and_piped_json(monkeypatch):
    args = ["analyze", "capabilities"]
    runner = CliRunner()
    output = runner.invoke(cli, args)
    assert output.exit_code == 0
    assert len(output.stdout.splitlines()) == 1 and "methods" in json.loads(output.stdout)
    monkeypatch.setattr("ai4ts.cli.json_output.sys", TerminalOutput())
    output = runner.invoke(cli, args)
    assert output.exit_code == 0, output.output
    assert "Status: success" in output.stdout
    assert len(output.stdout.splitlines()) <= 35


def test_temporal_preparation_suggests_an_executable_plan_command(tmp_path):

    source = tmp_path / "source with spaces.csv"
    source.write_text("time,x\n2024-01-01T00:00:00Z,1\n2024-01-01T00:02:00Z,2\n2024-01-01T00:03:00Z,3\n")
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "data",
            "plan",
            "--input",
            str(source),
            "--output",
            str(tmp_path / "ingestion"),
            "--task",
            "imputation",
            "--timestamp",
            "time",
            "--features",
            "x",
            "--split-policy",
            "chronological",
            "--window-size",
            "2",
            "--time-basis",
            "regular_grid",
            "--time-confirmation",
            "Confirmed one-minute clock and explicit gaps",
            "--frequency",
            "1min",
            "--json",
        ],
    )
    assert result.exit_code == 1, result.output
    response = json.loads(result.stdout)
    assert response["status"] == "error"
    assert response["diagnostics"][0]["reason"] == "TIME_GRID_PREPARATION_REQUIRED"
    assert response["data"]["stage"] == "needs_preparation"
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    # The command is generated from the actual plan; the fixed recovery
    # metadata must exactly match the registered variant.
    diagnostic = dict(response["diagnostics"][0])
    (step,) = diagnostic.pop("fix_commands")
    assert_produced(diagnostic, REGISTRY, "TIME_GRID_PREPARATION_REQUIRED", "prepare")
    assert step["requires_approval"] is False and step["argv"][1:4] == ["data", "temporal", "plan"]
    command = step["argv"][1:]
    assert not Path(command[command.index("--output") + 1]).exists()
    retry = runner.invoke(cli, command)
    assert retry.exit_code == 0, retry.output
    assert json.loads(retry.stdout)["data"]["stage"] == "ready"


class TerminalOutput:
    @property
    def stdout(self):
        return self

    @property
    def stderr(self):
        import sys

        return sys.stderr

    def isatty(self):
        return True


def test_diagnostics_deduplicate_warnings_on_stderr(capsys):
    with warnings.catch_warnings(), cli_diagnostics():
        warnings.simplefilter("always")
        for _ in range(10):
            warnings.warn("known diagnostic")
        warnings.warn("distinct diagnostic")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("UserWarning: known diagnostic") == 1
    assert captured.err.count("UserWarning: distinct diagnostic") == 1


@pytest.mark.parametrize(
    ("command", "remedy"),
    [
        (["data", "plan", "--task", "imputation", "--window-stride", "2"], "Remove --window-stride"),
        (["data", "plan", "--task", "imputation", "--window-phase", "aligned"], "Remove --window-phase"),
        (["data", "convert", "source.csv", "--format", "csv"], "Use --format npy for CSV/NPZ"),
        (["data", "convert", "source.csv", "--key", "x"], "Remove --key"),
        (["data", "convert", "source.csv", "--mode", "samples"], "plan the source with ai4ts-cli data plan"),
        (["data", "convert", "source.npz", "--key", "unknown"], "--key naming the actual array"),
        (["data", "convert", "source.npz", "--key", "x", "--mode", "samples"], "--mode table for 2D"),
        (
            ["data", "plan", "--task", "imputation", "--result", "."],
            "Use a result from data compose or data temporal run or data reshape or data merge",
        ),
    ],
)
def test_usage_errors_name_the_option_to_change(command, remedy, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "source.csv").write_text("x\n1\n")
    np.savez(tmp_path / "source.npz", x=np.zeros((2, 2)))
    if command[1] == "plan":
        command = [*command, "--output", "new", "--json"]
    runner = CliRunner()
    result = runner.invoke(cli, command)
    assert result.exit_code != 0
    assert remedy in result.output
