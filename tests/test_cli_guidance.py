"""CLI-only remedies, compatible piped JSON, and quiet terminal output."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.cli.guidance import REMEDIES, present_error
from ai4ts.cli.json_output import cli_diagnostics


@pytest.mark.parametrize(("message", "remedy"), REMEDIES.items())
def test_guidance_displays_exact_remedies(message, remedy):
    assert present_error(message) == f"{message.rstrip('. ')}. {remedy}"


@pytest.mark.parametrize(
    ("command", "check", "remedy"),
    [
        (["data", "plan", "--task", "forecasting"], "Confirm horizon", "--n_pred_steps and --target_features"),
        (["data", "temporal", "plan", "--mode", "regularize"], "Confirm entity", "--timestamp and --features"),
        (["data", "reshape", "plan"], "Confirm entity", "--timestamp, --variable and --value"),
        (["analyze", "plan"], "Confirm entity", "--features and --timestamp"),
        (
            ["analyze", "plan", "--rows", "bad"],
            "integer offsets",
            "--rows START:STOP",
        ),
        (
            ["analyze", "plan", "--period-range", "bad"],
            "confirmed physical durations",
            "--period-range LOWER,UPPER",
        ),
        (
            ["data", "compose", "--date-parts", "yr,yr,day,hour", "--timezone", "UTC"],
            "Declare distinct",
            "--date-parts YEAR,MONTH,DAY,HOUR",
        ),
    ],
)
def test_real_commands_surface_guidance_without_editing_saved_plans(tmp_path, command, check, remedy):
    source = tmp_path / "some source.csv"
    source.write_text("TIMESTAMP,x\n2024-01-01T00:00:00Z,1\n")
    output = tmp_path / "plan"
    detail = tmp_path / "response.json"
    args = [*command, "--input", str(source), "--output", str(output), "--json", "--detail-output", str(detail)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code in (0, 1, 2), result.output
    payload = json.loads(detail.read_text())["data"]
    assert any(check in message and remedy in message for message in payload.get("unresolved") or payload["errors"])
    plan = output / "plan.json"
    if plan.exists():
        saved = json.loads(plan.read_bytes())
        assert any(check in message for message in saved["unresolved"])
        assert remedy not in plan.read_text()
        assert remedy not in (output / "preview.md").read_text()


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
            "--split_policy",
            "chronological",
            "--window_size",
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
    assert response["data"]["status"] == "needs_preparation"
    (step,) = response["diagnostics"][0]["fix_commands"]
    assert step["requires_approval"] is False and step["argv"][1:4] == ["data", "temporal", "plan"]
    command = step["argv"][1:]
    assert not Path(command[command.index("--output") + 1]).exists()
    retry = runner.invoke(cli, command)
    assert retry.exit_code == 0, retry.output
    assert json.loads(retry.stdout)["data"]["status"] == "ready"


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
        (["data", "convert", "source.csv", "--mode", "table", "--scaler", "standard"], "Omit --scaler"),
        (["data", "convert", "source.npz", "--key", "unknown"], "Set --key to the intended array"),
        (["data", "convert", "source.npz", "--key", "x", "--mode", "samples"], "use --mode table"),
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
