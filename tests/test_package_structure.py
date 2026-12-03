"""Guard the command-line boundary and the public help text."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import ast
import builtins
import json
from pathlib import Path

import pytest
from click import Context, Group
from click.testing import CliRunner

from ai4ts.cli import cli

PROJECT = Path(__file__).resolve().parents[1]
HELP = json.loads((Path(__file__).parent / "fixtures" / "cli-help.json").read_text(encoding="utf-8"))


def test_click_imports_stay_in_cli():
    violations = []
    for path in (PROJECT / "ai4ts").rglob("*.py"):
        if path.relative_to(PROJECT / "ai4ts").parts[0] == "cli":
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            if any(module.split(".")[0] == "click" for module in modules):
                violations.append(f"{path.relative_to(PROJECT)}:{node.lineno}")
    assert not violations


def _command_paths(command, path=""):
    yield path
    if isinstance(command, Group):
        context = Context(command)
        for name in command.list_commands(context):
            yield from _command_paths(command.get_command(context, name), f"{path} {name}".strip())


def test_help_snapshot_covers_every_command():
    assert set(HELP) == set(_command_paths(cli))


@pytest.mark.parametrize("command", HELP, ids=lambda command: command or "root")
def test_help_snapshot(command, tmp_path):
    result = CliRunner().invoke(
        cli,
        [*command.split(), "--help"],
        prog_name="ai4ts-cli",
        terminal_width=80,
        env={"HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "TIMESERIES_AI_HOME": None, "AI4TS_HOME": None},
    )
    assert result.exit_code == 0, result.output
    assert result.output == HELP[command]


def test_data_plan_reports_missing_dependencies(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name.startswith(("ai4ts.data_protocols.", "data_protocols.")):
            raise ImportError("simulated data dependency failure")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    result = CliRunner().invoke(
        cli,
        ["data", "plan", "--task", "imputation", "--input", str(source), "--output", str(tmp_path / "plan")],
        env={"HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "TIMESERIES_AI_HOME": None, "AI4TS_HOME": None},
    )
    assert result.exit_code == 1
    assert result.stderr == "Error: Installed AI4TS lacks ingestion plans; install matching packages\n"
    assert not (tmp_path / "plan").exists()
