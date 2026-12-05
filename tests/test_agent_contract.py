"""Exercise the machine-readable contract at the Click entry point."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from jsonschema import Draft202012Validator

from ai4ts.cli import cli

SCHEMA = Path(__file__).resolve().parents[1] / "docs" / "tsa-cli-1.schema.json"
VALIDATOR = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def command_leaves(group, prefix=()):
    with click.Context(group) as context:
        for name in group.list_commands(context):
            command = group.get_command(context, name)
            path = (*prefix, name)
            if isinstance(command, click.Group):
                yield from command_leaves(command, path)
            else:
                yield pytest.param(path, command, id=" ".join(path))


def assert_response(result, path, status, exit_code):
    assert result.exit_code == exit_code, result.output
    response = json.loads(result.stdout)
    VALIDATOR.validate(response)
    assert (response["tool"], response["command"], response["status"]) == ("ai4ts-cli", " ".join(path), status)
    return response


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "TIMESERIES_AI_HOME", "AI4TS_HOME"):
        monkeypatch.setenv(name, str(tmp_path))


def required_args(command, tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n", encoding="utf-8")
    args = []
    for param in command.params:
        if not param.required:
            continue
        if isinstance(param.type, click.Choice):
            value = str(param.type.choices[0])
        elif isinstance(param.type, click.Path):
            value = str(source if param.type.file_okay and param.type.exists else tmp_path)
        elif isinstance(param.type, (click.types.IntParamType, click.types.FloatParamType)):
            value = str(max(1, getattr(param.type, "min", 1) or 1))
        else:
            value = "example"
        if isinstance(param, click.Option):
            args.append(param.opts[0])
            if param.is_flag:
                continue
        args.extend([value] * max(1, param.nargs))
    return args


@pytest.mark.parametrize(("path", "command"), list(command_leaves(cli)))
def test_usage_error(path, command):
    result = CliRunner().invoke(cli, [*path, "--json", "--unknown-option"])
    response = assert_response(result, path, "error", 2)
    assert response["diagnostics"][0]["code"] == "AI4TS_USAGE"
    assert "--unknown-option" in response["diagnostics"][0]["message"]


@pytest.mark.parametrize(("path", "command"), list(command_leaves(cli)))
def test_input_error(path, command, tmp_path, monkeypatch):
    # Fail at the operation boundary so even service and write commands stay offline.
    def invalid_input(**params):
        print("operation detail")
        raise ValueError("Invalid fixture input.")

    monkeypatch.setattr(command, "callback", invalid_input)
    result = CliRunner().invoke(cli, [*path, *required_args(command, tmp_path), "--json"])
    response = assert_response(result, path, "error", 1)
    assert response["diagnostics"][0]["code"] == "AI4TS_INPUT"
    assert "operation detail" in result.stderr


def test_version_success():
    result = CliRunner().invoke(cli, ["version", "--json"])
    response = assert_response(result, ("version",), "ok", 0)
    assert response["data"]["version"]


def test_invalid_plan_is_a_real_input_error(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    path = ("data", "plan-summary")
    result = CliRunner().invoke(cli, [*path, "--plan", str(plan), "--json"])
    response = assert_response(result, path, "error", 1)
    assert response["diagnostics"][0]["code"] == "AI4TS_INPUT"
    assert response["diagnostics"][0]["fix"]


def test_group_successes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ai4ts.cli import services
    from tests.test_merge import sources

    source = tmp_path / "source.csv"
    source.write_text("id,time,metric,value\na,2024-01-01T00:00:00Z,x,1\n", encoding="utf-8")
    declared = tmp_path / "sources.json"
    declared.write_text(json.dumps({"sources": sources(tmp_path)}), encoding="utf-8")
    monkeypatch.setattr(
        services,
        "_get_client",
        lambda: SimpleNamespace(chat_session_id="fixture", restore=lambda **kwargs: None),
    )
    cases = (
        (("config", "show"), [], "api_key_configured"),
        (("service", "restore"), ["fixture"], "session_id"),
        (("analyze", "capabilities"), [], "methods"),
        (("data", "profile"), ["--input", str(source)], "dataset_stats"),
        (
            ("data", "temporal", "compose"),
            ["--input", str(source), "--timestamp-column", "time", "--output", str(tmp_path / "composed")],
            "artifacts",
        ),
        (
            ("data", "reshape", "plan"),
            [
                "--input",
                str(source),
                "--output",
                str(tmp_path / "reshape"),
                "--sample-id",
                "id",
                "--timestamp",
                "time",
                "--variable",
                "metric",
                "--value",
                "value",
                "--feature",
                "x",
            ],
            "plan",
        ),
        (
            ("data", "merge", "plan"),
            [
                "--sources",
                str(declared),
                "--join",
                "left",
                "--entity-meaning",
                "The same devices",
                "--output",
                str(tmp_path / "merge"),
            ],
            "plan",
        ),
    )
    for path, options, field in cases:
        result = CliRunner().invoke(cli, [*path, *options, "--json"])
        data = assert_response(result, path, "ok", 0)["data"]
        assert field in data
        if path[0] == "data":
            accounts = [data["column_account"]] if "column_account" in data else data["column_accounts"].values()
            assert accounts
            for account in accounts:
                assert list(account["columns"]) == account["header"]
                assert all(item["role"] and item["reason"] for item in account["columns"].values())


def test_cause_and_remedy_survive_at_exit(monkeypatch):
    from ai4ts.cli.agent_contract import CommandError

    def failed():
        try:
            raise CommandError(
                "Plan is changed.", code="AI4TS_STATE", target="plan.json", fix="Restore the original plan."
            )
        except CommandError as error:
            raise CommandError("Plan did not verify.", target="--plan", fix="Check the saved plan.") from error

    monkeypatch.setattr(cli.commands["version"], "callback", failed)
    response = assert_response(CliRunner().invoke(cli, ["version", "--json"]), ("version",), "error", 1)
    assert response["diagnostics"][0]["cause"] == {
        "severity": "error",
        "code": "AI4TS_STATE",
        "message": "Plan is changed.",
        "target": "plan.json",
        "fix": "Restore the original plan.",
    }


def test_conflicting_result_options_are_usage_error(tmp_path):
    path = ("data", "plan")
    result = CliRunner().invoke(
        cli,
        [
            *path,
            "--task",
            "forecasting",
            "--output",
            str(tmp_path / "plan"),
            "--json",
            "--temporal-result",
            str(tmp_path),
            "--reshape-result",
            str(tmp_path),
        ],
    )
    response = assert_response(result, path, "error", 2)
    assert response["diagnostics"][0]["code"] == "AI4TS_USAGE"
    assert "--reshape-result" in response["diagnostics"][0]["message"]


def test_command_uses_registered_name_with_module_launcher():
    result = CliRunner().invoke(cli, ["version", "--json"], prog_name="python -m tools.cli")
    assert_response(result, ("version",), "ok", 0)
