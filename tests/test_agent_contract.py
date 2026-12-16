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
    from ai4ts.cli import service_payloads

    result = CliRunner().invoke(cli, [*path, "--json", "--unknown-option"])
    response = assert_response(result, path, "error", 2)
    assert response["diagnostics"][0]["category"] == "USAGE"
    if " ".join(path) in service_payloads.COMMANDS:
        # These commands handle credentials: a usage message never repeats the command line.
        assert response["diagnostics"][0]["message"] == service_payloads.GENERIC["USAGE"]
    else:
        assert "--unknown-option" in response["diagnostics"][0]["message"]


def fixture_command(monkeypatch, callback):
    """A test-only leaf without a payload declaration, to host an injected callback."""
    from ai4ts.cli.agent_contract import add_json_options

    command = click.Command("fixture", callback=callback)
    add_json_options(command)
    monkeypatch.setitem(cli.commands, "fixture", command)
    return command


@pytest.mark.parametrize(("path", "command"), list(command_leaves(cli)))
def test_input_error(path, command, tmp_path, monkeypatch):
    # Fail at the operation boundary so even service and write commands stay offline.
    def invalid_input(**params):
        print("operation detail")
        raise ValueError("Invalid fixture input.")

    monkeypatch.setenv("TSA_MATRIX_CASE", "!callback-replaced")
    monkeypatch.setattr(command, "callback", invalid_input)
    result = CliRunner().invoke(cli, [*path, *required_args(command, tmp_path), "--json"])
    response = assert_response(result, path, "error", 1)
    assert response["diagnostics"][0]["category"] == "INPUT"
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
    assert response["diagnostics"][0]["category"] == "INPUT"


def test_group_successes(tmp_path, monkeypatch):
    from tests.test_merge import sources

    source = tmp_path / "source.csv"
    source.write_text("id,time,metric,value\na,2024-01-01T00:00:00Z,x,1\n", encoding="utf-8")
    declared = tmp_path / "sources.json"
    declared.write_text(json.dumps({"sources": sources(tmp_path)}), encoding="utf-8")
    cases = (
        (("config", "show"), [], "api_key_configured"),
        (("analyze", "capabilities"), [], "methods"),
        (("data", "profile"), ["--input", str(source)], "dataset_stats"),
        (
            ("data", "compose"),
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
            "impact",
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
            "impact",
        ),
    )
    for path, options, field in cases:
        result = CliRunner().invoke(cli, [*path, *options, "--json"])
        data = assert_response(result, path, "ok", 0)["data"]
        assert field in data
        if "columns" in data:
            assert data["columns"] and all(row["role"] and row["reason"] for row in data["columns"])
            if path == ("data", "profile"):
                assert [row["column"] for row in data["columns"]] == source.read_text().splitlines()[0].split(",")
        elif path[0] == "data":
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
                "Plan is changed.", category="STATE", target="plan.json", fix="Restore the original plan."
            )
        except CommandError as error:
            raise CommandError("Plan did not verify.", target="--plan", fix="Check the saved plan.") from error

    fixture_command(monkeypatch, failed)
    response = assert_response(CliRunner().invoke(cli, ["fixture", "--json"]), ("fixture",), "error", 1)
    assert response["diagnostics"][0]["cause"] == {
        "severity": "error",
        "origin": "ai4ts-cli",
        "category": "STATE",
        "message": "Plan is changed.",
        "target": "plan.json",
        "fix": "Restore the original plan.",
        "requires_approval": True,
    }


def test_unreadable_result_is_input_error(tmp_path):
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
            "--result",
            str(tmp_path),
        ],
    )
    response = assert_response(result, path, "error", 1)
    assert response["diagnostics"][0]["category"] == "INPUT"
    assert "--result" in response["diagnostics"][0]["message"]


def test_command_uses_registered_name_with_module_launcher():
    result = CliRunner().invoke(cli, ["version", "--json"], prog_name="python -m tools.cli")
    assert_response(result, ("version",), "ok", 0)


@pytest.mark.parametrize(
    "fault,reason,code",
    [
        ("occupied", "DETAIL_OUTPUT_OCCUPIED", 1),
        ("inside", "DETAIL_OUTPUT_INVALID", 2),
    ],
)
def test_detail_destination_refusal(tmp_path, monkeypatch, fault, reason, code):
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    output = tmp_path / "output"

    if fault == "occupied":
        detail = tmp_path / "detail.json"
        detail.write_text("original")
        args = ["analyze", "capabilities"]
    else:
        detail = output / "detail.json"
        args = ["data", "plan", "--task", "forecasting", "--output", str(output), "--input", str(source)]
    result = CliRunner().invoke(cli, [*args, "--detail-output", str(detail)])
    assert result.exit_code == code, (result.output, result.exception)
    response = json.loads(result.stdout)
    assert_produced(response, REGISTRY, reason, "fresh")
    if fault == "occupied":
        assert detail.read_text() == "original"
    assert not output.exists()


def test_recovery_is_producer_owned_not_extracted_from_prose(monkeypatch):
    from ai4ts import tsa_cli_core as core
    from ai4ts.cli.agent_contract import publish
    from ai4ts.cli.next_steps import offer_step
    from tests.test_tsa_cli_reasons import REGISTRY

    recovery = core.step(
        ["ai4ts-cli", "data", "plan-summary", "--plan", "original.json", "--json"], requires_approval=True
    )
    guidance = "Run `ai4ts-cli data plan-summary --plan other.json --json` instead."
    entries = [
        core.diagnostic(
            message="Resource declaration invalid.",
            **core.reason_fields(
                REGISTRY,
                "RESOURCE_DECLARATION_INVALID",
                variant="correct_request",
                details={"parameter": "diagnostic_compute_seconds", "check": "tier"},
            ),
        ),
        core.diagnostic(
            message="Call order invalid.",
            **core.reason_fields(REGISTRY, "ANALYSIS_CALL_ORDER_INVALID", details={"check": "call_order"}),
        ),
        core.diagnostic(
            "ai4ts-cli",
            "STATE",
            "Binding differs.",
            reason="PLAN_CHANGED",
            fix="Restore original evidence.",
            requires_approval=True,
            fix_commands=[recovery],
        ),
    ]
    explicit = core.step(["ai4ts-cli", "version", "--json"], requires_approval=False, why="Inspect the version.")
    for entry in entries:

        def fail(entry=entry):
            offer_step(explicit["argv"], why=explicit["why"], requires_approval=False)
            publish({"next_steps": [guidance]}, stage="blocked", entries={"diagnostics": [entry]})

        fixture_command(monkeypatch, fail)
        response = assert_response(CliRunner().invoke(cli, ["fixture", "--json"]), ("fixture",), "error", 1)
        assert response["diagnostics"] == [entry]
        assert response["next_steps"] == []
        assert "notes" not in response["data"]

    def succeed():
        offer_step(explicit["argv"], why=explicit["why"], requires_approval=False)
        publish({"next_steps": [guidance]}, stage="ready")

    fixture_command(monkeypatch, succeed)
    response = assert_response(CliRunner().invoke(cli, ["fixture", "--json"]), ("fixture",), "ok", 0)
    assert response["next_steps"] == [explicit]
    assert "notes" not in response["data"]


@pytest.mark.parametrize("fault", ["empty", "wrong_kind", "missing_data", "inaccessible"])
def test_derived_result_content_refusal(tmp_path, monkeypatch, fault):
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    root = tmp_path / "result"
    root.mkdir()
    manifest = root / "result.json"
    if fault != "empty":
        manifest.write_text(
            json.dumps({"schema": "timeseries-temporal-result-v1" if fault == "missing_data" else "wrong-schema"})
        )
    if fault == "inaccessible":
        original = Path.open

        def deny(self, *args, **kwargs):
            if self == manifest:
                raise PermissionError(13, "Permission denied", str(self))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", deny)
    args = ["data", "plan", "--task", "forecasting", "--result", str(root), "--output", str(tmp_path / "plan")]
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*args, *mode])
        assert result.exit_code == 1, (result.output, result.exception)
        if mode:
            reason, variant = {
                "missing_data": ("ANALYSIS_ARTIFACT_MISSING", "restore"),
                "inaccessible": ("FILE_INACCESSIBLE", "restore_access"),
            }.get(fault, ("DECLARATION_INVALID", "recover"))
            assert_produced(json.loads(result.stdout), REGISTRY, reason, variant)
    assert not (tmp_path / "plan").exists()


@pytest.mark.parametrize(
    "fault", ["broken_config", "bad_account_url", "missing_key", "io_failure", "missing_dependency"]
)
def test_environment_fallback_is_not_input(tmp_path, monkeypatch, fault):
    import ai4ts.file_conversion as conversion
    from ai4ts import home_config
    from ai4ts.cli import config_cmd

    args = ["config", "show"]
    home = home_config.timeseries_home()
    home.mkdir(parents=True, exist_ok=True)
    if fault == "broken_config":
        (home / "config.toml").write_text("[broken")
    elif fault == "bad_account_url":
        monkeypatch.setenv("TIMESERIESAI_ACCOUNT_BASE_URL", "invalid")
    elif fault == "missing_key":
        monkeypatch.delenv("TIMESERIESAI_API_KEY", raising=False)
        source = tmp_path / "input.csv"
        source.write_text("x\n1\n")
        args = ["service", "learn", str(source)]
    elif fault == "io_failure":

        def denied():
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(config_cmd, "get_api_key", denied)
    else:
        source = tmp_path / "input.csv"
        source.write_text("x\n1\n")

        def unavailable(*args, **kwargs):
            raise ImportError("synthetic missing dependency")

        monkeypatch.setattr(conversion, "convert_file", unavailable)
        args = ["data", "convert", str(source), "--output", str(tmp_path / "out.npy")]
    for mode in ([], ["--json"]):
        result = CliRunner().invoke(cli, [*args, *mode])
        assert result.exit_code == 1, (result.output, result.exception)
        if mode:
            entry = json.loads(result.stdout)["diagnostics"][0]
            assert entry["category"] == "ENVIRONMENT", entry
            assert "reason" not in entry


def test_generation_one_data_queries():
    from ai4ts.cli import agent_contract

    registry = json.loads(agent_contract.PAYLOADS.read_text(encoding="utf-8"))
    assert registry["generation"] == 1
    assert set(registry["commands"]) == {
        "data profile",
        "data time-basis",
        "data select-entities",
        "data convert",
        "data plan",
        "data temporal plan",
        "data reshape plan",
        "data merge plan",
        "data plan-summary",
        "data compose",
        "data temporal run",
        "data reshape run",
        "data merge run",
        "data inspect",
        "data export-tsfm",
        "analyze capabilities",
        "analyze plan",
        "analyze run",
        "analyze inspect",
        *(f"service {name}" for name in ("learn", "impute", "forecast", "classify", "detect", "cluster", "clean")),
        "service persist",
        "service restore",
        "config set",
        "config set-key",
        "config set-url",
        "config show",
        "login",
        "logout",
        "whoami",
        "version",
    }


def _activate(tmp_path, monkeypatch, *commands):
    """Activate COMMANDS through a fixture registry (round 8 review F4)."""
    from ai4ts.cli import agent_contract

    outcome = {"type": "object", "properties": {}}
    registry = {"origin": "ai4ts-cli", "generation": 1, "review_keys": {}, "commands": {
        command: {"outcomes": {"ok": outcome, "needs_input": outcome, "error": outcome}} for command in commands
    }}  # fmt: skip
    path = tmp_path / "payloads.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    monkeypatch.setattr(agent_contract, "PAYLOADS", path)


def test_controls_of_an_active_command_are_never_projected_or_marked(tmp_path):
    source = tmp_path / "x.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    controls = (["data", "profile", "--help", "--json"], ["data", "profile", "--json"])
    for args in controls:
        response = json.loads(CliRunner().invoke(cli, args).stdout)
        assert "payloads" not in response, args
    for args in (
        ["data", "profile", "--input", str(source), "--sample-id", "--help", "--json"],
        ["data", "profile", "--input", str(source), "--json"],
    ):
        response = json.loads(CliRunner().invoke(cli, args).stdout)
        assert response["payloads"] == 1, args  # the leaf ran: its result is projected and marked


def test_a_response_that_cannot_be_collected_or_encoded_is_the_fallback(capsys):
    from ai4ts.cli.agent_contract import Response, _finish

    for response in (Response(diagnostics=None), Response(data={"path": "x\udcff"}), Response(broken=True)):
        document = _finish(response)
        assert [item["reason"] for item in document["diagnostics"]] == ["RESPONSE_CONSTRUCTION_FAILED"]
        assert "payloads" not in document and document["data"] == {}
    explained = Response(diagnostics=[{"reason": "SOURCE_MISSING"}, {"reason": "x\nINJECTED"}, None], broken=True)
    _finish(explained)
    assert capsys.readouterr().err.splitlines()[-1:] == ["ai4ts-cli: SOURCE_MISSING"]


def test_a_command_that_forwards_or_invokes_another_keeps_its_identity(tmp_path, monkeypatch):
    """Contexts a leaf creates never change the parsed command (round 8 re-review R3)."""
    from ai4ts.cli import agent_contract

    _activate(tmp_path, monkeypatch, "forward", "invoke")

    @click.command("inner")
    @click.option("--value", type=int, default=1)
    def inner(value):
        agent_contract.publish({"rows": value})

    @click.group(cls=agent_contract.ContractGroup)
    def root():
        pass

    @root.command("forward")
    @click.option("--value", type=int, default=3)
    @click.pass_context
    def forward(ctx, value):
        ctx.forward(inner)

    @root.command("invoke")
    @click.pass_context
    def invoke(ctx):
        ctx.invoke(inner, value=3)

    agent_contract.add_json_options(root)
    for command in ("forward", "invoke"):
        response = json.loads(CliRunner().invoke(root, [command, "--json"]).stdout)
        assert (response["command"], response.get("payloads"), response["status"]) == (command, 1, "ok"), response
        assert response["data"] == {"unstable": {"rows": 3}}, response
