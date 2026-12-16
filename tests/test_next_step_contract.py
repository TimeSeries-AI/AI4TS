"""Validate typed continuation vectors at the machine response boundary."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import click
import pytest
from click.testing import CliRunner

from ai4ts import tsa_cli_core as core
from ai4ts.cli.agent_contract import CommandError, ContractGroup, _active, add_json_options, publish
from ai4ts.cli.main import cli


@pytest.mark.parametrize(
    "args",
    [
        ["data", "absent", "--plan", "load.json", "--json"],
        ["data", "plan-summary", "--plan", "load.json", "--json", "--not-registered"],
        ["data", "plan-summary", "--json", "--plan"],
        ["data", "plan-summary", "--json"],
        ["data", "plan-summary", "--json", "--plan", "-ambiguous"],
        ["data", "plan-summary", "--plan", "load.json", "--plan", "other.json", "--json"],
        ["data", "plan-summary", "--json", "--plan="],
        ["data", "temporal", "plan", "--mode", "unregistered", "--input", "load.csv", "--output", "draft", "--json"],
        ["data", "temporal", "run", "--input", "load.csv", "--json"],
        ["data", "plan", "--output", "draft", "--input", "load.csv", "--json"],
        ["data", "--", "plan-summary", "--plan", "load.json", "--json"],
        ["--", "version", "--json"],
        ["version", "--json", "--help"],
        ["--plan", "load.json", "data", "plan-summary", "--json"],
    ],
)
def test_invalid_local_argv(args):
    from ai4ts.cli.next_steps import validate_route

    with pytest.raises(ValueError):
        validate_route(cli, ["ai4ts-cli", *args], require_json=True)


def test_vector_boundaries_and_no_execution(monkeypatch):
    from ai4ts.cli.next_steps import validate_route

    def forbidden(*args, **kwargs):
        pytest.fail("Route validation must not invoke Click parsing, callbacks or conversions")

    leaf = cli.commands["data"].commands["plan-summary"]
    monkeypatch.setattr("ai4ts.cli.lifecycle._notify_retired_home", forbidden)
    monkeypatch.setattr(cli, "parse_args", forbidden)
    monkeypatch.setattr(leaf, "parse_args", forbidden)
    monkeypatch.setattr(leaf, "make_context", forbidden)
    monkeypatch.setattr(leaf, "callback", forbidden)
    monkeypatch.setattr(click.Path, "convert", forbidden)
    validate_route(
        cli,
        ["ai4ts-cli", "data", "plan-summary", "--json", "--plan=-quoted 'path'"],
        require_json=True,
    )


def test_multi_value_option_takes_separate_tokens():
    from ai4ts.cli.next_steps import validate_route

    @click.group()
    def root():
        pass

    @root.command()
    @click.option("--json", is_flag=True)
    @click.option("--pair", nargs=2)
    def leaf(json, pair):
        pass

    validate_route(root, ["ai4ts-cli", "leaf", "--pair", "a", "b", "--json"], require_json=True)
    with pytest.raises(ValueError):
        validate_route(root, ["ai4ts-cli", "leaf", "--pair=a", "b", "--json"], require_json=True)


def test_occupied_detail_does_not_get_reused(tmp_path):
    from ai4ts.cli.next_steps import validate_route

    output = tmp_path / "already used.json"
    output.write_text("Keep existing evidence.")
    with pytest.raises(ValueError):
        validate_route(cli, ["ai4ts-cli", "version", "--json", "--detail-output", str(output)], require_json=True)
    assert output.read_text() == "Keep existing evidence."


@pytest.mark.parametrize(
    ("case", "expected_status"),
    [
        ("ok", "ok"),
        ("error", "error"),
        ("question", "needs_input"),
        ("wrong leaf", "error"),
        ("nonbool", "error"),
        ("empty why", "error"),
        ("foreign", "error"),
        ("notes", "error"),
    ],
)
def test_settlement_and_producer_defect(case, expected_status, monkeypatch):
    from ai4ts.cli.next_steps import offer_step

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def destination(json):
        pytest.fail("A published route must never be executed by the producer")

    @tree.command()
    @click.option("--json", is_flag=True)
    def source(json):
        argv = ["ai4ts-cli", "destination", "--json"]
        if case == "wrong leaf":
            argv[1] = "nonexistent"
        if case == "foreign":
            argv[0] = "pypots-cli"
        offer_step(
            argv, requires_approval=0 if case == "nonbool" else False, why="" if case == "empty why" else "Read."
        )
        if case == "error":
            raise CommandError("No evidence.", category="STATE", fix="Provide evidence.", requires_approval=True)
        if case == "question":
            _active.get().questions.append(
                core.question("ai4ts-cli", "CHOICE_REQUIRED", "Which series?", "Select the target.")
            )
        publish({"notes": [{"text": "Try `ai4ts-cli destination --json`."}]} if case == "notes" else {})

    add_json_options(tree)
    monkeypatch.setenv("TSA_CONFORMANCE_STRICT", "1")
    result = CliRunner().invoke(tree, ["source", "--json"])
    response = json.loads(result.stdout)
    assert response["status"] == expected_status, response
    if case == "ok":
        assert response["next_steps"] == [
            core.step(["ai4ts-cli", "destination", "--json"], requires_approval=False, why="Read.")
        ]
    else:
        assert not response["next_steps"]
    if case == "error":
        assert response["diagnostics"][0]["fix"] == "Provide evidence."
        assert "fix_commands" not in response["diagnostics"][0]
    elif case not in {"ok", "question"}:
        assert response["diagnostics"][0]["reason"] == "RESPONSE_CONSTRUCTION_FAILED"


def test_legacy_display_hints_and_inner_callback_never_emit_outer_steps():
    from ai4ts.cli.next_steps import offer_step

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def inner(json):
        offer_step(["ai4ts-cli", "inner", "--json"], requires_approval=True, why="Inspect.")
        publish({"next_step": "ai4ts-cli inner --json", "next_steps": ["pip install imaginary"]})

    @tree.command()
    @click.option("--json", is_flag=True)
    @click.pass_context
    def outer(ctx, json):
        ctx.invoke(inner, json=json)

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["outer", "--json"])
    response = core.load_child(result.stdout)
    assert (result.exit_code, response["command"], response["next_steps"], response["data"]) == (0, "outer", [], {})


@pytest.mark.parametrize("valid", [False, True])
def test_only_the_outer_typed_fix_can_be_used(valid):
    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--json", is_flag=True)
    def status(json):
        pytest.fail("The recovery must not run during response construction")

    @tree.command()
    @click.option("--json", is_flag=True)
    def blocked(json):
        raise CommandError(
            "Evidence is missing.",
            category="STATE",
            fix="Inspect the run.",
            requires_approval=True,
            fix_commands=[
                core.step(["ai4ts-cli", "status" if valid else "unregistered", "--json"], requires_approval=False)
            ],
        )

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["blocked", "--json"])
    response = core.load_child(result.stdout)
    assert result.exit_code == 1 and response["next_steps"] == []
    diagnostic = response["diagnostics"][0]
    if valid:
        assert diagnostic["fix_commands"][0]["argv"] == ["ai4ts-cli", "status", "--json"]
    else:
        assert diagnostic["reason"] == "RESPONSE_CONSTRUCTION_FAILED"


@pytest.mark.parametrize(
    "text",
    [
        "Inspect `ai4ts-cli show load`.",
        "```bash\nai4ts-cli status load\n```",
        "$ command: `$ /bin/ai4ts-cli status`",
        "`'ai4ts-cli' validate`.",
        "`python3 -m ai4ts`.",
    ],
)
def test_commands_in_notes_are_not_display_facts(text):
    from ai4ts.cli.next_steps import check_notes

    with pytest.raises(ValueError):
        check_notes({"unstable": {"notes": [{"text": text}]}})


@pytest.mark.parametrize("text", ["The tool is `ai4ts-cli`.", "Project `/tmp/ai4ts-cli`.", "Power column `load_kw`."])
def test_display_facts_are_still_allowed(text):
    from ai4ts.cli.next_steps import check_notes

    check_notes({"notes": [{"text": text}]})


def test_flag_shaped_role_value_has_one_operand():
    from ai4ts.cli.next_steps import option_value, validate_route

    argv = [
        "ai4ts-cli",
        "data",
        "temporal",
        "plan",
        "--mode",
        "normalize",
        "--input",
        "load.csv",
        *option_value("--timestamp", "--json"),
        "--output",
        "sensor's draft",
        "--json",
    ]
    assert argv[8:9] == ["--timestamp=--json"]
    validate_route(cli, argv, require_json=True)


def test_live_alternatives_do_not_upgrade_the_saved_diagnostic():
    from ai4ts.cli.agent_contract import report

    original = core.diagnostic(
        "ai4ts-cli",
        "INPUT",
        "Choose how to interpret the table.",
        reason="TABLE_ROLE_COLUMNS_UNSUPPORTED",
        fix="Choose a different layout.",
        requires_approval=False,
    )

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    def blocked():
        report(original)
        publish({}, stage="blocked")

    add_json_options(tree)
    result = CliRunner().invoke(tree, ["blocked", "--json"])
    response = core.load_child(result.stdout)
    assert result.exit_code == 1 and not response["next_steps"]
    (entry,) = response["diagnostics"]
    assert entry["requires_approval"] is True and "fix_commands" not in entry
    assert original["requires_approval"] is False


def test_flag_shaped_values_do_not_enable_machine_mode_or_reserve_a_file(tmp_path, monkeypatch, capsys):
    from ai4ts.cli.agent_contract import machine_requested

    @click.group(cls=ContractGroup)
    def tree():
        pass

    @tree.command()
    @click.option("--reading", nargs=2)
    def probe(reading):
        if not machine_requested():
            click.echo("Human output")
        else:
            publish({"reading": list(reading)})

    add_json_options(tree)
    monkeypatch.chdir(tmp_path)
    # The shared CliRunner recorder treats any raw --json token as machine mode. Use the
    # same CLI entry without that wrapper for the literal-value human arm of this differential.
    assert tree.main(["probe", "--reading", "--json", "literal"], standalone_mode=False) is None
    assert capsys.readouterr().out == "Human output\n"
    machine = CliRunner().invoke(tree, ["probe", "--reading", "--detail-output", "unused.json", "--json"])
    response = core.load_child(machine.stdout)
    assert machine.exit_code == 0 and response["data"]["reading"] == ["--detail-output", "unused.json"]
    assert not (tmp_path / "unused.json").exists()
