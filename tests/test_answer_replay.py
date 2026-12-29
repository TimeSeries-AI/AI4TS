"""Replay decisions with option-looking literals at their original argument boundaries."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import click
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.cli.answers import _invocation, _without, resolve
from ai4ts.cli.argv import option_spans
from ai4ts.tsa_cli_core import check


def test_reading_choice_keeps_other_flag_shaped_columns(tmp_path):
    source = tmp_path / "load.csv"
    source.write_text(
        "--reading,--json,--detail-output,flow\n"
        + "".join(f"2024-01-02T{hour:02}:00Z,1,2,{'?' if hour == 2 else hour}\n" for hour in range(6))
    )
    detail = tmp_path / "response.json"
    runner = CliRunner()
    rule = '{"missing": ["-"]}'
    declarations = [
        "data", "compose", "--input", str(source), "--timestamp-column", "--reading",
        "--reading", "--json", rule, "--reading=--detail-output", rule, "--output", str(tmp_path / "out"),
    ]  # fmt: skip
    result = runner.invoke(cli, [*declarations, "--json", f"--detail-output={detail}"])
    assert result.exit_code == 0, result.output
    response = json.loads(detail.read_text())
    assert response["status"] == "needs_input" and check(response) == []
    question = next(item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED")
    argv = question["choices"][0]["argv"]
    assert argv[:-4] == ["ai4ts-cli", *declarations[:-1], str(tmp_path / "out-2")]
    assert argv[-4:-2] == ["--reading", "flow"] and argv[-1] == "--json"

    replay = runner.invoke(cli, argv[1:])
    assert replay.exit_code == 0, replay.output
    finished = json.loads(replay.stdout)
    assert finished["status"] == "ok" and check(finished) == []
    record = Path(finished["data"]["derived_result"]["path"]["path"]) / "result.json"
    assert set(json.loads(record.read_text())["value_readings"]) == {"--json", "--detail-output", "flow"}


def test_only_the_answered_option_is_replaced_not_its_spelling_in_values():
    plan = cli.commands["data"].commands["plan"]
    argv = ["--features", "--sample-id", "--sample-id=entity", "--label", "--", "--sample-id", "old",
            "--", "--sample-id", "operand"]  # fmt: skip
    assert _without(argv, plan, ["sample_id"]) == [
        "--features", "--sample-id", "--label", "--", "--", "--sample-id", "operand"
    ]  # fmt: skip


def test_replay_refreshes_real_destinations_only(tmp_path):
    output = tmp_path / "out"
    record = tmp_path / "record.json"
    output.mkdir()
    record.touch()
    argv = [
        "--json", "data", "--detail-output", "transport.json", "compose",
        "--input", "--output", "--timestamp-column", "--detail-output", "--reading", "--", "{}",
        f"--output={output}", "--record-output", str(record), "--json", "--",
    ]  # fmt: skip
    assert _invocation(cli, argv) == [
        "ai4ts-cli", "data", "compose", "--input", "--output", "--timestamp-column", "--detail-output",
        "--reading", "--", "{}", "--output", f"{output}-2", "--record-output", str(tmp_path / "record-2.json"), "--json",
    ]  # fmt: skip


def test_replay_keeps_a_flag_shaped_destination_as_one_option_value(tmp_path, monkeypatch):
    from ai4ts.cli.next_steps import validate_route

    monkeypatch.chdir(tmp_path)
    argv = ["data", "plan", "--input", "load.csv", "--task", "forecasting", "--output=-plan", "--json"]
    replay = _invocation(cli, argv)
    assert replay == [
        "ai4ts-cli",
        "data",
        "plan",
        "--input",
        "load.csv",
        "--task",
        "forecasting",
        "--output=-plan",
        "--json",
    ]
    validate_route(cli, replay, require_json=True)


def test_group_and_leaf_separators_and_unknowns_have_distinct_boundaries():
    argv = [
        "--", "data", "inspect", "--unknown", "--json", "--timestamp", "--detail-output",
        "--", "--json", "--detail-output", "file",
    ]  # fmt: skip
    spans = list(option_spans(cli, argv))
    assert [word for _, words, _ in spans for word in words] == argv
    assert [(param.name, values) for param, _, values in spans if param is not None] == [
        ("json", []),
        ("timestamp", ["--detail-output"]),
    ]
    assert spans[-1] == (None, ["--", "--json", "--detail-output", "file"], [])


def test_replay_never_moves_machine_options_behind_a_leaf_separator():
    argv = ["--json", "--", "data", "inspect", "--", "--detail-output"]
    assert _invocation(cli, argv) == ["ai4ts-cli", "data", "inspect", "--json", "--", "--detail-output"]


def test_append_only_answer_cannot_follow_a_protected_operand():
    data = cli.commands["data"]
    ctx = click.Context(data.commands["inspect"], parent=click.Context(data, parent=click.Context(cli)))
    question = {"reason": "ENTITY_UNDECLARED"}
    full = {"answer": {"supply": "sample_id", "value_type": "string"}}
    argv = ["data", "inspect", "--json", "--"]
    assert resolve(question, full, ctx, [*argv, "--load.csv"]) == question
    safe = resolve(question, full, ctx, [*argv, "load.csv"])
    assert safe["answer"]["argv"] == ["ai4ts-cli", "data", "inspect", "load.csv", "--json"]
