"""Open decisions become tsa-cli/1 questions whose answers run commands of the invocation that asked."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from click.testing import CliRunner

from ai4ts import decisions
from ai4ts.cli import cli
from ai4ts.cli.answers import fresh
from ai4ts.tsa_cli_core import check


def invoke(tmp_path, *args):
    detail = tmp_path / f"response-{len(list(tmp_path.glob('response-*')))}.json"
    result = CliRunner().invoke(cli, [*map(str, args), "--json", "--detail-output", str(detail)])
    response = json.loads(detail.read_text())
    assert check(response) == [] and response["status"] == json.loads(result.stdout)["status"]
    return result.exit_code, response


def source(tmp_path):
    path = tmp_path / "load.csv"
    rows = (f"2024-01-{hour // 24 + 1:02}T{hour % 24:02}:00:00Z,{hour % 7}\n" for hour in range(240))
    path.write_text("timestamp,load\n" + "".join(rows))
    return path


def test_plan_questions_are_saved_without_actions_and_answered_with_fresh_outputs(tmp_path):
    output = tmp_path / "plan"
    code, response = invoke(
        tmp_path, "data", "plan", "--input", source(tmp_path), "--task", "forecasting", "--timestamp", "timestamp",
        "--features", "load", "--output", output,
    )  # fmt: skip
    assert code == 0 and response["status"] == "needs_input"
    asked = {item["reason"]: item for item in response["questions"]}
    assert {"SPLIT_POLICY_UNDECLARED", "WINDOW_UNDECLARED", "HORIZON_UNDECLARED", "TARGETS_UNDECLARED"} <= set(asked)
    window = asked["WINDOW_UNDECLARED"]["answer"]
    assert (window["form"], window["option"], window["value_type"]) == ("supply", "--window_size", "integer")
    assert window["argv"][window["argv"].index("--output") + 1] == f"{output}-2"
    assert "--detail-output" not in window["argv"] and window["argv"][-1] == "--json"
    split = asked["SPLIT_POLICY_UNDECLARED"]
    assert split["answer"]["form"] == "choose" and "--split_policy" not in split["answer"]["argv"]
    assert {tuple(item["args"]) for item in split["choices"]} >= {("--split_policy", "chronological")}

    saved = json.loads((output / "plan.json").read_text())
    stored = {item["reason"]: item for item in saved["questions"]}
    assert set(stored) == set(asked)
    assert all("answer" not in item and "id" not in item for item in saved["questions"])
    assert all(
        set(choice) <= {"value", "label", "evidence"}
        for item in saved["questions"]
        for choice in item.get("choices", ())
    )
    assert saved["unresolved"]  # the texts stay as they were


def test_a_ready_plan_gains_no_keys(tmp_path):
    output = tmp_path / "plan"
    code, response = invoke(
        tmp_path, "data", "plan", "--input", source(tmp_path), "--task", "forecasting", "--timestamp", "timestamp",
        "--features", "load", "--target_features", "load", "--split_policy", "chronological", "--window_size", "4",
        "--n_pred_steps", "2", "--output", output,
    )  # fmt: skip
    assert code == 0 and response["status"] == "ok" and response["questions"] == []
    saved = json.loads((output / "plan.json").read_text())
    assert "questions" not in saved and "diagnostics" not in saved and saved["unresolved"] == []


def test_a_clarification_is_a_supply_question_on_the_asking_command(tmp_path):
    output = tmp_path / "temporal"
    code, response = invoke(
        tmp_path, "data", "temporal", "plan", "--input", source(tmp_path), "--mode", "regularize",
        "--timestamp", "timestamp", "--features", "load", "--output", output,
    )  # fmt: skip
    assert code == 0 and response["status"] == "needs_input"
    (question,) = response["questions"]
    assert question["reason"] == "GRID_FREQUENCY_UNDECLARED"
    answer = question["answer"]
    assert (answer["form"], answer["option"], answer["value_type"]) == ("supply", "--frequency", "string")
    assert answer["argv"][:4] == ["ai4ts-cli", "data", "temporal", "plan"] and "--mode" in answer["argv"]
    assert answer["argv"][answer["argv"].index("--output") + 1] == f"{output}-2"
    saved = json.loads((output / "plan.json").read_text())
    assert saved["questions"][0]["reason"] == "GRID_FREQUENCY_UNDECLARED" and "answer" not in saved["questions"][0]


def test_an_action_that_cannot_be_built_leaves_the_question_user_guided(tmp_path):
    with decisions.collecting():
        stored = decisions.ask(
            "CLOCK_UNDECLARED", "Which column is the clock?", "The clock orders every observation.",
            choices=[decisions.option("other", run="compose", supply="timestamp_column", value_type="string")],
        )  # fmt: skip
        full = decisions.full(stored)
    assert full["choices"][0]["action"]["run"] == "compose" and "action" not in stored["choices"][0]

    import click

    from ai4ts.cli.answers import resolve

    @click.command()
    @click.option("--result")
    def asking(result):
        return resolve(stored, full, click.get_current_context(), ["asking", "--result", "earlier"])

    resolved = asking.main(["--result", "earlier"], standalone_mode=False)
    assert resolved == stored  # no source to compose from: no answer, and choices keep no action


def test_questions_merge_by_reason_and_details_not_by_text():
    first = decisions.ask("ENTITY_AMBIGUOUS", "Which column?", "Why.", details={"candidates": ["a", "b"]},
                          choices=[decisions.option("a")])  # fmt: skip
    second = decisions.ask("ENTITY_AMBIGUOUS", "Other wording?", "Why.", details={"candidates": ["a", "b"]},
                           choices=[decisions.option("b")])  # fmt: skip
    other = decisions.ask("ENTITY_AMBIGUOUS", "Which column?", "Why.", details={"candidates": ["c", "d"]})
    merged = decisions.merge([first, second, other])
    assert len(merged) == 2 and [item["value"] for item in merged[0]["choices"]] == ["a", "b"]


def test_fresh_destinations(tmp_path):
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan-2").mkdir()
    (tmp_path / "record.json").write_text("{}")
    assert fresh(tmp_path / "plan") == str(tmp_path / "plan-3")
    assert fresh(tmp_path / "plan-2") == str(tmp_path / "plan-3")
    assert fresh(tmp_path / "record.json") == str(tmp_path / "record-2.json")
    assert fresh(tmp_path / "new") == str(tmp_path / "new")
    assert Path(fresh(tmp_path / "record.json")).suffix == ".json"
