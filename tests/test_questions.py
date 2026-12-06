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
    assert response["data"]["stage"] == "needs_clarification"  # the plan's own position, beside the status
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


def test_a_reading_question_is_answered_with_the_reading_option(tmp_path):
    source = tmp_path / "sales.csv"
    source.write_text(
        "clock,units\n" + "".join(f"2024-01-02T{hour:02}:00Z,{'-' if hour == 3 else hour}\n" for hour in range(8))
    )
    output = tmp_path / "composed"
    code, response = invoke(
        tmp_path, "data", "compose", "--input", source, "--timestamp-column", "clock", "--output", output
    )
    assert code == 0 and response["status"] == "needs_input"
    (question,) = (item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED")
    choice = question["choices"][0]
    assert choice["argv"][:3] == ["ai4ts-cli", "data", "compose"] and "--reading" in choice["argv"]
    column, rule = choice["argv"][choice["argv"].index("--reading") + 1 :][:2]
    assert column == "units" and json.loads(rule)["missing"] == ["-"]
    assert choice["argv"][choice["argv"].index("--output") + 1] == f"{output}-2"
    code, answered = invoke(tmp_path, *choice["argv"][1:-1])
    assert code == 0 and answered["status"] == "ok", answered

    readings = tmp_path / "readings.json"
    readings.write_text(json.dumps({"units": {"missing": ["-"]}}))
    code, refused = invoke(
        tmp_path, "data", "compose", "--input", source, "--timestamp-column", "clock", "--readings", readings,
        "--reading", "units", rule, "--output", tmp_path / "twice",
    )  # fmt: skip
    assert code == 2 and refused["diagnostics"][0]["category"] == "USAGE" and not (tmp_path / "twice").exists()


def test_consuming_a_plan_that_is_not_ready_is_refused_with_its_open_entries(tmp_path):
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256

    data = source(tmp_path)
    output = tmp_path / "temporal"
    invoke(
        tmp_path, "data", "temporal", "plan", "--input", data, "--mode", "regularize", "--timestamp", "timestamp",
        "--features", "load", "--output", output,
    )  # fmt: skip
    plan = output / "plan.json"
    code, response = invoke(
        tmp_path, "data", "temporal", "run", "--input", data, "--plan", plan, "--output", tmp_path / "run"
    )
    refusal = response["diagnostics"][0]
    assert code == 1 and (refusal["category"], refusal["reason"]) == ("STATE", "PLAN_NOT_READY")
    assert refusal["details"]["status"] == "needs_clarification" and refusal["details"]["open_total"] == 1
    assert refusal["details"]["open"][0] == {
        "form": "question", "origin": "ai4ts-cli", "reason": "GRID_FREQUENCY_UNDECLARED", "target": "--frequency",
    }  # fmt: skip
    assert refusal["requires_approval"] is False and "texts" not in refusal["details"]

    # A plan written before structured entries keeps its texts; they are shown, never parsed.
    legacy = json.loads(plan.read_text())
    del legacy["questions"]
    legacy["sha256"] = content_sha256({key: value for key, value in legacy.items() if key != "sha256"})
    old = tmp_path / "legacy.json"
    old.write_text(json.dumps(legacy))
    code, response = invoke(
        tmp_path, "data", "temporal", "run", "--input", data, "--plan", old, "--output", tmp_path / "run-2"
    )
    details = response["diagnostics"][0]["details"]
    assert code == 1 and response["diagnostics"][0]["reason"] == "PLAN_NOT_READY"
    assert details["open"] == [] and details["texts"] == legacy["unresolved"]


def test_a_plan_waiting_for_preparation_is_not_ready():
    from ai4ts.data_protocols.contracts.entries import PlanNotReady

    error = PlanNotReady({"status": "needs_preparation", "errors": [], "unresolved": []}, "preparation")
    assert (error.category, error.reason) == ("STATE", "PLAN_NOT_READY")
    assert error.details == {"status": "needs_preparation", "open": [], "open_total": 0, "texts": [], "texts_total": 0}
