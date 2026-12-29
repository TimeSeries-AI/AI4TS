"""Open decisions become tsa-cli/1 questions whose answers run commands of the invocation that asked."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from click.testing import CliRunner
from jsonschema import Draft202012Validator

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
    assert (window["form"], window["option"], window["value_type"]) == ("supply", "--window-size", "integer")
    assert window["argv"][window["argv"].index("--output") + 1] == f"{output}-2"
    assert "--detail-output" not in window["argv"] and window["argv"][-1] == "--json"
    split = asked["SPLIT_POLICY_UNDECLARED"]
    assert split["answer"]["form"] == "choose" and "--split-policy" not in split["answer"]["argv"]
    assert {tuple(item["args"]) for item in split["choices"]} >= {("--split-policy", "chronological")}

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
        "--features", "load", "--target-features", "load", "--split-policy", "chronological", "--window-size", "4",
        "--n-pred-steps", "2", "--output", output,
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
    assert code == 1
    assert refused["diagnostics"][0]["category"] == "INPUT"
    assert refused["diagnostics"][0]["reason"] == "VALUE_READING_INVALID"
    human = CliRunner().invoke(
        cli,
        ["data", "compose", "--input", str(source), "--timestamp-column", "clock", "--readings", str(readings),
         "--reading", "units", rule, "--output", str(tmp_path / "twice")],
    )  # fmt: skip
    assert human.exit_code == 1 and "more than one reading" in human.output
    assert not (tmp_path / "twice").exists()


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
        "details": {"timestamp_column": "timestamp"},
    }  # fmt: skip
    assert refusal["requires_approval"] is True and "texts" not in refusal["details"]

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


def run(tmp_path, argv, *extra):
    """Execute an answer or choice command as an agent would: its argv, then EXTRA before the final --json."""
    assert argv[0] == "ai4ts-cli" and argv[-1] == "--json" and argv.count("--json") == 1, argv
    return invoke(tmp_path, *argv[1:-1], *extra)


def test_many_questions_survive_the_bounded_summary(tmp_path):
    columns = [f"v{index}" for index in range(35)]
    path = tmp_path / "wide.csv"
    path.write_text(
        "clock," + ",".join(columns) + "\n"
        + "".join(f"2024-01-02T{hour:02}:00Z," + ",".join("-" if hour == 2 else str(hour) for _ in columns) + "\n"
                  for hour in range(6))
    )  # fmt: skip
    code, response = invoke(tmp_path, "data", "compose", "--input", path, "--timestamp-column", "clock", "--output",
                            tmp_path / "out")  # fmt: skip
    assert code == 0 and response["status"] == "needs_input" and response["complete"] is True
    assert len(response["questions"]) == len(columns)
    assert {item["details"]["column"] for item in response["questions"]} == set(columns)


def test_answering_two_readings_in_turn_keeps_the_first(tmp_path):
    path = tmp_path / "two.csv"
    path.write_text("clock,load,flow\n" + "".join(
        f"2024-01-02T{hour:02}:00Z,{'-' if hour == 1 else hour},{'?' if hour == 2 else hour}\n" for hour in range(6)
    ))  # fmt: skip
    code, response = invoke(tmp_path, "data", "compose", "--input", path, "--timestamp-column", "clock", "--output",
                            tmp_path / "out")  # fmt: skip
    for _ in range(2):
        (first, *_) = [item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED"]
        code, response = run(tmp_path, first["choices"][0]["argv"])
    assert code == 0 and response["status"] == "ok" and response["questions"] == []
    recorded = json.loads((Path(response["data"]["derived_result"]["path"]["path"]) / "result.json").read_text())
    assert set(recorded["value_readings"]) == {"load", "flow"}


def test_a_nested_time_selection_asks_its_decision(tmp_path):
    path = tmp_path / "naive.csv"
    path.write_text("id,time,x\n" + "".join(f"a,2024-01-02 {hour:02}:00:00,{hour}\n" for hour in range(20)))
    code, response = invoke(
        tmp_path, "data", "plan", "--input", path, "--task", "imputation", "--sample-id", "id", "--timestamp", "time",
        "--features", "x", "--split-policy", "chronological", "--window-size", "2", "--time-basis",
        "observation_index", "--time-confirmation", "User accepts positions", "--output", tmp_path / "selection",
    )  # fmt: skip
    assert code == 0 and response["status"] == "needs_input"
    assert [item["reason"] for item in response["questions"]] == ["TIMEZONE_UNDECLARED"]
    saved = json.loads((tmp_path / "selection" / "plan.json").read_text())
    assert [item["reason"] for item in saved["questions"]] == ["TIMEZONE_UNDECLARED"]


def test_an_inspected_clock_is_answered_through_compose(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # inspect writes nothing, so its answer composes into the working directory
    path = tmp_path / "clock.csv"
    path.write_text("when,x\n" + "".join(f"0{month}/0{month}/2024 12:00,{month}\n" for month in range(1, 9)))
    code, response = invoke(tmp_path, "data", "inspect", path)
    (question,) = response["questions"]
    assert question["reason"] == "TIMESTAMP_FORMAT_AMBIGUOUS"
    day_first = next(item for item in question["choices"] if item["value"] == {"format": "%d/%m/%Y %H:%M"})
    assert day_first["argv"][1:5] == ["data", "compose", "--input", str(path)]
    code, response = run(tmp_path, day_first["argv"])
    (zone,) = response["questions"]
    assert code == 0 and zone["reason"] == "TIMEZONE_UNDECLARED" and zone["answer"]["option"] == "--timezone"
    code, response = run(tmp_path, zone["answer"]["argv"], "--timezone", "UTC")
    assert code == 0 and response["status"] == "ok" and response["data"]["stage"] == "success"
    assert sorted(item.name for item in tmp_path.iterdir() if item.is_dir()) == ["composed"]


def test_a_blocked_plan_exits_alike_in_both_modes_and_is_displayed_read_only(tmp_path):
    path = source(tmp_path)
    args = ["data", "plan", "--input", path, "--task", "forecasting", "--timestamp", "bogus", "--features", "load",
            "--target-features", "load",
            "--split-policy", "chronological", "--window-size", "2", "--n-pred-steps", "1"]  # fmt: skip
    code, response = invoke(tmp_path, *args, "--output", tmp_path / "machine")
    assert code == 1 and response["status"] == "error" and response["data"]["stage"] == "blocked"
    human = CliRunner().invoke(cli, [*map(str, args), "--output", str(tmp_path / "human")])
    assert human.exit_code == 1 and json.loads(human.stdout)["status"] == "blocked"
    code, summary = invoke(tmp_path, "data", "plan-summary", "--plan", tmp_path / "human" / "plan.json")
    assert code == 0 and summary["status"] == "ok" and summary["diagnostics"] == []
    assert summary["data"]["stage"] == "blocked" and summary["data"]["recorded"]["diagnostics"]


def test_the_open_entries_of_a_legacy_plan_fit_the_details_limit():
    from ai4ts.data_protocols.contracts.entries import PlanNotReady
    from ai4ts.tsa_cli_core import build, check, from_error

    plan = {"status": "blocked", "errors": ["é" * 300] * 10, "unresolved": []}
    refusal = from_error(PlanNotReady(plan, "ingestion"), "ai4ts-cli")
    assert check(build("ai4ts-cli", "test", diagnostics=[refusal])) == []
    texts = refusal["details"]["texts"]
    assert texts and all(text == "é" * 300 for text in texts) and refusal["details"]["texts_total"] == 10
    # Many short texts: as many as the index holds, and the details still match the registered schema.
    schema = json.loads((Path(decisions.__file__).parent / "reasons.json").read_text())["reasons"]["PLAN_NOT_READY"][
        "details"
    ]
    refusal = from_error(PlanNotReady({"status": "blocked", "errors": ["short"] * 25}, "ingestion"), "ai4ts-cli")
    Draft202012Validator(schema).validate(refusal["details"])
    assert len(refusal["details"]["texts"]) == 20 and refusal["details"]["texts_total"] == 25

    sealed = {"status": "needs_clarification", "sha256": "a" * 64, "questions": [
        {"origin": "ai4ts-cli", "reason": "VALUE_READING_UNDECLARED", "question": "?", "why": "!",
         "details": {"column": column}} for column in ("load", "flow")
    ]}  # fmt: skip
    details = from_error(PlanNotReady(sealed, "ingestion"), "ai4ts-cli")["details"]
    assert details["plan_sha256"] == "a" * 64
    assert [item["details"]["column"] for item in details["open"]] == ["load", "flow"]


def test_an_answer_in_another_command_keeps_the_declared_entity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "entities.csv"
    path.write_text("id,when,x\n" + "".join(f"{e},0{m}/0{m}/2024 12:00,{m}\n" for e in "ab" for m in range(1, 7)))
    code, response = invoke(tmp_path, "data", "inspect", path, "--sample-id", "id")
    (question,) = response["questions"]
    choice = next(item for item in question["choices"] if item["value"] == {"format": "%d/%m/%Y %H:%M"})
    assert choice["argv"][choice["argv"].index("--sample-id") + 1] == "id"
    code, response = run(tmp_path, choice["argv"])
    (zone,) = response["questions"]
    code, response = run(tmp_path, zone["answer"]["argv"], "--timezone", "UTC")
    assert code == 0 and response["status"] == "ok" and response["questions"] == []
    receipt = json.loads((Path(response["data"]["derived_result"]["path"]["path"]) / "result.json").read_text())
    assert receipt["sample_id_col"] == "id"


def test_recomposing_the_sources_of_a_composed_result_is_user_guided(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources = []
    for part in range(2):
        sources += ["--input", tmp_path / f"segment-{part}.csv"]
        sources[-1].write_text("clock,units\n" + "".join(f"2024-01-02T{6 * part + h:02}:00Z,{h}\n" for h in range(6)))
    _, composed = invoke(tmp_path, "data", "compose", *sources, "--timestamp-column", "clock", "--output", "out")
    asked = next(item for item in composed["questions"] if item["reason"] == "SOURCE_SEGMENTS_AMBIGUOUS")
    separate = next(item for item in asked["choices"] if item["value"] == "separate")
    assert separate["argv"].count("--input") == 2  # compose itself reruns its own sources
    data = Path(composed["data"]["derived_result"]["path"]["path"]) / "data.csv"
    for argv in (["data", "inspect", data], ["data", "profile", "--input", data],
                 ["data", "time-basis", "--input", data, "--features", "units"]):  # fmt: skip
        _, response = invoke(tmp_path, *argv, "--timestamp", "clock")
        asked = next(item for item in response["questions"] if item["reason"] == "SOURCE_SEGMENTS_AMBIGUOUS")
        # Another command has only the combined file: recomposing it would lose the source boundaries.
        assert "answer" not in asked and all("argv" not in item for item in asked["choices"]), argv


def test_a_choice_that_cannot_run_leaves_the_others_their_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources = []
    for part, branch in enumerate(("Oak", "Elm")):
        sources += ["--input", tmp_path / f"branch-{part}.csv"]
        sources[-1].write_text("clock,branch,units\n" + "".join(
            f"2024-01-02T{6 * part + h:02}:00Z,{branch},{h}\n" for h in range(6)
        ))  # fmt: skip
    _, composed = invoke(tmp_path, "data", "compose", *sources, "--timestamp-column", "clock", "--output", "out")
    data = Path(composed["data"]["derived_result"]["path"]["path"]) / "data.csv"
    _, response = invoke(tmp_path, "data", "inspect", data, "--timestamp", "clock")
    asked = next(item for item in response["questions"] if item["reason"] == "ENTITY_AMBIGUOUS")
    choices = {item["value"]: item for item in asked["choices"]}
    assert choices["branch"]["args"] == ["--sample-id", "branch"]
    assert not {"args", "argv", "supply", "edit"} & choices["segments"].keys()  # recomposing needs the sources
    code, response = run(tmp_path, asked["answer"]["argv"], *choices["branch"]["args"])
    assert code == 0 and response["status"] == "ok" and response["questions"] == []


def test_a_compose_answer_never_starts_from_a_reshaped_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "long.csv"
    source.write_text("id,time,metric,value\n" + "".join(
        f"a,2024-02-01T{h:02}:00:00Z,{name},{'-999' if name == 'x' and h % 8 == 0 else h}\n"
        for h in range(24) for name in "xy"
    ))  # fmt: skip
    _, planned = invoke(tmp_path, "data", "reshape", "plan", "--input", source, "--output", "reshape-plan",
                        "--sample-id", "id", "--timestamp", "time", "--variable", "metric", "--value", "value",
                        "--feature", "x", "--feature", "y", "--reading", "value", '{"missing": []}')  # fmt: skip
    # -999 is declared a real value here, so the result keeps it and its inspection asks about it.
    (plan,) = [item["path"]["path"] for item in planned["data"]["artifacts"] if item["role"] == "plan"]
    _, done = invoke(tmp_path, "data", "reshape", "run", "--input", source, "--plan", plan,
                     "--output", "wide")  # fmt: skip
    assert done["status"] == "ok", done
    _, response = invoke(tmp_path, "data", "inspect", tmp_path / "wide" / "data.csv", "--timestamp", "time",
                         "--sample-id", "id")  # fmt: skip
    # The result's data.csv is inspected as the result; no answer composes it as if it were raw, which would drop
    # its parent and confirmed units.
    assert any(
        "Resolved --result" in notice
        for notice in (d["message"] for d in response["diagnostics"] if d["severity"] == "info")
    )
    assert all("argv" not in item for asked in response["questions"] for item in asked.get("choices", ()))
    # A receipt that cannot be decoded, or that is a dangling link, is refused: the files may be a saved result.
    (tmp_path / "alias.csv").symlink_to(tmp_path / "wide" / "data.csv")
    (tmp_path / "wide" / "result.json").write_text("{")
    (tmp_path / "dangling").mkdir()
    (tmp_path / "dangling" / "data.csv").write_bytes((tmp_path / "wide" / "data.csv").read_bytes())
    (tmp_path / "dangling" / "result.json").symlink_to(tmp_path / "missing.json")
    for path in (tmp_path / "wide" / "data.csv", tmp_path / "dangling" / "data.csv"):
        code, response = invoke(tmp_path, "data", "inspect", path, "--timestamp", "time", "--sample-id", "id")
        assert code == 1 and [item.get("reason") for item in response["diagnostics"]] == ["RESULT_RECEIPT_INVALID"]
    # A link elsewhere is not followed; its answer still runs nothing.
    _, response = invoke(
        tmp_path, "data", "inspect", tmp_path / "alias.csv", "--timestamp", "time", "--sample-id", "id"
    )
    asked = next(item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED")
    assert "answer" not in asked and all("argv" not in item for item in asked["choices"])


def test_a_question_whose_choices_run_nothing_is_user_guided():
    import click

    from ai4ts.cli.answers import resolve
    from ai4ts.tsa_cli_core import choice, question

    asked = question("ai4ts-cli", "ENTITY_AMBIGUOUS", "Which?", "Why.", choices=[choice("a"), choice("b")])
    context = click.Context(click.Command("asking"))
    assert resolve(asked, {"choices": [{"value": "a"}, {"value": "b"}]}, context, ["asking", "--json"]) == asked


def test_a_compose_answer_without_a_time_source_is_user_guided(tmp_path, monkeypatch):
    """Compose needs a time source: the declared clock, the source's one ISO clock, or rows declared as time."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "values.csv"
    path.write_text("when,load\n" + "".join(f"2024-01-02T{h:02}:00Z,{'-' if h == 1 else h}\n" for h in range(6)))
    for declared in ((), ("--timestamp", "when")):
        _, response = invoke(tmp_path, "data", "inspect", path, *declared)
        reading = next(item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED")
        argv = next(item["argv"] for item in reading["choices"] if "argv" in item)
        assert argv[argv.index("--timestamp-column") + 1] == "when"
    clockless = tmp_path / "steps.csv"
    clockless.write_text("load\n" + "".join(f"{'-' if h == 1 else h}\n" for h in range(6)))
    _, response = invoke(tmp_path, "data", "inspect", clockless)
    reading = next(item for item in response["questions"] if item["reason"] == "VALUE_READING_UNDECLARED")
    assert all("argv" not in item for item in reading["choices"]) and "answer" not in reading


def test_an_inline_reading_is_replaced_whole():
    from ai4ts.cli.answers import _without

    compose = cli.commands["data"].commands["compose"]
    for argv in (["--reading=load", "A"], ["--reading", "load", "A"]):
        assert _without([*argv, "--reading=flow", "B", "--json"], compose, {"reading": ["load", "C"]}) == [
            "--reading=flow",
            "B",
            "--json",
        ]


def test_reshape_clock_options_given_empty_are_declarations_not_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "long.csv"
    source.write_text("time,metric,value\n" + "".join(f"2024-02-01T{h:02}:00:00Z,x,{h}\n" for h in range(6)))
    base = ["data", "reshape", "plan", "--input", source, "--timestamp", "time", "--variable", "metric",
            "--value", "value", "--feature", "x"]  # fmt: skip
    code, response = invoke(tmp_path, *base, "--output", "empty", "--timestamp-format", "")
    assert code == 1 and [item["reason"] for item in response["diagnostics"]] == ["DECLARATION_INVALID"], response
    result = CliRunner().invoke(cli, [*map(str, base), "--output", "both", "--timestamp-format", "", "--epoch-unit",
                                      "s", "--json"])  # fmt: skip
    assert result.exit_code == 2, result.stdout


def test_a_confirmed_reshape_plan_does_not_ask_its_clock_again(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "long.csv"
    source.write_text("time,metric,value\n" + "".join(f"02/{d:02}/2024 00:00,x,{d}\n" for d in range(1, 13)))
    base = ["data", "reshape", "plan", "--input", source, "--timestamp", "time", "--variable", "metric",
            "--value", "value", "--feature", "x", "--timezone", "UTC"]  # fmt: skip
    code, ready = invoke(tmp_path, *base, "--output", "first", "--timestamp-format", "%m/%d/%Y %H:%M")
    assert code == 0 and ready["status"] == "ok" and ready["questions"] == [], ready
    plan = tmp_path / "first" / "plan.json"
    for extra in ([], ["--reading", "value", '{"missing": []}']):
        code, again = invoke(tmp_path, "data", "reshape", "plan", "--input", source, "--confirmed-plan", plan,
                             "--output", f"again{len(extra)}", *extra)  # fmt: skip
        assert code == 0 and again["status"] == "ok" and again["questions"] == [], again


def test_a_reshape_plan_blocked_at_its_size_bound_is_described_not_internal(tmp_path, monkeypatch):
    from ai4ts.data_protocols import reshape

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(reshape, "MAX_PLAN_BYTES", 2000, raising=False)
    source = tmp_path / "long.csv"
    source.write_text("time,metric,value\n" + "".join(f"2024-02-01T{h:02}:00:00Z,x,{h}\n" for h in range(6)))
    code, response = invoke(tmp_path, "data", "reshape", "plan", "--input", source, "--timestamp", "time",
                            "--variable", "metric", "--value", "value", "--feature", "x", "--output", "big")  # fmt: skip
    assert code == 1 and [item.get("reason") for item in response["diagnostics"]] == ["RESOURCE_LIMIT_EXCEEDED"], (
        response
    )
    saved = json.loads((tmp_path / "big" / "plan.json").read_text(encoding="utf-8"))
    for entry in (response["diagnostics"][0], saved["diagnostics"][0]):  # the budget's own remedy, not forecasting's
        assert entry["details"]["limit"] == "declaration_bytes" and "details.limit" in entry["fix"], entry
        assert "post-training" not in entry["fix"], entry
