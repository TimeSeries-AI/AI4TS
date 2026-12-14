"""Every ingestion plan asks the same questions, from the CLI or the library, and replays ask them again.

Declared roles and a declared order are never asked about.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan, validate_ingestion_plan
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

ROLES = {"sample_id_col": None, "timestamp_col": "time", "label_col": None, "feature_cols": ["x"]}


@pytest.fixture
def coded(tmp_path):
    """A clock and one measurement whose -999 cells may be a missing-value code."""
    path = tmp_path / "coded.csv"
    rows = "".join(f"2024-02-01T{h:02}:00:00Z,{-999 if h % 6 == 0 else h % 7}\n" for h in range(24))
    path.write_text("time,x\n" + rows)
    return path


def test_the_python_plan_asks_the_reading_the_cli_plan_asks(coded, tmp_path):
    """A caller of the library, such as an agent's prepare command, never gets -999 read as a number."""
    planned = create_ingestion_plan(coded, "imputation", roles=ROLES, split_policy="chronological", window_size=4)
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(coded), "--task", "imputation", "--timestamp", "time", "--features", "x",
        "--split_policy", "chronological", "--window_size", "4", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 0, reply.output
    saved = json.loads((tmp_path / "p" / "plan.json").read_text())
    assert planned["status"] == saved["status"] == "needs_clarification"
    assert planned["questions"] == saved["questions"]
    (question,) = planned["questions"]
    assert (question["reason"], question["target"]) == ("VALUE_READING_UNDECLARED", "x")


def test_a_python_plan_that_read_codes_as_numbers_is_planned_again(coded, monkeypatch):
    """A ready plan of an earlier library, which never asked, is refused on replay with the column to answer for."""
    from ai4ts.data_protocols.preparation import values

    with monkeypatch.context() as patch:
        patch.setattr(values, "candidate_rules", lambda raw: [])  # the earlier reader: no reading is ever asked
        earlier = create_ingestion_plan(coded, "imputation", roles=ROLES, split_policy="chronological", window_size=4)
    assert earlier["status"] == "ready", earlier
    with pytest.raises(ValueError) as caught:
        prepare_for_pypots(coded, task="imputation", window_size=4, ingestion_plan=earlier)
    details = {"plan_kind": "ingestion", "path": "plan.json", "check": "reading", "column": "x"}
    assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "PLAN_CHANGED", "reading_open", details=details)


HOURS = [f"2024-02-{1 + h // 24:02}T{h % 24:02}:00:00Z" for h in range(144)]
OPEN = {"sample_id_col": None, "timestamp_col": None, "label_col": None}
# Sources whose roles and order the caller declared: nothing about them is asked.
DECLARED = {
    "a 0/1 measurement in anomaly detection": (
        "time,x,flag",
        lambda h, t: f"{t},{h % 7},{h % 2}",
        "anomaly_detection",
        {"timestamp_col": "time", "feature_cols": ["x", "flag"]},
        {"split_policy": "chronological", "anomaly_rate": 0.1},
    ),
    "a 0/1 column left out": (
        "time,x,flag",
        lambda h, t: f"{t},{h % 7},{h % 2}",
        "anomaly_detection",
        {"timestamp_col": "time", "feature_cols": ["x"]},
        {"split_policy": "chronological", "anomaly_rate": 0.1},
    ),
    "two clocks under declared row order": (
        "time,time2,x",
        lambda h, t: f"{t},{t},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order"},
    ),
    "an unused clock that is not ISO": (
        "time,other,x",
        lambda h, t: f"{t},{h % 28 + 1:02}/02/2024 01:00,{h % 7}",
        "imputation",
        {"timestamp_col": "time", "feature_cols": ["x"]},
        {"split_policy": "chronological"},
    ),
    "date parts under declared row order": (
        "year,month,day,hour,x",
        lambda h, t: f"2024,2,{1 + h // 24},{h % 24},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order"},
    ),
    "a repeating unused clock under declared row order": (
        "time,key,x",
        lambda h, t: f"{HOURS[h // 2]},{'ab'[h % 2]},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order"},
    ),
}


def write(path, header, row):
    path.write_text(header + "\n" + "".join(row(h, t) + "\n" for h, t in enumerate(HOURS)))
    return path


def cli_plan(path, task, roles, options, output):
    """`ai4ts-cli data plan` with the same declarations as a library call."""
    args = ["data", "plan", "--input", str(path), "--task", task, "--output", str(output), "--json"]
    for option, value in (
        ("--timestamp", roles.get("timestamp_col")),
        ("--sample_id", roles.get("sample_id_col")),
        ("--features", ",".join(roles.get("feature_cols") or ()) or None),
        ("--split_policy", options.get("split_policy")),
        ("--anomaly_rate", options.get("anomaly_rate")),
        ("--window_size", 6),
    ):
        if value is not None:
            args += [option, str(value)]
    reply = CliRunner().invoke(cli, args)
    assert reply.exit_code == 0, reply.output
    return json.loads(reply.stdout), json.loads((output / "plan.json").read_text())


@pytest.mark.parametrize("case", DECLARED)
def test_declared_roles_and_order_are_not_asked_about(tmp_path, case):
    """The CLI and the library make the same ready plan, as earlier library versions made it, and it replays."""
    header, row, task, roles, options = DECLARED[case]
    path = write(tmp_path / "source.csv", header, row)
    planned = create_ingestion_plan(path, task, roles={**OPEN, **roles}, window_size=6, **options)
    assert planned["status"] == "ready", planned.get("questions")
    assert validate_ingestion_plan(planned, path) is planned
    reply, saved = cli_plan(path, task, roles, options, tmp_path / "p")
    assert (reply["status"], reply["questions"], saved["status"]) == ("ok", [], "ready")


# Sources with an open semantic the caller did not declare: every caller is asked the same.
OPEN_CASES = {
    "a missing-value code": (
        "time,x",
        lambda h, t: f"{t},{-999 if h % 6 == 0 else h % 7}",
        {"timestamp_col": "time"},
        {"split_policy": "chronological"},
        ["VALUE_READING_UNDECLARED"],
    ),
    "two series on one clock": (
        "time,site,x",
        lambda h, t: f"{HOURS[h // 2]},{'ab'[h % 2]},{h % 7}",
        {"timestamp_col": "time"},
        {"split_policy": "chronological"},
        ["ENTITY_AMBIGUOUS"],
    ),
    "a long layout": (
        "time,key,var,x",
        lambda h, t: f"{HOURS[h // 4]},{'pq'[h % 2]},{'uv'[h // 2 % 2]},{h % 7}",
        {"timestamp_col": "time"},
        {"split_policy": "chronological"},
        ["LAYOUT_KEYS_AMBIGUOUS"],
    ),
    "no clock and no order": (
        "x,y",
        lambda h, t: f"{h % 7},{h % 5}",
        {},
        {},
        ["CLOCK_UNDECLARED", "SPLIT_POLICY_UNDECLARED"],
    ),
}


@pytest.mark.parametrize("case", OPEN_CASES)
def test_the_cli_and_the_library_ask_the_same_questions(tmp_path, case):
    """A library caller, such as an agent's prepare command, is never planned by a default the CLI would ask about."""
    header, row, roles, options, reasons = OPEN_CASES[case]
    path = write(tmp_path / "source.csv", header, row)
    roles = {**OPEN, "feature_cols": ["x"], **roles}
    planned = create_ingestion_plan(path, "imputation", roles=roles, window_size=6, **options)
    reply, saved = cli_plan(path, "imputation", roles, options, tmp_path / "p")
    assert [question["reason"] for question in planned["questions"]] == reasons
    assert planned["questions"] == saved["questions"]
    assert [question["reason"] for question in reply["questions"]] == reasons


def test_a_declared_feature_is_not_offered_as_the_entity(tmp_path):
    """Only undeclared columns are entity candidates; the declared measurement is not one."""
    header, row, roles, options, _ = OPEN_CASES["two series on one clock"]
    path = write(tmp_path / "source.csv", header, row)
    planned = create_ingestion_plan(path, "imputation", roles={**OPEN, "feature_cols": ["x"], **roles}, **options)
    (question,) = planned["questions"]
    assert question["details"]["candidates"] == ["site"]


def test_answering_that_a_flag_is_an_input_declares_the_features(tmp_path):
    """Without declared features the label question's input answer sets them, so it is not asked again."""
    path = write(tmp_path / "source.csv", "time,x,flag", lambda h, t: f"{t},{h % 7},{h % 2}")
    options = {"split_policy": "chronological", "anomaly_rate": 0.1}
    roles = {"timestamp_col": "time"}
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "anomaly_detection", "--timestamp", "time",
        "--split_policy", "chronological", "--anomaly_rate", "0.1", "--window_size", "6",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    asked = {question["reason"]: question for question in json.loads(reply.stdout)["questions"]}
    choice = {item["value"]: item for item in asked["LABEL_ROLE_AMBIGUOUS"]["choices"]}["input"]
    assert choice["args"] == ["--features", "x,flag"]
    roles["feature_cols"] = choice["args"][1].split(",")
    reply, saved = cli_plan(path, "anomaly_detection", roles, options, tmp_path / "q")
    assert (reply["status"], saved["status"]) == ("ok", "ready")


def test_a_split_role_shorter_than_one_forecast_window_names_the_role(tmp_path):
    """The refusal names the role, the entity and the rows it needs, with a fix that changes one of them."""
    path = tmp_path / "short.csv"
    path.write_text("time,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7}\n" for h in range(20)))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "forecasting", "--timestamp", "time", "--features", "x",
        "--target_features", "x", "--split_policy", "chronological", "--window_size", "4", "--n_pred_steps", "2",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 1, reply.output
    details = {"role": "val", "entity": "0", "measured": 2, "minimum": 6, "unit": "rows"}
    assert_produced(json.loads(reply.stdout), REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "window", details=details)


def test_a_saved_result_handed_to_a_library_plan_keeps_its_readings(coded, tmp_path):
    """-999 kept as a value by compose is not asked about again when its data.csv is planned as that result."""
    import shutil

    from ai4ts.derived_sources import result_reference

    composed = tmp_path / "kept"
    reply = CliRunner().invoke(cli, [
        "data", "compose", "--input", str(coded), "--timestamp-column", "time", "--single-series",
        "--reading", "x", '{"missing": []}', "--output", str(composed), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 0, reply.output
    shutil.copy(composed / "data.csv", composed / "copy.csv")
    assert result_reference(composed / "data.csv") == {"temporal_result": str(composed)}
    assert result_reference(composed / "copy.csv") == result_reference(coded) == {}
    reference = result_reference(composed / "data.csv")
    planned = create_ingestion_plan(
        composed / "data.csv", "imputation", roles=ROLES, split_policy="chronological", window_size=4, **reference
    )
    assert planned["status"] == "ready", planned.get("questions")
    arrays = prepare_for_pypots(composed / "data.csv", task="imputation", window_size=4, ingestion_plan=planned)
    assert float(np.nanmin(arrays["X"])) == -999.0  # holdout positions are NaN


def test_a_declared_measurement_does_not_settle_which_series_each_source_is(tmp_path):
    """A measurement constant in each composed source is not the entity, so the sources are still asked about."""
    from ai4ts.data_protocols.preparation.composition import compose_sources

    for index, level in enumerate((10, 20)):
        rows = "".join(f"{HOURS[72 * index + h]},{level},{h % 7}\n" for h in range(72))
        (tmp_path / f"part-{index}.csv").write_text("time,x,y\n" + rows)
    composed = tmp_path / "composed"
    compose_sources([tmp_path / "part-0.csv", tmp_path / "part-1.csv"], timestamp_column="time", output=composed)
    roles = {**OPEN, "timestamp_col": "time", "feature_cols": ["x", "y"]}
    options = {"split_policy": "chronological"}
    planned = create_ingestion_plan(
        composed / "data.csv", "imputation", roles=roles, window_size=6, temporal_result=composed, **options
    )
    assert [question["reason"] for question in planned["questions"]] == ["SOURCE_SEGMENTS_AMBIGUOUS"]
    args = ["data", "plan", "--result", str(composed), "--task", "imputation", "--timestamp", "time", "--features",
            "x,y", "--split_policy", "chronological", "--window_size", "6", "--output", str(tmp_path / "p"), "--json"]  # fmt: skip
    reply = json.loads(CliRunner().invoke(cli, args).stdout)
    assert [question["reason"] for question in reply["questions"]] == ["SOURCE_SEGMENTS_AMBIGUOUS"]


def test_the_input_answer_keeps_a_flag_the_account_took_for_an_entity(tmp_path):
    """With a declared entity, a flag constant within each series is still declared an input by that answer."""
    path = tmp_path / "sites.csv"
    path.write_text(
        "time,site,x,flag\n" + "".join(f"{HOURS[h]},{s},{h % 7},{int(s == 'b')}\n" for h in range(144) for s in "ab")
    )
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "anomaly_detection", "--timestamp", "time", "--sample_id",
        "site", "--split_policy", "entity_chronological", "--window_size", "6", "--anomaly_rate", "0.1",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    asked = {question["reason"]: question for question in json.loads(reply.stdout)["questions"]}
    choice = {item["value"]: item for item in asked["LABEL_ROLE_AMBIGUOUS"]["choices"]}["input"]
    assert choice["args"] == ["--features", "x,flag"]
    roles = {"timestamp_col": "time", "sample_id_col": "site", "feature_cols": choice["args"][1].split(",")}
    options = {"split_policy": "entity_chronological", "anomaly_rate": 0.1}
    reply, saved = cli_plan(path, "anomaly_detection", roles, options, tmp_path / "q")
    assert (reply["status"], saved["roles"]["feature_cols"]) == ("ok", ["x", "flag"])


def test_a_declared_binary_entity_is_not_asked_about_as_a_label(tmp_path):
    """Entity ids 0 and 1 declared with --sample_id are not a flag; supplying the features makes the plan ready."""
    path = tmp_path / "sites.csv"
    path.write_text("time,site,x\n" + "".join(f"{HOURS[h]},{s},{h % 7}\n" for h in range(144) for s in (0, 1)))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "anomaly_detection", "--timestamp", "time", "--sample_id",
        "site", "--split_policy", "entity_chronological", "--window_size", "6", "--anomaly_rate", "0.1",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert [question["reason"] for question in json.loads(reply.stdout)["questions"]] == ["ROLES_UNDECLARED"]
    roles = {"timestamp_col": "time", "sample_id_col": "site", "feature_cols": ["x"]}
    reply, saved = cli_plan(
        path, "anomaly_detection", roles, {"split_policy": "entity_chronological", "anomaly_rate": 0.1}, tmp_path / "q"
    )
    assert (reply["status"], saved["roles"]["sample_id_col"], saved["roles"]["feature_cols"]) == ("ok", "site", ["x"])
