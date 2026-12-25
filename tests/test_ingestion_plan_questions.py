"""Every ingestion plan asks the same questions, from the CLI or the library, and replays ask them again.

Declared roles and a declared order are never asked about.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pandas as pd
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
        "--split-policy", "chronological", "--window-size", "4", "--output", str(tmp_path / "p"), "--json",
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
    "two clocks under rows declared as time": (
        "time,time2,x",
        lambda h, t: f"{t},{t},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order", "rows_are_time": True},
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
    "a repeating unused clock under rows declared as time": (
        "time,key,x",
        lambda h, t: f"{HOURS[h // 2]},{'ab'[h % 2]},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order", "rows_are_time": True},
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
        ("--sample-id", roles.get("sample_id_col")),
        ("--features", ",".join(roles.get("feature_cols") or ()) or None),
        ("--split-policy", options.get("split_policy")),
        ("--anomaly-rate", options.get("anomaly_rate")),
        ("--window-size", 6),
    ):
        if value is not None:
            args += [option, str(value)]
    if options.get("rows_are_time"):
        args.append("--rows-are-time")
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
        "--split-policy", "chronological", "--anomaly-rate", "0.1", "--window-size", "6",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    asked = {question["reason"]: question for question in json.loads(reply.stdout)["questions"]}
    choice = {item["value"]: item for item in asked["LABEL_ROLE_AMBIGUOUS"]["choices"]}["input"]
    assert choice["args"] == ["--features", "x,flag"]
    roles["feature_cols"] = choice["args"][1].split(",")
    reply, saved = cli_plan(path, "anomaly_detection", roles, options, tmp_path / "q")
    assert (reply["status"], saved["status"]) == ("ok", "ready")


def test_every_series_too_short_for_a_window_is_named(tmp_path):
    path = tmp_path / "short.csv"
    sizes = {"a": 200, "b": 20, "c": 200, "d": 22}
    path.write_text(
        "time,unit,x\n"
        + "".join(
            f"2024-01-{1 + h // 24:02}T{h % 24:02}:00:00Z,{unit},{h % 7}\n"
            for unit in sizes
            for h in range(sizes[unit])
        )
    )
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "forecasting", "--timestamp", "time", "--sample-id", "unit",
        "--features", "x", "--target-features", "x", "--split-policy", "entity_chronological", "--window-size", "4",
        "--n-pred-steps", "2", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    (refused,) = json.loads(reply.stdout)["diagnostics"]
    assert refused["reason"] == "SPLIT_SUPPORT_TOO_SHORT"
    assert (refused["details"]["entities"], refused["details"]["entities_total"]) == (["b", "d"], 2)


def test_a_column_without_a_training_value_is_named(tmp_path):
    """A sensor that was installed late has readings, but none that a method could learn from."""
    path = tmp_path / "late.csv"
    rows = [f"2024-01-{1 + h // 24:02}T{h % 24:02}:00:00Z,{h % 7},{h % 5 if h > 80 else ''}" for h in range(100)]
    long = "n" * 257  # Counted, but too long for the details.
    path.write_text(f"time,x,late,{long}\n" + "".join(f"{row},\n" for row in rows))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "imputation", "--timestamp", "time", "--features", f"x,late,{long}",
        "--split-policy", "chronological", "--window-size", "4", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 1, reply.output
    details = {"role": "train", "measured": 0, "minimum": 1, "unit": "values"}
    details |= {"columns": ["late"], "columns_total": 2}
    assert_produced(json.loads(reply.stdout), REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "empty_column", details=details)


@pytest.mark.parametrize("names", [["z" * 257], [f"a{i}" for i in range(21)]], ids=["long", "many"])
def test_incomplete_column_list(tmp_path, names):
    path = tmp_path / "readings.csv"
    features = ",".join(["x", *names])
    rows = [f"2024-01-01T{h:02}:00:00Z,{h}" + "," * len(names) for h in range(24)]
    path.write_text(f"time,{features}\n" + "\n".join(rows))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "imputation", "--timestamp", "time", "--features", features,
        "--split-policy", "chronological", "--window-size", "4", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    (item,) = json.loads(reply.stdout)["diagnostics"]
    assert item["reason"] == "SPLIT_SUPPORT_TOO_SHORT"
    assert item["details"]["columns"] == ([] if len(names) == 1 else names[:20])
    assert item["details"]["columns_total"] == len(names)
    for text in (item["message"], item["fix"]):
        assert "more columns" in text.lower() and "every numeric column" in text and "training rows" in text


def test_a_split_role_shorter_than_one_forecast_window_names_the_role(tmp_path):
    """The refusal names the role, the entity and the rows it needs, with a fix that changes one of them."""
    path = tmp_path / "short.csv"
    path.write_text("time,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7}\n" for h in range(20)))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "forecasting", "--timestamp", "time", "--features", "x",
        "--target-features", "x", "--split-policy", "chronological", "--window-size", "4", "--n-pred-steps", "2",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 1, reply.output
    details = {"role": "val", "entity": "0", "measured": 2, "minimum": 6, "unit": "rows"}
    details |= {"series_rows": 20, "series_rows_needed": 60, "longest_horizon": 0}
    assert_produced(json.loads(reply.stdout), REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "window", details=details)
    saved = json.loads((tmp_path / "p" / "plan.json").read_text())["errors"]
    assert (
        "about 60 rows; the longest here has 20. In these data, a window and its horizon can take at most 2" in saved[0]
    )


@pytest.mark.parametrize("rows, longest", [(59, 1), (60, 2), (69, 2), (70, 3)])
def test_the_longest_horizon_named_for_short_data_is_the_longest_accepted(tmp_path, rows, longest):
    path = tmp_path / "short.csv"
    clock = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    pd.DataFrame({"time": clock, "x": np.arange(rows) % 7}).to_csv(path, index=False)

    def plan(horizon):
        return create_ingestion_plan(
            path, "forecasting", ROLES, "chronological", window_size=4, horizon=horizon, targets=["x"]
        )  # fmt: skip

    (refused,) = plan(9)["diagnostics"]
    assert refused["details"]["longest_horizon"] == longest
    assert plan(longest)["status"] == "ready" and plan(longest + 1)["status"] == "blocked"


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
            "x,y", "--split-policy", "chronological", "--window-size", "6", "--output", str(tmp_path / "p"), "--json"]  # fmt: skip
    reply = json.loads(CliRunner().invoke(cli, args).stdout)
    assert [question["reason"] for question in reply["questions"]] == ["SOURCE_SEGMENTS_AMBIGUOUS"]


def test_the_input_answer_keeps_a_flag_the_account_took_for_an_entity(tmp_path):
    """With a declared entity, a flag constant within each series is still declared an input by that answer."""
    path = tmp_path / "sites.csv"
    path.write_text(
        "time,site,x,flag\n" + "".join(f"{HOURS[h]},{s},{h % 7},{int(s == 'b')}\n" for h in range(144) for s in "ab")
    )
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "anomaly_detection", "--timestamp", "time", "--sample-id",
        "site", "--split-policy", "entity_chronological", "--window-size", "6", "--anomaly-rate", "0.1",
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
    """Entity ids 0 and 1 declared with --sample-id are not a flag; supplying the features makes the plan ready."""
    path = tmp_path / "sites.csv"
    path.write_text("time,site,x\n" + "".join(f"{HOURS[h]},{s},{h % 7}\n" for h in range(144) for s in (0, 1)))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "anomaly_detection", "--timestamp", "time", "--sample-id",
        "site", "--split-policy", "entity_chronological", "--window-size", "6", "--anomaly-rate", "0.1",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert [question["reason"] for question in json.loads(reply.stdout)["questions"]] == ["ROLES_UNDECLARED"]
    roles = {"timestamp_col": "time", "sample_id_col": "site", "feature_cols": ["x"]}
    reply, saved = cli_plan(
        path, "anomaly_detection", roles, {"split_policy": "entity_chronological", "anomaly_rate": 0.1}, tmp_path / "q"
    )
    assert (reply["status"], saved["roles"]["sample_id_col"], saved["roles"]["feature_cols"]) == ("ok", "site", ["x"])


@pytest.fixture
def clockless(tmp_path):
    """One series without a clock: a level and a measurement whose -999 cells may be a missing-value code."""
    path = tmp_path / "clockless.csv"
    path.write_text("load,other\n" + "".join(f"{50 + h % 9},{-999 if h % 6 == 0 else h % 7}\n" for h in range(120)))
    return path


FORECAST = {"task": "forecasting", "window_size": 4, "horizon": 2, "targets": ["load"]}
CLOCKLESS = {"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["load"]}


def test_rows_as_time_is_recorded_only_when_declared(clockless):
    """A plan made without the declaration keeps its bytes; with it, the request and the confirmation record it."""
    before = create_ingestion_plan(clockless, roles=CLOCKLESS, split_policy="row_order", **FORECAST)
    declared = create_ingestion_plan(
        clockless, roles=CLOCKLESS, split_policy="row_order", rows_are_time=True, **FORECAST
    )
    assert before["status"] == declared["status"] == "ready"
    assert "rows_are_time" not in before["request"] and "time" not in before["confirmation"]
    assert declared["request"]["rows_are_time"] is True
    assert declared["confirmation"]["time"] == "rows declared to stand in for time"
    assert validate_ingestion_plan(declared, clockless) == declared


def test_rows_as_time_beside_a_clock_is_a_usage_refusal(clockless, tmp_path):
    roles = dict(CLOCKLESS, timestamp_col="load")
    plan = create_ingestion_plan(clockless, roles=roles, split_policy="chronological", rows_are_time=True, **FORECAST)
    assert plan["status"] == "blocked" and plan["diagnostics"][0]["reason"] == "PLAN_OPTIONS_INVALID"
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(clockless), "--task", "forecasting", "--features", "load", "--timestamp", "load",
        "--rows-are-time", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 2, reply.output
    (refused,) = json.loads(reply.stdout)["diagnostics"]
    assert (refused["reason"], refused["details"]) == ("PLAN_OPTIONS_INVALID", {"check": "rows_are_time"})


def test_a_duration_without_a_clock_is_refused_with_its_reason(clockless):
    plan = create_ingestion_plan(
        clockless, roles=CLOCKLESS, split_policy="row_order", **dict(FORECAST, window_size="24h")
    )
    (refused,) = plan["diagnostics"]
    assert (refused["reason"], refused["details"]) == ("PLAN_OPTIONS_INVALID", {"check": "duration"}), refused


def test_a_clockless_reading_is_composed_with_rows_as_time_and_inherited(clockless, tmp_path):
    from ai4ts.data_protocols.preparation.composition import compose_sources, verify_composition

    roles = dict(CLOCKLESS, feature_cols=["load", "other"])
    asked = create_ingestion_plan(clockless, roles=roles, split_policy="chronological", rows_are_time=True, **FORECAST)
    (question,) = asked["questions"]
    assert (question["reason"], question["target"]) == ("VALUE_READING_UNDECLARED", "other")
    root = tmp_path / "composed"
    result = compose_sources(
        [clockless], output=root, rows_are_time=True, value_readings_by_column={"other": {"missing": ["-999"]}}
    )
    assert (result["rows_are_time"], result["output_timestamp"], result["timezone"]) == (True, None, None)
    saved = json.loads((root / "result.json").read_text())
    verify_composition(root, root / "data.csv", saved)
    plan = create_ingestion_plan(
        root / "data.csv", roles=roles, split_policy="chronological", temporal_result=str(root), **FORECAST
    )
    assert plan["status"] == "ready", plan
    assert plan["confirmation"]["time"] == "rows declared to stand in for time"
    assert "rows_are_time" not in plan["request"]  # inherited, so a replay inherits it again
    assert validate_ingestion_plan(plan, root / "data.csv") == plan


@pytest.mark.parametrize(
    "options",
    [("--timezone", "UTC"), ("--output-timestamp", "t"), ("--timestamp-column", "load"), ("--epoch-unit", "s")],
)
def test_compose_rows_as_time_takes_no_clock_option(clockless, tmp_path, options):
    reply = CliRunner().invoke(cli, [
        "data", "compose", "--input", str(clockless), "--rows-are-time", *options, "--output", str(tmp_path / "c"),
        "--json",
    ])  # fmt: skip
    assert reply.exit_code == 2, reply.output
    (refused,) = json.loads(reply.stdout)["diagnostics"]
    assert (refused["reason"], refused["details"]["check"]) == ("COMPOSITION_OPTIONS_INVALID", "clock")


def test_a_reading_asked_beside_an_unused_clock_composes_with_that_clock(coded, tmp_path):
    """The plan was not given --timestamp; the reading's answer still names the one ISO clock compose needs."""
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(coded), "--task", "imputation", "--features", "x", "--split-policy",
        "chronological", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    (question,) = [
        item for item in json.loads(reply.stdout)["questions"] if item["reason"] == "VALUE_READING_UNDECLARED"
    ]
    argv = question["choices"][0]["argv"]
    assert argv[argv.index("--timestamp-column") + 1] == "time", argv


@pytest.fixture
def directed(tmp_path):
    path = tmp_path / "directed.csv"
    letters = ["N", "E", "S", "W"]
    path.write_text("time,load,direction\n" + "".join(
        f"2024-02-{1 + h // 48:02}T{h % 48 // 2:02}:{30 * (h % 2):02}:00Z,{50 + h % 9},{letters[h % 4]}\n" for h in range(120)
    ))  # fmt: skip
    return path


def test_covariate_options_merge_and_a_column_declared_twice_is_refused(directed, tmp_path):
    rule = '{"role": "past", "kind": "categorical"}'
    base = [
        "data", "plan", "--input", str(directed), "--task", "forecasting", "--timestamp", "time", "--features",
        "load,direction", "--target-features", "load", "--window-size", "4", "--n-pred-steps", "2",
        "--split-policy", "chronological",
    ]  # fmt: skip
    reply = CliRunner().invoke(
        cli, [*base, "--covariate", "direction", rule, "--output", str(tmp_path / "a"), "--json"]
    )
    assert reply.exit_code == 0, reply.output
    assert json.loads(reply.stdout)["data"]["covariate_roles"] == [
        {"column": "direction", "role": "past", "kind": "categorical"}
    ]
    declared = tmp_path / "covariates.json"
    declared.write_text(json.dumps({"direction": json.loads(rule)}))
    reply = CliRunner().invoke(cli, [
        *base, "--covariates", str(declared), "--covariate", "direction", rule, "--output", str(tmp_path / "b"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 2, reply.output
    (refused,) = json.loads(reply.stdout)["diagnostics"]
    assert (refused["reason"], refused["details"]) == ("PLAN_OPTIONS_INVALID", {"check": "duplicate_covariate"})


def test_covariates_outside_forecasting_have_a_reason(directed):
    plan = create_ingestion_plan(
        directed, "imputation", roles=dict(ROLES, feature_cols=["load"]), split_policy="chronological",
        window_size=4, covariates={"load": {"role": "past", "kind": "numeric"}},
    )  # fmt: skip
    (refused,) = plan["diagnostics"]
    assert (refused["reason"], refused["details"]) == ("PLAN_OPTIONS_INVALID", {"check": "covariates"})


def test_a_covariate_rule_that_is_not_an_object_is_refused(directed, tmp_path):
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(directed), "--task", "forecasting", "--timestamp", "time", "--features",
        "load,direction", "--covariate", "direction", "categorical", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 2, reply.output
    (refused,) = json.loads(reply.stdout)["diagnostics"]
    assert (refused["reason"], refused["details"]) == ("PLAN_OPTIONS_INVALID", {"check": "covariate"})


def test_a_saved_clockless_plan_that_relied_on_its_split_policy_is_planned_again(clockless, monkeypatch):
    """A ready plan of an earlier library, where chronological stood in for rows as time, is refused on replay."""
    from ai4ts.data_protocols.preparation import ingestion_plans

    original = ingestion_plans.account_columns
    with monkeypatch.context() as patch:
        # The earlier reader: an explicit split policy declared that rows stand in for time.
        patch.setattr(ingestion_plans, "account_columns", lambda *a, **k: original(*a, **dict(k, rows_are_time=True)))
        earlier = create_ingestion_plan(clockless, roles=CLOCKLESS, split_policy="chronological", **FORECAST)
    assert earlier["status"] == "ready" and "rows_are_time" not in earlier["request"], earlier
    with pytest.raises(ValueError) as caught:
        validate_ingestion_plan(earlier, clockless)
    details = {"plan_kind": "ingestion", "path": "plan.json", "check": "question", "question": "CLOCK_UNDECLARED"}
    assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "PLAN_CHANGED", "time_open", details=details)
    again = create_ingestion_plan(
        clockless, roles=CLOCKLESS, split_policy="chronological", rows_are_time=True, **FORECAST
    )
    assert validate_ingestion_plan(again, clockless) == again
