"""Real producers for every AI4TS question reason and answer binding."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
import pytest

from ai4ts.data_protocols.contracts.entries import Clarification
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
from ai4ts.data_protocols.profiling.analysis_plans import create_analysis_plan
from ai4ts.data_protocols.profiling.column_account import account_columns
from ai4ts.data_protocols.tabular.merge import create_merge_plan
from ai4ts.data_protocols.tabular.reshape import create_reshape_plan
from ai4ts.data_protocols.temporal.plans import create_temporal_plan
from tests.test_merge import sources
from tests.test_questions import invoke, run, source
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage


def witness(document, reason, details=None):
    item = assert_produced(document, REGISTRY, reason, None, details=details)
    assert item["why"] == REGISTRY["reasons"][reason]["why"] or (
        reason == "ROLES_UNDECLARED" and item["target"] == "--label"
    )
    return item


ROLES = {"sample_id_col": None, "timestamp_col": "timestamp", "feature_cols": ["load"], "label_col": None}


@pytest.mark.parametrize(
    "task,kwargs,reason",
    [
        ("forecasting", {}, "ROLES_UNDECLARED"),
        ("forecasting", {"roles": ROLES}, "SPLIT_POLICY_UNDECLARED"),
        ("forecasting", {"roles": ROLES}, "WINDOW_UNDECLARED"),
        ("forecasting", {"roles": ROLES}, "HORIZON_UNDECLARED"),
        ("forecasting", {"roles": ROLES}, "TARGETS_UNDECLARED"),
        ("clustering", {"roles": ROLES}, "CLUSTER_COUNT_UNDECLARED"),
        ("anomaly_detection", {"roles": ROLES}, "ANOMALY_RATE_UNDECLARED"),
    ],
)
def test_ingestion_questions(tmp_path, task, kwargs, reason):
    plan = create_ingestion_plan(source(tmp_path), task, **kwargs)
    witness(plan, reason)
    assert plan["status"] == "needs_clarification"


def test_classification_label_answer(tmp_path):
    data = tmp_path / "samples.csv"
    data.write_text(
        "id,x,class_name\n"
        + "".join(f"sample-{i},{j + i},{'A' if i % 2 else 'B'}\n" for i in range(30) for j in range(5))
    )
    args = [
        "data",
        "plan",
        "--input",
        data,
        "--task",
        "classification",
        "--sample-id",
        "id",
        "--features",
        "x",
        "--split-policy",
        "entity",
        "--window-size",
        "5",
        "--output",
        tmp_path / "plan",
    ]
    code, response = invoke(tmp_path, *args)
    assert code == 0 and response["status"] == "needs_input", response
    q = witness(response, "ROLES_UNDECLARED")
    assert q["question"] == "Which column holds the class of each sample, the answer to learn?"
    assert q["answer"]["form"] == "supply" and q["answer"]["option"] == "--label"
    old = tmp_path / "plan" / "plan.json"
    before = old.read_bytes()
    assert json.loads(before)["unresolved"] == ["Classification requires a confirmed sample label"]
    code, next_response = run(tmp_path, q["answer"]["argv"], "--label", "class_name")
    assert code == 0 and next_response["status"] == "ok", next_response
    assert old.read_bytes() == before
    from ai4ts.data_protocols.contracts.entries import PlanNotReady
    from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
    from ai4ts.tsa_cli_core import from_error

    with pytest.raises(PlanNotReady) as exc:
        validate_ingestion_plan(json.loads(before), data)
    assert_produced(from_error(exc.value, "ai4ts-cli"), REGISTRY, "PLAN_NOT_READY", "bound_or_unknown")
    assert old.read_bytes() == before


@pytest.mark.parametrize(
    "reason",
    ["STL_PERIOD_UNDECLARED", "PERIOD_RANGE_UNDECLARED", "SEASONAL_PERIOD_UNDECLARED", "TIME_BASIS_UNDECLARED"],
)
def test_analysis_questions(tmp_path, reason):
    path = source(tmp_path)
    kwargs = {"roles": ROLES}
    if reason == "STL_PERIOD_UNDECLARED":
        kwargs["methods"] = ["stl"]
    elif reason == "PERIOD_RANGE_UNDECLARED":
        kwargs["methods"] = ["lombscargle"]
    elif reason == "SEASONAL_PERIOD_UNDECLARED":
        kwargs.update(kind="forecast-baselines", split_policy="chronological", targets=["load"])
    else:
        kwargs["roles"] = dict(ROLES, timestamp_col=None)
    plan = create_analysis_plan(path, **kwargs)
    witness(plan, reason)


@pytest.mark.parametrize(
    "reason",
    [
        "CLOCK_AMBIGUOUS",
        "CLOCK_UNDECLARED",
        "DATE_PARTS_UNDECLARED",
        "ENTITY_AMBIGUOUS",
        "ENTITY_UNDECLARED",
        "LABEL_ROLE_AMBIGUOUS",
        "LAYOUT_KEYS_AMBIGUOUS",
        "TIMESTAMP_FORMAT_UNDECLARED",
        "TIMESTAMP_FORMAT_AMBIGUOUS",
        "VALUE_READING_UNDECLARED",
    ],
)
def test_column_questions(tmp_path, reason):
    p = tmp_path / "table.csv"
    if reason == "CLOCK_AMBIGUOUS":
        p.write_text(
            "clock,other,x\n2024-01-01T00:00:00Z,2024-02-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2024-02-01T01:00:00Z,4\n"
        )
    elif reason == "CLOCK_UNDECLARED":
        p.write_text("x,y\n1,3\n4,9\n7,2\n")
    elif reason == "DATE_PARTS_UNDECLARED":
        p.write_text("year,month,day,hour,x\n2024,1,1,0,1\n2024,1,1,1,4\n")
    elif reason == "ENTITY_AMBIGUOUS":
        p.write_text(
            "clock,id,site,x\n"
            + "".join(
                f"2024-01-01T{h:02}:00:00Z,{i},{'north' if i == 'a' else 'south'},{h + 3}\n"
                for h in range(3)
                for i in "ab"
            )
        )
    elif reason == "ENTITY_UNDECLARED":
        p.write_text("clock,x\n2024-01-01T00:00:00Z,2\n2024-01-01T00:00:00Z,2\n2024-01-01T01:00:00Z,4\n")
    elif reason == "LABEL_ROLE_AMBIGUOUS":
        p.write_text("clock,x,label\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h + 3},{h % 2}\n" for h in range(6)))
    elif reason == "LAYOUT_KEYS_AMBIGUOUS":
        p.write_text(
            "clock,line,channel,reading\n"
            + "".join(
                f"2024-02-01T{h:02}:00Z,{a},{b},{100 * h + 10 * (a == 'right') + (b == 'outlet')}\n"
                for h in range(3)
                for a in ("left", "right")
                for b in ("inlet", "outlet")
            )
        )
    elif reason == "TIMESTAMP_FORMAT_UNDECLARED":
        p.write_text("clock,x\n2024/01/01 12:00:00,4\n2024/01/02 12:00:00,8\n")
    elif reason == "TIMESTAMP_FORMAT_AMBIGUOUS":
        p.write_text("clock,x\n01/02/2024 12:00,4\n02/03/2024 12:00,8\n")
    else:
        p.write_text("clock,x\n2024-01-01T00:00:00Z,2\n2024-01-01T01:00:00Z,-\n2024-01-01T02:00:00Z,5\n")
    account = account_columns(p, task="classification" if reason == "LABEL_ROLE_AMBIGUOUS" else "imputation")
    witness({"questions": account["decisions"]}, reason)


@pytest.mark.parametrize("segments", [True, False])
def test_source_identity_questions(tmp_path, segments):
    args = ["data", "compose", "--timestamp-column", "clock", "--output", tmp_path / "out"]
    for i in range(2):
        p = tmp_path / f"part-{i}.csv"
        p.write_text(
            "clock,x\n" + "".join(f"2024-01-01T{h + (3 * i if segments else 0):02}:00:00Z,{h + 5}\n" for h in range(3))
        )
        args += ["--input", p]
    code, response = invoke(tmp_path, *args)
    assert code == 0
    witness(response, "SOURCE_SEGMENTS_AMBIGUOUS" if segments else "SOURCE_IDENTITY_UNDECLARED")


@pytest.mark.parametrize(
    "reason",
    ["JOIN_UNDECLARED", "ENTITY_MEANING_UNDECLARED", "SINGLE_SERIES_NOT_CONFIRMED", "METADATA_RETENTION_UNDECLARED"],
)
def test_merge_questions(tmp_path, reason):
    inputs = sources(tmp_path)
    kwargs = {"join": "left", "entity_meaning": "same device identifiers"}
    if reason == "JOIN_UNDECLARED":
        kwargs["join"] = None
    elif reason == "ENTITY_MEANING_UNDECLARED":
        kwargs["entity_meaning"] = None
    elif reason == "SINGLE_SERIES_NOT_CONFIRMED":
        for i, item in enumerate(inputs):
            p = Path(item["path"])
            frame = pd.read_csv(p).iloc[:2]
            frame.to_csv(p, index=False)
            item["roles"]["sample_id_col"] = None
            item["drop_columns"].append("id" if i == 0 else "device")
    else:
        del inputs[0]["drop_columns"]
    plan = create_merge_plan(inputs, **kwargs)
    witness(plan, reason, {"sources": ["a", "b"], "sources_total": 2} if reason == "JOIN_UNDECLARED" else None)


@pytest.mark.parametrize("reason", ["VARIABLES_UNDECLARED", "UNIT_AMBIGUOUS"])
def test_reshape_questions(tmp_path, reason):
    p = tmp_path / "long.csv"
    p.write_text("id,clock,metric,value,unit\na,2024-01-01T00:00:00Z,x,2,m\na,2024-01-01T01:00:00Z,x,3,\n")
    roles = {
        "sample_id_col": "id",
        "timestamp_col": "clock",
        "variable_col": "metric",
        "value_col": "value",
        "unit_col": "unit",
    }
    plan = create_reshape_plan(p, roles=roles, variables=None if reason == "VARIABLES_UNDECLARED" else ["x"])
    witness(plan, reason, {"variable_column": "metric"} if reason == "VARIABLES_UNDECLARED" else None)


@pytest.mark.parametrize(
    "reason",
    [
        "TEMPORAL_MODE_UNDECLARED",
        "GRID_FREQUENCY_UNDECLARED",
        "REDUCERS_UNDECLARED",
        "TIMESTAMP_UNDECLARED",
        "TIMEZONE_UNDECLARED",
    ],
)
def test_temporal_questions(tmp_path, reason):
    p = source(tmp_path)
    kwargs = {"roles": ROLES, "mode": "regularize", "frequency": "1h"}
    if reason == "TEMPORAL_MODE_UNDECLARED":
        kwargs["mode"] = None
    elif reason == "GRID_FREQUENCY_UNDECLARED":
        kwargs["frequency"] = None
    elif reason == "REDUCERS_UNDECLARED":
        kwargs["mode"] = "aggregate"
    elif reason == "TIMESTAMP_UNDECLARED":
        kwargs["roles"] = dict(ROLES, timestamp_col=None)
    else:
        p.write_text(p.read_text().replace("Z,", ","))
    plan = create_temporal_plan(p, **kwargs)
    details = (
        {"timestamp_column": "timestamp"}
        if reason == "GRID_FREQUENCY_UNDECLARED"
        else ({"features": ["load"], "features_total": 1} if reason == "REDUCERS_UNDECLARED" else None)
    )
    witness(plan, reason, details)


@pytest.mark.parametrize("reason", ["TIME_REPRESENTATION_UNDECLARED", "TIME_CONSEQUENCES_NOT_CONFIRMED"])
def test_time_selection_questions(tmp_path, reason):
    record = {"kind": "observation_index"} if reason == "TIME_CONSEQUENCES_NOT_CONFIRMED" else {}
    plan = create_ingestion_plan(
        source(tmp_path), "imputation", roles=ROLES, split_policy="chronological", window_size=4, time_selection=record
    )
    witness(plan, reason)


def test_categorical_input_question(tmp_path):
    data = tmp_path / "directed.csv"
    data.write_text(
        "timestamp,load,direction\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7},{'NESW'[h % 4]}\n" for h in range(24))
    )
    plan = create_ingestion_plan(data, "forecasting", split_policy="chronological", window_size=4, horizon=2)
    witness(plan, "CATEGORICAL_INPUT_UNDECLARED", {"column": "direction", "levels": 4})


def test_untrained_series_question(tmp_path):
    data = tmp_path / "panel.csv"
    data.write_text(
        "id,timestamp,load\n"
        + "".join(
            f"{name},2024-01-{1 + h // 24:02}T{h % 24:02}:00:00Z,{h % 7}\n"
            for name, first in (("a", 0), ("b", 0), ("late", 180))
            for h in range(first, 200)
        )
    )
    roles = dict(ROLES, sample_id_col="id")
    plan = create_ingestion_plan(
        data, "forecasting", roles, "chronological", window_size=4, horizon=2, targets=["load"], timezone="UTC"
    )
    details = {"series": ["late"], "series_total": 1, "cutoff": "2024-01-07T03:00:00+00:00"}
    witness(plan, "UNTRAINED_SERIES_UNDECLARED", details)


def test_counter_reset_question(tmp_path):
    p = tmp_path / "meter.csv"
    p.write_text("timestamp,load\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{(h % 12) * 10 + 5}\n" for h in range(24)))
    plan = create_temporal_plan(p, roles=ROLES, mode="normalize", increments=["load"])
    witness(plan, "COUNTER_RESET_UNDECLARED", {"columns": ["load"], "columns_total": 1, "resets": 1})


def test_composition_questions(tmp_path):
    p = tmp_path / "export.csv"
    p.write_text("time,line,load\n2024-11-03 01:30,07,1\n2024-11-03 03:00,7,2\n")
    options = {"timestamp_column": "time", "sample_id": "line", "timezone": "America/New_York"}
    with pytest.raises(Clarification) as asked:
        compose_sources([p], output=tmp_path / "out", **options)
    details = {"time": "2024-11-03 01:30", "timezone": "America/New_York", "column": "time"}
    witness({"questions": asked.value.questions}, "REPEATED_HOUR_UNDECLARED", details)
    with pytest.raises(Clarification) as asked:
        compose_sources([p], output=tmp_path / "out", repeated_hour="in-order", **options)
    details = {"column": "line", "spellings": ["07/7"], "spellings_total": 1}
    witness({"questions": asked.value.questions}, "ENTITY_SPELLING_UNDECLARED", details)


def test_all_question_reasons_have_witnesses():
    # The parametrized producer tests above cover exactly these registry entries.
    assert_producing_coverage(
        REGISTRY,
        {
            (reason, None)
            for reason in (
                "ANOMALY_RATE_UNDECLARED",
                "CATEGORICAL_INPUT_UNDECLARED",
                "CLOCK_AMBIGUOUS",
                "CLOCK_UNDECLARED",
                "CLUSTER_COUNT_UNDECLARED",
                "COUNTER_RESET_UNDECLARED",
                "DATE_PARTS_UNDECLARED",
                "ENTITY_AMBIGUOUS",
                "ENTITY_MEANING_UNDECLARED",
                "ENTITY_SPELLING_UNDECLARED",
                "ENTITY_UNDECLARED",
                "GRID_FREQUENCY_UNDECLARED",
                "HORIZON_UNDECLARED",
                "JOIN_UNDECLARED",
                "LABEL_ROLE_AMBIGUOUS",
                "LAYOUT_KEYS_AMBIGUOUS",
                "METADATA_RETENTION_UNDECLARED",
                "REPEATED_HOUR_UNDECLARED",
                "PERIOD_RANGE_UNDECLARED",
                "REDUCERS_UNDECLARED",
                "ROLES_UNDECLARED",
                "SEASONAL_PERIOD_UNDECLARED",
                "SINGLE_SERIES_NOT_CONFIRMED",
                "SOURCE_IDENTITY_UNDECLARED",
                "SOURCE_SEGMENTS_AMBIGUOUS",
                "SPLIT_POLICY_UNDECLARED",
                "STL_PERIOD_UNDECLARED",
                "TARGETS_UNDECLARED",
                "TEMPORAL_MODE_UNDECLARED",
                "TIMESTAMP_FORMAT_AMBIGUOUS",
                "TIMESTAMP_FORMAT_UNDECLARED",
                "TIMESTAMP_UNDECLARED",
                "TIMEZONE_UNDECLARED",
                "TIME_BASIS_UNDECLARED",
                "TIME_CONSEQUENCES_NOT_CONFIRMED",
                "TIME_REPRESENTATION_UNDECLARED",
                "UNIT_AMBIGUOUS",
                "UNTRAINED_SERIES_UNDECLARED",
                "VALUE_READING_UNDECLARED",
                "VARIABLES_UNDECLARED",
                "WINDOW_UNDECLARED",
            )
        },
        ["questions"],
    )


def test_question_ast_coverage():
    from tests.round7b_question_coverage import snapshot
    from tests.test_tsa_cli_reasons import PACKAGE

    actual, _ = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_question_sites.json").read_text())
    assert {row[2] for rows in actual.values() for row in rows} == {
        name for name, entry in REGISTRY["reasons"].items() if "questions" in entry["groups"]
    }
