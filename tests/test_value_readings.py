"""Cell values are read by one recorded rule per column, never by a dtype default."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation import values
from ai4ts.refusals import refusal
from ai4ts.tsa_cli_core import load_child


@pytest.mark.parametrize(
    ("cells", "rules"),
    [
        (["50.1", "-999", "48", "-999", "51", "-999", "49"], [{"missing": ["-999"]}]),
        (["50.1", "-", "48", "?", "51"], [{"missing": ["-", "?"]}]),
        (["1,234", "5,678", "9,012"], [{"thousands": ",", "decimal": "."}, {"decimal": ","}]),
        (["1,234", "5,678.5", "9,012"], [{"thousands": ",", "decimal": "."}]),
        (["20,5", "21,0", "19,8"], [{"decimal": ","}]),
        (["1.234,5", "2.345,0"], [{"thousands": ".", "decimal": ","}]),
        (["yes", "no", "yes"], [{"boolean": {"true": ["yes"], "false": ["no"]}}]),
        (["1", "2", "3"], []),
        (["N", "NE", "S"], []),
    ],
    ids=["sentinel", "tokens", "ambiguous-comma", "thousands", "decimal-comma", "european", "boolean", "plain", "text"],
)
def test_candidate_readings_come_from_every_cell(cells, rules):
    assert values.candidate_rules(pd.Series(cells)) == rules


def test_a_cell_outside_the_declared_reading_is_refused():
    assert values.apply("1.234,5", {"thousands": ".", "decimal": ","}) == "1234.5"
    assert values.apply("-", {"missing": ["-"]}) == ""
    with pytest.raises(ValueError, match="neither a number nor a declared missing value"):
        values.apply("?", {"missing": ["-"]})
    with pytest.raises(ValueError, match="separators"):
        values.apply("1,2,3", {"decimal": ","})


def _run(*args):
    return load_child(CliRunner().invoke(cli, [*map(str, args), "--json"]).stdout)


def test_compose_records_value_readings_and_replays_them(tmp_path):
    source = tmp_path / "source.csv"
    cells = ["-" if hour % 5 == 0 else f'"1.2{hour:02d},5"' for hour in range(12)]
    source.write_text(
        "time,load\n" + "".join(f"2024-01-01T{hour:02d}:00:00Z,{cell}\n" for hour, cell in enumerate(cells))
    )
    readings = tmp_path / "readings.json"
    readings.write_text(json.dumps({"load": {"thousands": ".", "decimal": ",", "missing": ["-"]}}))
    composed = _run(
        "data",
        "compose",
        "--input",
        source,
        "--timestamp-column",
        "time",
        "--readings",
        readings,
        "--output",
        tmp_path / "out",
    )
    recorded = json.loads((Path(composed["data"]["derived_result"]["path"]["path"]) / "result.json").read_text())
    assert composed["status"] == "ok" and recorded["value_readings"]["load"]["decimal"] == ","
    rows = (tmp_path / "out" / "data.csv").read_text().splitlines()
    assert rows[1].endswith(",") and rows[2].endswith(",1201.5")
    assert _run("data", "inspect", "--result", tmp_path / "out")["status"] == "ok"
    assert _run("data", "profile", "--result", tmp_path / "out")["questions"] == []


def test_row_index_and_label_flags_are_structural_hints(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "No,time,y,is_fault,level\n"
        + "".join(f"{i + 1},2024-01-01T{i:02d}:00:00Z,{i % 7},{int(i == 5)},{i}\n" for i in range(12))
    )
    response = _run("data", "profile", "--input", source, "--task", "anomaly_detection")
    columns = {row["column"]: row for row in response["data"]["columns"]}
    assert columns["No"]["role"] == "excluded" and columns["No"]["origin"] == "structural"
    assert columns["y"]["origin"] == "default"
    # Consecutive integers without an index-like name stay a measurement with a hint: structure alone decides nothing.
    level = columns["level"]
    assert level["role"] == "feature_cols" and level["origin"] == "default" and "number the records" in level["reason"]
    assert any(q["reason"] == "LABEL_ROLE_AMBIGUOUS" and q["target"] == "is_fault" for q in response["questions"])
    forecast = _run("data", "profile", "--input", source, "--task", "forecasting")
    assert not any(q.get("target") == "is_fault" for q in forecast["questions"])


def test_duplicate_reading_file_content_vs_inline(tmp_path):
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    source = tmp_path / "source.csv"
    source.write_text("time,value\n2024-01-01T00:00:00Z,1\n")
    readings = tmp_path / "readings.json"
    readings.write_text(json.dumps({"value": {}}))
    base = ["data", "compose", "--input", str(source), "--output", str(tmp_path / "output"), "--reading", "value", "{}"]
    for extra, code in ((["--readings", str(readings)], 1), (["--reading", "value", "{}"], 2)):
        for mode in ([], ["--json"]):
            reply = CliRunner().invoke(cli, [*base, *extra, *mode])
            assert reply.exit_code == code, reply.output
            if mode and code == 1:
                assert_produced(
                    json.loads(reply.stdout),
                    REGISTRY,
                    "VALUE_READING_INVALID",
                    "recover",
                    details={"column": "value", "field": "duplicate_reading"},
                )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("rule", "field"),
    [
        ({"missing": "-999"}, "missing"),  # a string would be matched by substring: "9" read as missing
        ({"missing": [" "]}, "missing"),
        ({"missing": [-999]}, "missing"),
        ({"thousands": ",,"}, "thousands"),
        ({"decimal": "a"}, "decimal"),
        ({"decimal": " "}, "decimal"),
        ({"thousands": ".", "decimal": "."}, "thousands"),
        ({"thousands": "."}, "thousands"),  # the default decimal point
        ({"boolean": {"true": "yes", "false": ["no"]}}, "boolean"),
        ({"boolean": {"true": ["y"], "false": ["y"]}}, "boolean"),
        ({"boolean": {"yes": ["y"], "no": ["n"]}}, "boolean"),
    ],
)
def test_a_malformed_reading_field_is_refused_by_name(rule, field):
    with pytest.raises(ValueError) as caught:
        values.validate(rule)
    assert (caught.value.reason, caught.value.details["field"]) == ("VALUE_READING_INVALID", field)


@pytest.mark.parametrize(
    "rule",
    [
        {"missing": ["-999", "n/a"]},
        {"missing": []},  # the column has no codes: its -999 cells are real values
        {"decimal": ","},
        {"thousands": ".", "decimal": ","},
        {"thousands": ","},
        {"thousands": " "},  # space grouping, as in 1 234
        {"thousands": "\u00a0", "decimal": ","},
    ],
)
def test_well_formed_readings_are_accepted(rule):
    assert values.validate(rule) == rule


def test_a_space_grouped_column_composes_by_its_declared_reading(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "time,v\n" + "".join(f"2024-01-01T{h:02d}:00:00Z,{'1 234' if h % 2 else '2 345'}\n" for h in range(12))
    )
    composed = _run(
        "data",
        "compose",
        "--input",
        source,
        "--timestamp-column",
        "time",
        "--single-series",
        "--reading",
        "v",
        '{"thousands": " "}',
        "--output",
        tmp_path / "out",
    )
    assert composed["status"] == "ok", composed
    rows = (tmp_path / "out" / "data.csv").read_text().splitlines()
    assert [row.split(",")[-1] for row in rows[1:3]] == ["2345", "1234"]
    assert _run("data", "inspect", "--result", tmp_path / "out")["status"] == "ok"


@pytest.mark.parametrize("cell", ["NAN", "nAn"])
def test_a_nonstandard_nan_spelling_is_a_token_to_ask_about(cell):
    """Only pandas' standard spellings are missing by convention; other nan spellings are asked about, not read."""
    cells = pd.Series([str(i) for i in range(10)] + [cell])
    assert values.candidate_rules(cells) == [{"missing": [cell]}]


def test_repeated_infinity_is_not_a_sentinel_candidate():
    cells = pd.Series([str(i % 7) for i in range(30)] + ["inf"] * 4)
    assert values.candidate_rules(cells) == []


def test_a_column_outside_the_declared_features_is_not_asked_how_to_read(tmp_path):
    """Declared features make other columns non-measurements, so their codes change nothing."""
    from ai4ts.data_protocols.profiling.column_account import account_columns

    path = tmp_path / "source.csv"
    rows = (f"2024-01-02T{h:02d}:00:00Z,{h},{'-999' if h % 3 == 0 else h * 10}\n" for h in range(12))
    path.write_text("time,x,code\n" + "".join(rows))
    asked = account_columns(path, roles={"timestamp_col": "time"})
    assert "code" in asked["value_rules"] and asked["columns"]["code"]["role"] == "feature_cols"
    declared = account_columns(path, roles={"timestamp_col": "time", "feature_cols": ["x"]})
    assert "code" not in declared["value_rules"] and not declared["questions"]
    assert declared["columns"]["code"]["role"] == "excluded"
    named = account_columns(path, roles={"timestamp_col": "time", "feature_cols": ["code"]})
    assert [item["details"] for item in named["decisions"]] == [{"column": "code"}]


def test_a_saved_composition_with_a_reading_now_malformed_is_a_receipt_refusal(tmp_path):
    """Earlier versions accepted a string missing list; its result is refused as evidence, never edited or replayed."""
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    source = tmp_path / "source.csv"
    source.write_text("time,value\n" + "".join(f"2024-01-01T{h:02d}:00:00Z,{h}\n" for h in range(6)))
    output = tmp_path / "composed"
    argv = ["data", "compose", "--input", str(source), "--timestamp-column", "time", "--output", str(output)]
    assert CliRunner().invoke(cli, [*argv, "--reading", "value", '{"missing": ["-999"]}', "--json"]).exit_code == 0
    receipt = json.loads((output / "result.json").read_text())
    receipt["value_readings"] = {"value": {"missing": "-999"}}  # as an earlier version recorded it
    (output / "result.json").write_text(json.dumps(receipt))
    reply = CliRunner().invoke(cli, ["data", "inspect", "--result", str(output), "--json"])
    assert reply.exit_code == 1, reply.output
    assert_produced(
        json.loads(reply.stdout), REGISTRY, "COMPOSITION_RECEIPT_INVALID", "restore", details={"check": "reading"}
    )


def test_a_replay_blocked_by_its_parents_state_keeps_that_cause():
    """A temporal or merge result made from a composition whose receipt is now refused reports that receipt.

    Such results come only from earlier versions; this suite cannot make one, so the replay refusal is checked here
    and the real artifacts are checked outside it.
    """
    from ai4ts.data_protocols.contracts.entries import blocked, refuse_replay

    cause = refusal(
        ValueError("receipt"), "COMPOSITION_RECEIPT_INVALID", variant="restore", details={"check": "reading"}
    )
    rebuilt = {"status": "needs_clarification"}
    blocked(rebuilt, cause)
    with pytest.raises(ValueError) as caught:
        refuse_replay(rebuilt, "temporal", {}, [])
    assert (caught.value.reason, caught.value.category, caught.value.details) == (
        "COMPOSITION_RECEIPT_INVALID",
        "STATE",
        {"check": "reading"},
    )
