"""Timestamps are read by one recorded rule, never by guess."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.temporal import formats
from ai4ts.tsa_cli_core import load_child


@pytest.mark.parametrize(
    ("values", "rules"),
    [
        (["2026/12/30 17:23:20", "2026/12/31 01:00:00"], [{"format": "%Y/%m/%d %H:%M:%S"}]),
        (["03/04/2026", "05/06/2026"], [{"format": "%d/%m/%Y"}, {"format": "%m/%d/%Y"}]),
        (["13/04/2026", "05/06/2026"], [{"format": "%d/%m/%Y"}]),
        (["04/13/2026", "05/06/2026"], [{"format": "%m/%d/%Y"}]),
        (["1703955800", "1703959400"], [{"epoch_unit": "s"}]),
        (["1703955800000", "1703959400000"], [{"epoch_unit": "ms"}]),
        (["20261230172320", "20261230182320"], [{"format": "%Y%m%d%H%M%S"}]),
        (["2024-01-01T00:00:00+08:00", "2024-01-01 01:00:00Z"], [{"format": "ISO8601"}]),
        (["2026/12/30 17:00:00", "30.12.2026 18:00"], []),
    ],
    ids=[
        "year-first",
        "day-month-ambiguous",
        "day-first",
        "month-first",
        "epoch-s",
        "epoch-ms",
        "compact",
        "iso",
        "mixed",
    ],
)
def test_candidate_rules_come_from_every_value(values, rules):
    assert formats.candidate_rules(pd.Series(values)) == rules


def test_guessing_parsers_are_replaced_by_refusals_that_name_the_reading():
    # pandas format="mixed" guessed a day-month order per value and read integer seconds as nanoseconds.
    with pytest.raises(ValueError, match="'%d/%m/%Y'.*'%m/%d/%Y'"):
        formats.strict(pd.Series(["03/04/2026", "05/06/2026"]), "clock")
    with pytest.raises(ValueError, match="--epoch-unit s"):
        formats.strict(pd.Series([1703955800, 1703959400]), "clock")
    stamps = formats.strict(pd.Series(["2024-01-01T00:00:00+08:00", "2024-01-01 01:00:00"]), "clock")
    assert stamps.tolist() == [pd.Timestamp("2023-12-31 16:00", tz="UTC"), pd.Timestamp("2024-01-01 01:00", tz="UTC")]


def _run(*args):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    return load_child(result.stdout)


def test_compose_records_and_replays_the_declared_reading(tmp_path):
    slash, epoch = tmp_path / "slash.csv", tmp_path / "epoch.csv"
    slash.write_text("clock,units\n2026/12/30 17:00:00,1\n2026/12/30 18:00:00,2\n")
    epoch.write_text("clock,units\n1703955600,1\n1703959200,2\n")
    compose = ("data", "compose", "--timestamp-column", "clock")
    local = _run(
        *compose,
        "--input",
        slash,
        "--timestamp-format",
        "%Y/%m/%d %H:%M:%S",
        "--timezone",
        "Asia/Tokyo",
        "--output",
        tmp_path / "local",
    )
    recorded = json.loads((Path(local["data"]["derived_result"]["path"]["path"]) / "result.json").read_text())
    assert local["status"] == "ok" and recorded["timestamp_rule"] == {"format": "%Y/%m/%d %H:%M:%S"}
    assert "2026-12-30T08:00:00Z" in (tmp_path / "local" / "data.csv").read_text()
    unix = _run(*compose, "--input", epoch, "--epoch-unit", "s", "--output", tmp_path / "unix")
    assert unix["status"] == "ok" and "2023-12-30T17:00:00Z" in (tmp_path / "unix" / "data.csv").read_text()
    assert _run("data", "inspect", "--result", tmp_path / "unix")["status"] == "ok"
    wrong = _run(
        *compose,
        "--input",
        slash,
        "--timestamp-format",
        "%d/%m/%Y %H:%M:%S",
        "--timezone",
        "UTC",
        "--output",
        tmp_path / "wrong",
    )
    assert wrong["status"] == "error" and "does not fit" in wrong["diagnostics"][0]["message"]
    undeclared = _run(*compose, "--input", slash, "--timezone", "UTC", "--output", tmp_path / "undeclared")
    diagnostic = undeclared["diagnostics"][0]
    assert diagnostic["reason"] == "TIMESTAMP_UNREADABLE"
    assert diagnostic["details"]["column"] == "clock"
    assert "--timestamp-format" in diagnostic["fix"]
    assert diagnostic["requires_approval"] is True


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ("2026/12/30 17:00:00,1\n2026/12/30 18:00:00,2\n", "--timestamp-format '%Y/%m/%d %H:%M:%S'"),
        ("03/04/2026 10:00,1\n05/06/2026 10:00,2\n", "'%d/%m/%Y %H:%M' (2026-04-03"),
        ("1703955600,1\n1703959200,2\n", "--epoch-unit s (2023-12-30 17:00:00+00:00"),
    ],
    ids=["format", "ambiguous", "epoch"],
)
def test_column_account_asks_for_a_non_iso_reading(tmp_path, rows, expected):
    source = tmp_path / "source.csv"
    source.write_text("clock,units\n" + rows)
    envelope = _run("data", "profile", "--input", source)
    assert envelope["status"] == "needs_input"
    assert envelope["data"]["columns"][0]["role"] == "timestamp_col"
    question = next(q for q in envelope["questions"] if q["target"] == "clock")
    assert any(expected in f"{c.get('label')} ({c.get('evidence')})" for c in question["choices"])


def test_temporal_tasks_ask_when_no_column_is_a_clock(tmp_path):
    from ai4ts.data_protocols.profiling.column_account import account_columns

    source = tmp_path / "steps.csv"
    source.write_text("units,temp\n1,20\n2,21\n3,22\n")
    asked = _run("data", "profile", "--input", source, "--task", "forecasting")
    question = next(q for q in asked["questions"] if q["reason"] == "CLOCK_UNDECLARED")
    assert asked["status"] == "needs_input" and "gaps" in question["why"]
    assert "rows_are_time" in [choice["value"] for choice in question["choices"]]
    assert _run("data", "profile", "--input", source)["status"] == "ok"
    assert account_columns(source, task="imputation", row_order=True)["questions"] == []
    assert account_columns(source, task="imputation", rows_are_time=True)["questions"] == []


def test_month_names_are_read_and_unknown_time_like_text_is_flagged(tmp_path):
    named = tmp_path / "named.csv"
    named.write_text("when,units\n30-Dec-2026 17:00,1\n30-Dec-2026 18:00,2\n")
    question = _run("data", "profile", "--input", named)["questions"][0]
    assert question["target"] == "when" and question["choices"][0]["value"] == {"format": "%d-%b-%Y %H:%M"}
    odd = tmp_path / "odd.csv"
    odd.write_text("when,units\n30.12.26 5pm,1\n30.12.26 6pm,2\n30.12.26 7pm,3\n")
    response = _run("data", "profile", "--input", odd, "--task", "anomaly_detection")
    assert "may be a clock" in response["data"]["columns"][0]["reason"]
    assert response["questions"][0]["details"]["candidates"] == ["when"]
