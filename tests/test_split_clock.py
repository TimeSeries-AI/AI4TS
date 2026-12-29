"""A clock whose dates and times of day are in two columns."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json

import pytest
from click.testing import CliRunner

from ai4ts.cli.main import cli
from ai4ts.data_protocols.profiling.column_account import account_columns

PLAN = ("--task", "imputation", "--window-size", "2", "--sample-id", "shop", "--features", "sold")
PLAN += ("--split-policy", "chronological", "--timestamp", "date")


def invoke(*args):
    return json.loads(CliRunner().invoke(cli, ["data", *map(str, args)]).output)


def table(path, rows, header="shop,date,time,sold"):
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def hourly(date="{:02d}.03.2024", time="{:02d}:30"):
    return [
        f"{shop},{date.format(day)},{time.format(hour)},{day * hour}"
        for shop in ("north", "south")
        for day in range(1, 13)
        for hour in range(24)
    ]


@pytest.mark.parametrize(
    ("date", "read_as"),
    [
        ("{:02d}.03.2024", ["%d.%m.%Y %H:%M", "%m.%d.%Y %H:%M"]),
        ("2024-03-{:02d}", ["%Y-%m-%d %H:%M"]),
        ("2024-03-{:02d} 00:00:00", ["%Y-%m-%d 00:00:00 %H:%M"]),
        ("202403{:02d}", ["%Y%m%d %H:%M"]),
    ],
)
def test_a_plan_asks_about_both_columns_as_one_clock(tmp_path, date, read_as):
    source = table(tmp_path / "sales.csv", hourly(date))
    found = account_columns(source, roles={"sample_id_col": "shop"})
    (asked,) = found["decisions"]
    assert [choice["value"] for choice in asked["choices"]] == [*({"format": fmt} for fmt in read_as), "not_a_clock"]
    assert "--timestamp-column date --time-column time" in found["questions"][0]
    assert found["columns"]["time"]["role"] == "date_part"


def test_the_answer_gives_the_times_and_is_verified(tmp_path):
    source, out = table(tmp_path / "sales.csv", hourly("2024-03-{:02d}", "{}:30")), tmp_path / "composed"
    plan = invoke("plan", "--input", source, *PLAN, "--output", tmp_path / "plan")
    assert "--timestamp-column date --time-column time --timestamp-format '%Y-%m-%d %H:%M'" in plan["unresolved"][0]
    machine = invoke("plan", "--input", source, *PLAN, "--output", tmp_path / "machine", "--json")
    (choice, _) = machine["questions"][0]["choices"]
    assert {"--time-column", "--timestamp-format"} <= set(choice["argv"])
    split = ("--timestamp-column", "date", "--time-column", "time", "--sample-id", "shop", "--output", out)
    reading = ("--timestamp-format", "%Y-%m-%d %H:%M")
    asked = invoke("compose", "--input", source, *split, *reading)
    assert [question["reason"] for question in asked["questions"]] == ["TIMEZONE_UNDECLARED"]
    made = invoke("compose", "--input", source, *split, *reading, "--timezone", "Europe/Berlin")
    assert made["status"] == "success" and "--time-column time" in made["command"], made
    with (out / "data.csv").open(newline="") as stream:
        first = next(csv.DictReader(stream))
    assert first == {"shop": "north", "date": "2024-02-29T23:30:00Z", "time": "0:30", "sold": "0"}
    assert invoke("inspect", "--result", out)["status"] == "success"
    ready = invoke("plan", "--result", out, *PLAN, "--output", tmp_path / "ready")
    assert ready["status"] == "ready", ready


@pytest.mark.parametrize(
    ("rows", "roles"),
    [
        # Each day of a shop has one time: the date alone is a clock.
        ([f"{s},2024-03-{d:02d},{h}:00,{d}" for s, h in (("north", 8), ("south", 9)) for d in range(1, 20)], {}),
        (hourly("2024-03-{:02d}"), {"drop_columns": ["time"]}),
        ([row.replace(":30", " o'clock") for row in hourly("2024-03-{:02d}")], {}),
    ],
)
def test_nothing_is_asked_when_the_date_is_the_clock_or_the_user_decided(tmp_path, rows, roles):
    source = table(tmp_path / "sales.csv", rows)
    found = account_columns(source, roles={"sample_id_col": "shop", "timestamp_col": "date", **roles})
    assert not any("--time-column" in question for question in found["questions"])


def test_compose_names_the_column_of_a_repeated_date_and_refuses_an_empty_time(tmp_path):
    rows = hourly("2024-03-{:02d}")
    source = table(tmp_path / "sales.csv", rows)
    clock = ("--timestamp-column", "date", "--sample-id", "shop", "--timezone", "UTC")
    repeated = invoke("compose", "--input", source, *clock, "--output", tmp_path / "a")
    assert "read it too with --time-column time" in repeated["error"]
    gap = table(tmp_path / "gap.csv", [rows[0], rows[1].replace("01:30", "")])
    refused = invoke("compose", "--input", gap, *clock, "--time-column", "time", "--output", tmp_path / "b")
    assert "The time of day in 'time' is empty" in refused["error"]
    alone = invoke("compose", "--input", source, "--date-parts", "a,b,c", "--time-column", "time", "--output", "c")
    assert "--time-column for the time of day" in json.dumps(alone)
