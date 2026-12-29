"""Exports of one source that differ from file to file: each difference is declared, recorded and replayed."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import random
import shlex
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from ai4ts.data_protocols.preparation import composition
from ai4ts.data_protocols.preparation.composition import compose_sources
from tests.test_reader_conformance import _run

CLOCK = ("--timestamp-column", "time")
LINE = ("--sample-id", "line")


def _table(path, rows, header=("time", "line", "flow")):
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    return path


def _rows(root):
    with (root / "data.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))[1:]


def _utc(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compose(tmp_path, name, sources, *options):
    inputs = [word for source in sources for word in ("--input", source)]
    response = _run("data", "compose", *inputs, *CLOCK, *options, "--output", tmp_path / name)
    if response["status"] == "ok":
        assert _run("data", "inspect", "--result", tmp_path / name)["status"] == "ok"
    return response


def _reasons(response, kind="diagnostics"):
    return [item["reason"] for item in response.get(kind, [])]


# Clocks that go back by an hour in autumn, by an hour under negative daylight saving, and by half an hour.
FOLDS = [
    ("America/New_York", datetime(2024, 11, 3, 6)),
    ("Europe/Dublin", datetime(2024, 10, 27, 1)),
    ("Australia/Lord_Howe", datetime(2024, 4, 6, 15)),
]


@pytest.mark.parametrize("parts", [False, True], ids=["timestamp", "date-parts"])
@pytest.mark.parametrize("zone, change", FOLDS, ids=[zone for zone, _ in FOLDS])
@pytest.mark.parametrize("minutes", [10, 30])
def test_rows_in_time_order_recover_both_passes(tmp_path, zone, change, minutes, parts):
    """Local times without an offset come back as the instants that wrote them, whatever the zone or the step."""
    start = change.replace(tzinfo=timezone.utc) - timedelta(hours=2)
    instants = [start + timedelta(minutes=minutes * number) for number in range(240 // minutes)]
    local = [(moment.astimezone(ZoneInfo(zone)), moment) for moment in instants]
    walls = [wall.replace(tzinfo=None) for wall, _ in local]
    twice = sum(walls.count(wall) == 2 for wall in walls)  # each such time of one line, and so one pass of both lines
    form = "%Y,%m,%d,%H,%M" if parts else "%Y-%m-%d %H:%M"
    rows = [[*wall.strftime(form).split(","), line, n] for line in "ab" for n, (wall, _) in enumerate(local)]
    names = ["year", "month", "day", "hour", "minute"] if parts else ["time"]
    source = _table(tmp_path / "source.csv", rows, [*names, "line", "flow"])
    clock = {"date_parts": names} if parts else {"timestamp_column": "time"}
    result = compose_sources([source], timezone=zone, output=tmp_path / "out", sample_id="line",
                             repeated_hour="in-order", **clock)  # fmt: skip
    at = -1 if parts else 0
    assert [row[at] for row in _rows(tmp_path / "out")] == [_utc(moment) for moment in instants] * 2
    assert result["repeated_hour_rows"] == {"first": twice, "second": twice, "assumed_first": 0} and twice
    assert _run("data", "inspect", "--result", tmp_path / "out")["status"] == "ok"


def _autumn(line, hours):
    """Hourly rows of LINE around the change of 2024-10-27, whose repeated hour is number 4 and then 5."""
    start = datetime(2024, 10, 26, 20, tzinfo=timezone.utc)
    moments = [start + timedelta(hours=hour) for hour in hours]
    return [
        [m.astimezone(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M"), line, h] for h, m in zip(hours, moments)
    ]


def test_a_repeated_hour_is_asked_about_and_its_answer_runs(tmp_path):
    source = _table(tmp_path / "source.csv", _autumn("a", range(10)) + _autumn("b", [0, 1, 2, 3, 5, 6]))
    zone = ("--timezone", "Europe/Berlin", *LINE)
    asked = _compose(tmp_path, "asked", [source], *zone)
    question = asked["questions"][0]
    assert asked["status"] == "needs_input" and not (tmp_path / "asked").exists()
    assert question["reason"] == "REPEATED_HOUR_UNDECLARED"
    assert question["details"] == {"time": "2024-10-27 02:00", "timezone": "Europe/Berlin", "column": "time"}
    answered = _compose(tmp_path, "answered", [source], *zone, *question["choices"][0]["args"])
    # b lost one of its two readings: nothing in its rows says which, so the assumption is counted.
    assert answered["data"]["repeated_hour_rows"] == {"first": 2, "second": 1, "assumed_first": 1}
    assert [row[0][11:16] for row in _rows(tmp_path / "answered")][4:6] == ["00:00", "01:00"]


@pytest.mark.parametrize("separate", [False, True])
def test_separate_autumns(tmp_path, separate):
    times = ["2023-11-05 01:30", "2024-11-03 01:50", "2024-11-03 01:10"]
    rows = [[time, "a", i] for i, time in enumerate(times)]
    parts = [[row] for row in rows] if separate else [rows]
    inputs = [_table(tmp_path / f"{i}.csv", part) for i, part in enumerate(parts)]
    result = _compose(tmp_path, "out", inputs, *LINE, "--timezone", "America/New_York", "--repeated-hour", "in-order")
    assert [row[0] for row in _rows(tmp_path / "out")] == [
        "2023-11-05T05:30:00Z",
        "2024-11-03T05:50:00Z",
        "2024-11-03T06:10:00Z",
    ]
    assert result["data"]["repeated_hour_rows"] == {"first": 2, "second": 1, "assumed_first": 1}


def test_each_file_and_series_keeps_its_own_clock(tmp_path):
    first = _table(tmp_path / "one.csv", _autumn("a", range(3, 8)))
    second = _table(tmp_path / "two.csv", _autumn("b", range(3, 8)))
    mixed = _table(
        tmp_path / "mixed.csv", [row for pair in zip(_autumn("a", range(8)), _autumn("b", range(8))) for row in pair]
    )
    zone = ("--timezone", "Europe/Berlin", "--repeated-hour", "in-order")
    counts = {"first": 2, "second": 2, "assumed_first": 0}
    apart = _compose(tmp_path, "apart", [first, second], *zone, "--source-entity", "file")
    assert apart["data"]["repeated_hour_rows"] == counts
    together = _compose(tmp_path, "together", [mixed], *zone, *LINE)
    assert together["data"]["repeated_hour_rows"] == counts


@pytest.mark.parametrize("cut", range(1, 24))
def test_a_file_that_ends_in_the_repeated_hour_goes_on_in_the_next(tmp_path, cut):
    """The same rows have the same times, wherever they are cut into two files."""
    start = datetime(2024, 10, 26, 22, 30, tzinfo=timezone.utc)
    moments = [start + timedelta(minutes=10 * number) for number in range(24)]
    rows = [[m.astimezone(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M"), "a", 1] for m in moments]
    files = [_table(tmp_path / "one.csv", rows[:cut]), _table(tmp_path / "two.csv", rows[cut:])]
    result = _compose(tmp_path, "out", files, "--timezone", "Europe/Berlin", *LINE, "--repeated-hour", "in-order")
    assert result["data"]["repeated_hour_rows"] == {"first": 6, "second": 6, "assumed_first": 0}
    assert [row[0] for row in _rows(tmp_path / "out")] == [_utc(moment) for moment in moments]


def test_a_file_that_goes_back_to_the_repeated_hour_is_refused(tmp_path):
    files = [_table(tmp_path / "one.csv", _autumn("a", range(5, 8))), _table(tmp_path / "two.csv", _autumn("a", [4]))]
    refused = _compose(tmp_path, "out", files, "--timezone", "Europe/Berlin", *LINE, "--repeated-hour", "in-order")
    assert _reasons(refused) == ["LOCAL_TIME_INVALID"]
    assert refused["diagnostics"][0]["details"]["check"] == "repeated_hour_order"


@pytest.mark.parametrize("hours", [[6, 5, 4, 3], [3, 4, 5, 4, 6]], ids=["descending", "third-time"])
def test_rows_out_of_order_in_the_repeated_hour_are_refused(tmp_path, hours):
    source = _table(tmp_path / "source.csv", _autumn("a", hours))
    refused = _compose(tmp_path, "out", [source], "--timezone", "Europe/Berlin", *LINE, "--repeated-hour", "in-order")
    assert _reasons(refused) == ["LOCAL_TIME_INVALID"]
    assert refused["diagnostics"][0]["details"]["check"] == "repeated_hour_order"


def test_a_skipped_hour_stays_refused(tmp_path):
    source = _table(tmp_path / "source.csv", [["2024-03-31 02:30", "a", 1]])
    refused = _compose(tmp_path, "out", [source], "--timezone", "Europe/Berlin", *LINE, "--repeated-hour", "in-order")
    assert _reasons(refused) == ["LOCAL_TIME_INVALID"]


@pytest.mark.parametrize("option", [("--repeated-hour", "in-order"), ("--frequency", "1h")])
@pytest.mark.parametrize("series", [(), ("--rows-are-time",)])
def test_options_about_a_series_need_one(tmp_path, option, series):
    source = _table(tmp_path / "source.csv", [["2024-01-01T00:00:00Z", "a", 1]])
    clock = series or CLOCK
    refused = _run("data", "compose", "--input", source, *clock, *option, "--output", tmp_path / "out")
    assert _reasons(refused) == ["COMPOSITION_OPTIONS_INVALID"], refused
    assert refused["diagnostics"][0]["details"]["check"] == option[0].strip("-").replace("-", "_")


def _hourly(line, hours):
    return [[f"2024-01-{1 + hour // 24:02d}T{hour % 24:02d}:00:00Z", line, hour] for hour in hours]


@pytest.mark.parametrize("seed", range(4))
def test_added_rows_are_those_of_a_regular_grid(tmp_path, seed):
    """The same source gives the same table as the grid of a temporal plan, also when its files split the series."""
    pick = random.Random(seed)
    kept = {line: sorted(pick.sample(range(60), 25)) for line in "ab"}
    whole = _table(tmp_path / "whole.csv", [row for line, hours in kept.items() for row in _hourly(line, hours)])
    halves = [
        _table(
            tmp_path / f"{name}.csv",
            [row for line, hours in kept.items() for row in _hourly(line, filter(part, hours))],
        )
        for name, part in (("early", lambda hour: hour < 30), ("late", lambda hour: hour >= 30))
    ]
    planned = _run("data", "temporal", "plan", "--input", whole, "--mode", "regularize", "--frequency", "1h",
                   "--timestamp", "time", *LINE, "--features", "flow", "--output", tmp_path / "plan")  # fmt: skip
    assert planned["status"] == "ok", planned
    _run(
        "data",
        "temporal",
        "run",
        "--input",
        whole,
        "--plan",
        tmp_path / "plan" / "plan.json",
        "--output",
        tmp_path / "grid",
    )
    composed = _compose(tmp_path, "composed", halves, *LINE, "--frequency", "1h")
    assert composed["data"]["grid_added_rows"] == composed["data"]["rows"] - 50
    assert sorted(_rows(tmp_path / "composed")) == sorted(_rows(tmp_path / "grid"))


def test_absent_times_are_counted_after_repeated_ones_are_dropped(tmp_path):
    source = _table(tmp_path / "source.csv", _hourly("a", [0, 1, 1, 4, 4, 4, 5]))
    response = _compose(tmp_path, "out", [source], *LINE, "--frequency", "1h", "--duplicate-policy", "keep-first")
    assert (response["data"]["rows"], response["data"]["grid_added_rows"]) == (6, 2)
    assert [row[2] for row in _rows(tmp_path / "out")] == ["0", "1", "", "", "4", "5"]


@pytest.mark.parametrize(
    "hours, step, check", [([0, 1, 3], "2h", "off_grid"), ([3, 4, 1], "1h", "order")], ids=["off-grid", "out-of-order"]
)
def test_rows_that_do_not_follow_the_step_are_refused(tmp_path, hours, step, check):
    source = _table(tmp_path / "source.csv", _hourly("a", hours))
    refused = _compose(tmp_path, "out", [source], *LINE, "--frequency", step)
    assert _reasons(refused) == ["CLOCK_CADENCE_MISMATCH"]
    assert refused["diagnostics"][0]["details"] == {"check": check, "entity": "a", "expected_frequency": step}


def test_a_step_far_below_the_actual_one_stops_at_the_cell_limit(tmp_path):
    source = _table(tmp_path / "source.csv", [["2020-01-01T00:00:00Z", "a", 1], ["2024-01-01T00:00:00Z", "a", 2]])
    refused = _compose(tmp_path, "out", [source], *LINE, "--frequency", "1s")
    assert _reasons(refused) == ["RESOURCE_LIMIT_EXCEEDED"] and not (tmp_path / "out").exists()


def test_one_number_in_several_spellings_is_asked_about(tmp_path):
    first = _table(tmp_path / "first.csv", _hourly("0049", range(3)) + _hourly("B07", range(3)))
    second = _table(
        tmp_path / "second.csv", _hourly("49", range(3, 6)) + _hourly("49.0", range(6, 9)) + _hourly("B7", [4])
    )
    asked = _compose(tmp_path, "asked", [first, second], *LINE)
    question = asked["questions"][0]
    assert asked["status"] == "needs_input" and not (tmp_path / "asked").exists()
    assert question["reason"] == "ENTITY_SPELLING_UNDECLARED"
    assert question["details"] == {"column": "line", "spellings": ["0049/49/49.0"], "spellings_total": 1}
    names = {}
    for choice in question["choices"]:
        answered = _compose(tmp_path, choice["value"], [first, second], *LINE, *choice["args"])
        assert answered["data"]["sample_id_reading"] == choice["value"]
        names[choice["value"]] = {row[1] for row in _rows(tmp_path / choice["value"])}
    assert names == {"number": {"49", "B07", "B7"}, "text": {"0049", "49", "49.0", "B07", "B7"}}


@pytest.mark.parametrize("names", [("001", "002"), ("0", "00A"), ("1.5", "1.50"), ("7", "70")])
def test_different_identifiers_are_not_asked_about(tmp_path, names):
    source = _table(tmp_path / "source.csv", [row for name in names for row in _hourly(name, range(3))])
    assert _compose(tmp_path, "out", [source], *LINE)["status"] == "ok"
    assert {row[1] for row in _rows(tmp_path / "out")} == set(names)


def test_renamed_and_reordered_columns_are_aligned_by_name(tmp_path):
    first = _table(tmp_path / "first.csv", _hourly("a", range(2)))
    second = _table(
        tmp_path / "second.csv",
        [[row[2], row[0], row[1]] for row in _hourly("a", [2])],
        ("Flow (m3/h)", "time", "line"),
    )
    refused = _compose(tmp_path, "refused", [first, second], *LINE)
    details = refused["diagnostics"][0]["details"]
    assert _reasons(refused) == ["COMPOSITION_HEADERS_MISMATCH"] and "--rename" in refused["diagnostics"][0]["fix"]
    assert (details["columns"], details["expected_columns"]) == (["Flow (m3/h)"], ["flow"])
    assert _compose(tmp_path, "out", [first, second], *LINE, "--rename", "Flow (m3/h)", "flow")["status"] == "ok"
    assert _rows(tmp_path / "out") == [[row[0], "a", str(row[2])] for row in _hourly("a", range(3))]


@pytest.mark.parametrize(
    "rename, reason",
    [(("other", "flow"), "SOURCE_COLUMNS_MISSING"), (("line", "flow"), "OUTPUT_ROLE_OCCUPIED"), (("flow", "flow"), "COMPOSITION_OPTIONS_INVALID")],
)  # fmt: skip
def test_a_rename_that_cannot_apply_is_refused(tmp_path, rename, reason):
    source = _table(tmp_path / "source.csv", _hourly("a", range(2)))
    assert _reasons(_compose(tmp_path, "out", [source], "--rename", *rename)) == [reason]


def test_a_column_that_one_input_lacks_has_no_rename(tmp_path):
    first = _table(tmp_path / "first.csv", _hourly("a", range(2)))
    second = _table(
        tmp_path / "second.csv", [[*row, 1] for row in _hourly("a", [2])], ("time", "line", "flow", "level")
    )
    refused = _compose(tmp_path, "out", [first, second], *LINE)
    assert _reasons(refused) == ["COMPOSITION_HEADERS_MISMATCH"] and "--rename" not in refused["diagnostics"][0]["fix"]


def test_an_index_without_a_name_stays_a_record_index(tmp_path):
    """The empty first name is what pandas writes for an index; added rows do not turn it into a measurement."""
    source = _table(tmp_path / "source.csv", [[n, *row] for n, row in enumerate(_hourly("a", [0, 1, 2, 5, 6]))],
                    ("", "time", "line", "flow"))  # fmt: skip
    assert _compose(tmp_path, "out", [source], *LINE, "--frequency", "1h")["data"]["grid_added_rows"] == 2
    response = _run("data", "inspect", "--result", tmp_path / "out")
    roles = {column["column"]: column["role"] for column in response["data"]["columns"]}
    assert roles == {"Unnamed: 0": "excluded", "time": "timestamp_col", "line": "sample_id_col", "flow": "feature_cols"}


def test_a_plan_reads_an_index_without_a_name(tmp_path):
    source = _table(tmp_path / "source.csv", [[n, *row] for n, row in enumerate(_hourly("a", range(80)))],
                    ("", "time", "line", "flow"))  # fmt: skip
    planned = _run("data", "plan", "--input", source, "--task", "forecasting", "--timestamp", "time", *LINE, "--features",
                   "flow", "--target-features", "flow", "--split-policy", "chronological", "--window-size", "6",
                   "--n-pred-steps", "2", "--output", tmp_path / "plan")  # fmt: skip
    assert planned["status"] == "ok", planned
    for name in ("", "time"):  # an empty name elsewhere, or the same name twice, says nothing about its column
        _table(source, _hourly("a", range(3)), ("time", name, "flow"))
        assert _reasons(_compose(tmp_path, "refused", [source])) == ["CSV_UNREADABLE"]


def test_each_distinct_time_is_read_once(tmp_path, monkeypatch):
    source = _table(tmp_path / "source.csv", [row for line in "abcd" for row in _hourly(line, range(5))])
    calls, read = [], composition._stamp
    monkeypatch.setattr(composition, "_stamp", lambda raw, *rest: calls.append(raw) or read(raw, *rest))
    compose_sources([source], output=tmp_path / "out", timestamp_column="time", sample_id="line")
    assert len(calls) == 5


@pytest.mark.parametrize("key, value", [("repeated_hour_rows", {"first": 1, "second": 1, "assumed_first": 1}),
                                        ("grid_added_rows", 0), ("frequency", "30min"), ("renamed", {"volume": "flow"}),
                                        ("sample_id_reading", "text")])  # fmt: skip
def test_a_changed_record_does_not_verify(tmp_path, key, value):
    source = _table(tmp_path / "source.csv", _autumn("07", [2, 3, 4, 5, 7]), ("time", "line", "volume (l)"))
    compose_sources([source], output=tmp_path / "out", timestamp_column="time", timezone="Europe/Berlin", sample_id="line",
                    repeated_hour="in-order", frequency="1h", sample_id_reading="number", rename={"volume (l)": "flow"})  # fmt: skip
    assert _run("data", "inspect", "--result", tmp_path / "out")["status"] == "ok"
    path = tmp_path / "out" / "result.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record[key] != value
    path.write_text(json.dumps(dict(record, **{key: value})), encoding="utf-8")
    assert _run("data", "inspect", "--result", tmp_path / "out")["status"] == "error"


def test_composition_version(tmp_path):
    source = _table(tmp_path / "source.csv", [["2024-01-01", "a", 1]])
    result = _compose(tmp_path, "out", [source], *LINE, "--output-timestamp", "clock")
    assert result["data"]["output_timestamp"] == "clock"
    path = tmp_path / "out" / "result.json"
    record = json.loads(path.read_text())
    assert record["schema"] == "timeseries-composition-v1" and record["producer"]["code_sha256"]
    record["semantic_version"] = "composition/99"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unsupported semantic version"):
        composition.verify_composition(path.parent, path.parent / "data.csv", record)


@pytest.mark.parametrize(
    "rule,stamp", [({"format": "%d/%m/%Y %H:%M"}, "15/03/2024 12:00"), ({"epoch_unit": "s"}, "1710504000")]
)
def test_replay_clock_and_readings(tmp_path, rule, stamp):
    source = _table(tmp_path / "input.csv", [[stamp, "1,5", "absent"]], ("time", "x", "y"))
    result = compose_sources(
        [source],
        output=tmp_path / "first",
        timestamp_column="time",
        single_series=True,
        timestamp_rule=rule,
        timezone="UTC" if "format" in rule else None,
        value_readings_by_column={"x": {"decimal": ","}, "y": {"missing": ["absent"]}},
    )
    args = shlex.split(result["command"])[1:-1]
    args[args.index("--output") + 1] = tmp_path / "second"
    assert _run(*args)["status"] == "ok"
    for name in ("result.json", "data.csv"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_the_recorded_command_repeats_every_option(tmp_path):
    source = _table(tmp_path / "source.csv", _autumn("07", [2, 3, 4, 5, 7]), ("time", "line", "volume (l)"))
    result = compose_sources([source], output=tmp_path / "out", timestamp_column="time", timezone="Europe/Berlin",
                             sample_id="line", repeated_hour="in-order", frequency="1h", sample_id_reading="number",
                             rename={"volume (l)": "flow"})  # fmt: skip
    for words in (
        "--repeated-hour in-order",
        "--frequency 1h",
        "--sample-id-reading number",
        "--rename 'volume (l)' flow",
    ):
        assert words in result["command"]


def test_inspect_row_order_composition(tmp_path):
    source = _table(tmp_path / "source.csv", [[1], [3], [2]], header=["flow"])
    root = tmp_path / "out"
    result = _run("data", "compose", "--input", source, "--rows-are-time", "--output", root)
    assert result["status"] == "ok"
    inspected = _run("data", "inspect", "--result", root)
    assert inspected["status"] == "ok"
    assert inspected["data"]["output_timestamp"] is None
