"""Plans read a naive clock only as declared UTC and refuse an infinite feature; accounts count infinities."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.derived_sources import recorded_timezone
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

NAIVE = [f"2024-02-{1 + h // 24:02} {h % 24:02}:00:00" for h in range(96)]


def run(*args, code=0):
    reply = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert reply.exit_code == code, reply.output
    return json.loads(reply.stdout)


def wide(folder, clock=NAIVE, cells=None):
    path = folder / "wide.csv"
    cells = cells or [str(h % 7) for h in range(len(clock))]
    path.write_text("time,v\n" + "".join(f"{stamp},{cell}\n" for stamp, cell in zip(clock, cells, strict=True)))
    return path


def data_plan(path, folder, *extra, code=0):
    return run("data", "plan", "--input", path, "--task", "imputation", "--timestamp", "time", "--features", "v",
               "--split-policy", "chronological", "--window-size", "6", "--output", folder, *extra, code=code)  # fmt: skip


def analyze_plan(path, folder, *extra, code=0):
    return run("analyze", "plan", "--input", path, "--timestamp", "time", "--features", "v", "--output", folder,
               *extra, code=code)  # fmt: skip


@pytest.mark.parametrize("plan", [data_plan, analyze_plan])
def test_a_plan_reads_a_naive_clock_only_as_declared_utc(tmp_path, plan):
    """Every later reader of these plans reads the clock as UTC, so a naive clock asks first; zones are composed."""
    path = wide(tmp_path)
    asked = plan(path, tmp_path / "asked")
    (question,) = asked["questions"]
    assert (question["reason"], question["target"], question["details"]) == (
        "TIMEZONE_UNDECLARED",
        "--timezone",
        {"column": "time"},
    )
    utc, zone = question["choices"]
    assert utc["args"] == ["--timezone", "UTC"]
    assert zone["argv"][1:3] == ["data", "compose"] and "--timestamp-column" in zone["argv"]
    assert zone["supply"] == {"option": "--timezone", "value_type": "timezone"}
    assert plan(path, tmp_path / "utc", "--timezone", "UTC")["status"] == "ok"
    refused = plan(path, tmp_path / "zone", "--timezone", "Europe/Berlin", code=2)
    details = {"option": "--timezone", "timezone": "Europe/Berlin"}
    assert_produced(refused, REGISTRY, "TIMEZONE_INVALID", "compose_first", details=details)
    unknown = plan(path, tmp_path / "unknown", "--timezone", "Mars/Olympus", code=2)
    assert_produced(unknown, REGISTRY, "TIMEZONE_INVALID", "rerun", details={**details, "timezone": "Mars/Olympus"})
    (tmp_path / "aware").mkdir()
    aware = wide(tmp_path / "aware", [f"{stamp}Z" for stamp in NAIVE])
    assert plan(aware, tmp_path / "aware-plan")["status"] == "ok"
    # Offsets decide an aware clock's instants, so a declared zone changes nothing there.
    assert plan(aware, tmp_path / "aware-zone", "--timezone", "Europe/Berlin")["status"] == "ok"


COMPACT = {
    "hour": [f"2024-02-{1 + h // 24:02}T{h % 24:02}Z" for h in range(96)],
    "basic": [f"2024-02-{1 + h // 24:02}T{h % 24:02}0000Z" for h in range(96)],
    "hour-offset": [f"2024-02-{1 + h // 24:02}T{h % 24:02}+08:00" for h in range(96)],
    "basic-offset": [f"2024-02-{1 + h // 24:02}T{h % 24:02}0000+0800" for h in range(96)],
    "two-spaces": [f"2024-02-{1 + h // 24:02}  {h % 24:02}:00:00Z" for h in range(96)],
}


@pytest.mark.parametrize("plan", [data_plan, analyze_plan])
@pytest.mark.parametrize("form", COMPACT)
def test_an_aware_clock_in_any_iso_form_is_read_without_a_question(tmp_path, plan, form):
    """Hour-only and basic ISO times carry their offsets too: no question, and the plan replays."""
    from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
    from ai4ts.data_protocols.profiling.analysis_plans import validate_analysis_plan

    path = wide(tmp_path, COMPACT[form])
    if form == "two-spaces" and plan is data_plan:
        # data plan's strict ISO reader refuses this spacing, as at earlier versions, without a timezone question.
        refused = plan(path, tmp_path / "plan", code=1)
        assert refused["diagnostics"][0]["reason"] == "TIMESTAMP_UNREADABLE", refused
        return
    planned = plan(path, tmp_path / "plan")
    assert planned["status"] == "ok" and not planned["questions"], planned
    saved = json.loads((tmp_path / "plan" / "plan.json").read_text())
    assert saved["status"] == "ready" and "timezone" not in saved["request"]
    (validate_ingestion_plan if plan is data_plan else validate_analysis_plan)(saved, path)


@pytest.mark.parametrize("plan", [data_plan, analyze_plan])
def test_a_clock_that_mixes_naive_and_aware_times_is_refused(tmp_path, plan):
    for name, clock in (
        ("extended", [f"{stamp}Z" if h % 2 else stamp for h, stamp in enumerate(NAIVE)]),
        ("basic", [COMPACT["basic"][h] if h % 2 else stamp for h, stamp in enumerate(NAIVE)]),
    ):
        (tmp_path / name).mkdir()
        for declared in ((), ("--timezone", "UTC")):
            refused = plan(wide(tmp_path / name, clock), tmp_path / name / f"plan{len(declared)}", *declared, code=1)
            details = {"check": "mixed_awareness", "column": "time"}
            assert_produced(refused, REGISTRY, "LOCAL_TIME_INVALID", "resolve_local_time", details=details)


def test_an_earlier_plan_of_a_naive_clock_is_planned_again(tmp_path):
    """Plans made before the question stored no timezone: replaying them asks it, so they are planned again."""
    from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan, validate_ingestion_plan
    from ai4ts.data_protocols.profiling.analysis_plans import create_analysis_plan, validate_analysis_plan

    path = wide(tmp_path)
    roles = {"sample_id_col": None, "timestamp_col": "time", "feature_cols": ["v"], "label_col": None}
    ingestion = create_ingestion_plan(path, "imputation", roles, "chronological", 6, timezone="UTC")
    analysis = create_analysis_plan(path, roles=roles, timezone="UTC")
    for plan, validate, kind, excluded in (
        (ingestion, validate_ingestion_plan, "ingestion", ("sha256", "execution_identity")),
        (analysis, validate_analysis_plan, "analysis", ("sha256",)),
    ):
        assert plan["status"] == "ready", plan
        del plan["request"]["timezone"]  # exactly the plan an earlier version made of this source
        plan["sha256"] = content_sha256({key: value for key, value in plan.items() if key not in excluded})
        with pytest.raises(ValueError) as caught:
            validate(plan, path)
        assert (caught.value.reason, caught.value.details) == (
            "PLAN_CHANGED",
            {"plan_kind": kind, "path": "plan.json", "check": "reading", "column": "time"},
        )


AWARE = [f"{stamp}Z" for stamp in NAIVE]
PANDAS_2 = pd.__version__.startswith("2.")
reads_huge_numbers = pytest.mark.skipif(PANDAS_2, reason="pandas 2 reads a number beyond the float range as text")


def compose(path, folder, *readings, code=0):
    return run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", *readings,
               "--output", folder, code=code)  # fmt: skip


def test_a_plan_refuses_an_infinite_feature_and_its_fix_composes_it_again(tmp_path):
    """compose knows no roles, so it publishes and counts; a plan refuses a feature it cannot read as finite."""
    huge = "Infinity" if PANDAS_2 else "1e309"
    cells = ["inf" if h % 17 == 0 else "-Infinity" if h == 50 else huge if h == 60 else str(h % 7) for h in range(96)]
    path = wide(tmp_path, AWARE, cells)
    composed = compose(path, tmp_path / "composed")
    assert composed["data"]["unstable"]["column_account"]["non_finite"] == {"v": 8}, composed
    for command in (("data", "inspect", path), ("data", "profile", "--input", path, "--task", "forecasting")):
        data = run(*command)["data"]
        assert {row["column"]: row["non_finite"] for row in data["columns"] if "non_finite" in row} == {"v": 8}
    spellings = ["-Infinity", huge, "inf"]
    details = {"check": "finite", "column": "v", "count": 8, "spellings": spellings, "spellings_total": 3}
    for plan in (data_plan, analyze_plan):
        for source in (path, tmp_path / "composed" / "data.csv"):
            refused = plan(source, tmp_path / f"{plan.__name__}-{source.parent.name}", code=1)
            assert_produced(refused, REGISTRY, "ARRAY_VALUES_INVALID", "non_finite", details=details)
    # The fix, followed: compose with the spellings declared missing, then plan the composition.
    declared = compose(path, tmp_path / "declared", "--reading", "v", json.dumps({"missing": spellings}))
    assert not any("non_finite" in row for row in declared["data"]["columns"])
    for plan in (data_plan, analyze_plan):
        assert plan(tmp_path / "declared" / "data.csv", tmp_path / f"{plan.__name__}-ready")["status"] == "ok"


@pytest.mark.parametrize("header", ["sensor reading", "sensor's reading", "x" * 128])
def test_the_infinity_fix_names_no_column_text(tmp_path, header):
    """The fix points at details.column, so a header with spaces, quotes or 128 characters keeps a typed refusal."""
    path = tmp_path / "wide.csv"
    rows = [f"{stamp},{'inf' if h % 8 == 0 else h % 5}\n" for h, stamp in enumerate(AWARE)]
    path.write_text(f'time,"{header}"\n' + "".join(rows))
    refused = run("data", "plan", "--input", path, "--task", "imputation", "--timestamp", "time", "--features",
                  header, "--split-policy", "chronological", "--window-size", "6", "--output", tmp_path / "p",
                  code=1)  # fmt: skip
    details = {"check": "finite", "column": header, "count": 12, "spellings": ["inf"], "spellings_total": 1}
    assert_produced(refused, REGISTRY, "ARRAY_VALUES_INVALID", "non_finite", details=details)
    assert header not in refused["diagnostics"][0]["fix"]
    declared = compose(path, tmp_path / "declared", "--reading", header, '{"missing": ["inf"]}')
    assert declared["status"] == "ok", declared


def test_a_class_label_spelled_inf_is_not_a_measurement(tmp_path):
    """compose cannot tell a label from a measurement; the plan, which knows the roles, reads the label as a class."""
    path = tmp_path / "labels.csv"
    rows = [
        f"series-{entity:02},2024-02-01T{hour:02}:00:00Z,{(entity + hour) % 5},{'inf' if entity % 2 else '1'}\n"
        for entity in range(20)
        for hour in range(12)
    ]
    path.write_text("id,time,v,label\n" + "".join(rows))
    composed = run("data", "compose", "--input", path, "--timestamp-column", "time", "--sample-id", "id", "--output",
                   tmp_path / "composed")  # fmt: skip
    assert composed["data"]["unstable"]["column_account"]["non_finite"] == {"label": 120}
    planned = run("data", "plan", "--input", tmp_path / "composed" / "data.csv", "--task", "classification",
                  "--sample-id", "id", "--timestamp", "time", "--features", "v", "--label", "label",
                  "--split-policy", "entity", "--window-size", "12", "--output", tmp_path / "plan")  # fmt: skip
    assert planned["status"] == "ok", planned


def test_text_that_spells_infinity_is_not_a_measurement(tmp_path):
    """A column holding other text is not read as numbers: its cells are left to the reading questions."""
    path = tmp_path / "wide.csv"
    rows = [f"{stamp}Z,{h % 7},{'inf' if h == 3 else f'site-{h % 3}'}\n" for h, stamp in enumerate(NAIVE)]
    path.write_text("time,v,note\n" + "".join(rows))
    composed = run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", "--output",
                   tmp_path / "out")  # fmt: skip
    assert composed["status"] == "ok", composed
    assert "non_finite" not in composed["data"]["unstable"]["column_account"]


@reads_huge_numbers
@pytest.mark.parametrize("plan", [data_plan, analyze_plan])
def test_spellings_that_do_not_fit_the_details_are_found_in_the_source(tmp_path, plan):
    """Too long or too many to list: the fix says to find them all, and declaring them all makes the plan ready."""
    long = "1e" + "0" * 70 + "309"
    many = [f"{digit}e{400 + digit}" for digit in range(1, 10)]
    for name, spellings in (("long", [long]), ("many", many)):
        cells = [spellings[h % len(spellings)] if h % 4 == 0 else str(h % 5) for h in range(96)]
        (tmp_path / name).mkdir()
        path = wide(tmp_path / name, AWARE, cells)
        refused = plan(path, tmp_path / name / "plan", code=1)
        listed = [text for text in sorted(spellings) if len(text) <= 64][:8]
        details = {
            "check": "finite",
            "column": "v",
            "count": 24,
            "spellings": listed,
            "spellings_total": len(spellings),
        }
        assert_produced(refused, REGISTRY, "ARRAY_VALUES_INVALID", "non_finite_unlisted", details=details)
        compose(path, tmp_path / name / "declared", "--reading", "v", json.dumps({"missing": spellings}))
        assert plan(tmp_path / name / "declared" / "data.csv", tmp_path / name / "ready")["status"] == "ok"


@reads_huge_numbers
def test_a_merge_source_counts_cells_by_their_declared_reading(tmp_path):
    """A merge source's cells are counted after its decimal comma is read, and its fix edits its --sources entry."""
    from ai4ts.data_protocols.merge import create_merge_plan

    overflow = "9" * 310 + ",0"
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text(
        "time,x\n" + "".join(f'{stamp},"{overflow if h % 8 == 0 else f"{h % 5},0"}"\n' for h, stamp in enumerate(AWARE))
    )
    b.write_text("time,y\n" + "".join(f"{stamp},{h % 5}\n" for h, stamp in enumerate(AWARE)))
    roles = {"sample_id_col": None, "timestamp_col": "time", "label_col": None}
    keep = {"retain_columns": [], "drop_columns": []}

    def merged(rule):
        return create_merge_plan(
            [
                {"source_id": "a", "path": str(a), "roles": {**roles, "feature_cols": ["x"]}, **keep,
                 "readings": {"x": rule}},
                {"source_id": "b", "path": str(b), "roles": {**roles, "feature_cols": ["y"]}, **keep},
            ],
            join="left",
            single_series=True,
        )  # fmt: skip

    refused = merged({"decimal": ","})
    details = {"check": "finite", "column": "x", "source": "a", "count": 12, "spellings": [], "spellings_total": 1}
    assert_produced(refused, REGISTRY, "ARRAY_VALUES_INVALID", "non_finite_source", details=details)
    assert merged({"decimal": ",", "missing": [overflow]})["status"] == "ready"


def time_basis(folder, month, zone, code=1):
    source = folder / "source.csv"
    source.write_text("time,x\n" + "".join(f"2026-{month}T{hour:02d}:00:00,{hour}\n" for hour in range(6)))
    args = ["data", "time-basis", "--input", str(source), "--timestamp", "time", "--features", "x", "--json"]
    result = CliRunner().invoke(cli, [*args, "--timezone", zone])
    assert result.exit_code == code, result.output
    return json.loads(result.stdout)["diagnostics"][0]


@pytest.mark.parametrize("month, variant", [("03-08", "skipped_hour"), ("11-01", "resolve_local_time")])
def test_a_time_that_the_zone_skips_says_the_zone_is_wrong(tmp_path, month, variant):
    """A clock that shows a skipped hour does not follow the zone; a repeated hour does not say so."""
    assert time_basis(tmp_path, month, "Unknown/Zone", code=2)["reason"] == "TIMEZONE_INVALID"
    refused = time_basis(tmp_path, month, "America/New_York")
    assert_produced(refused, REGISTRY, "LOCAL_TIME_INVALID", variant)
    assert ("does not follow this zone" in refused["fix"]) == (variant == "skipped_hour")


def daily(folder, spell):
    """400 days, across both clock changes of a year."""
    return wide(folder, [spell(day) for day in pd.date_range("2024-01-01", periods=400)])


@pytest.mark.parametrize(
    ("spell", "compose"),
    [
        (lambda day: day.strftime("%Y-%m-%d"), False),
        (lambda day: day.strftime("%Y-%m-%d 00:00:00"), False),
        (lambda day: day.strftime("%Y-%m-%d"), True),
        (lambda day: day.strftime("%d %b %Y"), True),
    ],
)
def test_dates_without_a_time_of_day_are_calendar_days(tmp_path, spell, compose):
    path, folder = daily(tmp_path, spell), tmp_path / "out"
    source = ["--input", path]
    if compose:
        composed = run("data", "compose", *source, "--timestamp-column", "time", "--single-series",
                       "--timestamp-format", "%Y-%m-%d" if spell(pd.Timestamp("2024-01-01"))[4] == "-" else "%d %b %Y",
                       "--output", tmp_path / "clock")  # fmt: skip
        assert composed["data"]["calendar_days"] is True and composed["data"]["timezone"] is None
        assert run("data", "inspect", "--result", tmp_path / "clock")["status"] == "ok"  # replays the composition
        assert recorded_timezone(tmp_path / "clock" / "data.csv", "time") == "UTC"
        path = tmp_path / "clock" / "data.csv"
        assert path.read_text().splitlines()[1].startswith("2024-01-01T00:00:00Z,")
    for plan in (data_plan, analyze_plan):
        assert plan(path, folder / plan.__name__)["status"] == "ok"
    saved = json.loads((folder / "data_plan" / "plan.json").read_text())
    assert saved["confirmation"]["time"] == "dates without a time of day, read as calendar days"
    assert saved["sampling"][0]["regular_step_seconds"] == 86400


@pytest.mark.parametrize(
    "step, skip, days", [("12h", 0, False), ("36h", 2, False), ("24h", 1, True), ("12h", None, True)]
)
def test_a_grid_that_adds_times_of_day_does_not_keep_calendar_days(tmp_path, step, skip, days):
    """A row added at noon would be written like the midnight before it."""
    count = 1 if skip is None else 28
    path = wide(
        tmp_path, [str(day.date()) for day in pd.date_range("2024-02-01", periods=count, freq=f"{(skip or 0) + 1}D")]
    )
    composed = run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series",
                   "--frequency", step, "--output", tmp_path / "clock")  # fmt: skip
    assert composed["data"].get("calendar_days", False) is days
    assert run("data", "inspect", "--result", tmp_path / "clock")["status"] == "ok"
    written = pd.read_csv(tmp_path / "clock" / "data.csv")["time"]
    assert written.is_unique and written.str.contains("T00:00:00").all() == days


def test_a_zone_that_makes_days_uneven_is_named_as_the_cause(tmp_path):
    path = daily(tmp_path, lambda day: day.strftime("%Y-%m-%d"))
    refused = data_plan(path, tmp_path / "zone", "--timezone", "America/New_York", code=2)
    details = {"option": "--timezone", "timezone": "America/New_York"}
    assert_produced(refused, REGISTRY, "TIMEZONE_INVALID", "calendar_days", details=details)
    run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", "--timezone",
        "America/New_York", "--output", tmp_path / "clock")  # fmt: skip
    uneven = data_plan(tmp_path / "clock" / "data.csv", tmp_path / "uneven", code=1)
    details = {"check": "clock_change", "column": "time"}
    assert_produced(uneven, REGISTRY, "CLOCK_CADENCE_MISMATCH", "clock_change", details=details)


def test_a_time_of_day_or_an_offset_among_dates_is_not_a_calendar_day(tmp_path):
    clock = [f"2024-02-{day:02}" for day in range(1, 28)]
    compose = ("data", "compose", "--timestamp-column", "time", "--single-series")
    asked = run(*compose, "--input", wide(tmp_path, [*clock, "2024-02-28 05:00"]), "--output", tmp_path / "a")
    assert [item["reason"] for item in asked["questions"]] == ["TIMEZONE_UNDECLARED"]
    mixed = run(*compose, "--input", wide(tmp_path, [*clock, "2024-02-28T00:00Z"]), "--output", tmp_path / "b", code=1)
    assert_produced(mixed, REGISTRY, "LOCAL_TIME_INVALID", "resolve_local_time")


def test_year_month_and_day_columns_are_calendar_days(tmp_path):
    """The table asks what its clock is, and the offered answer gives compose the columns in its own order."""
    days = pd.date_range("2024-01-01", periods=400)
    path = tmp_path / "parts.csv"
    pd.DataFrame({"Day": days.day, "Month": days.month, "Year": days.year, "x": range(400)}).to_csv(path, index=False)
    asked = run("data", "plan", "--input", path, "--task", "forecasting", "--features", "x",
                "--window-size", "14", "--n-pred-steps", "7", "--output", tmp_path / "plan")  # fmt: skip
    question = next(item for item in asked["questions"] if item["reason"] == "CLOCK_UNDECLARED")
    offered = next(item for item in question["choices"] if item["value"] == "date_parts")
    assert "Year,Month,Day" in json.dumps(offered)
    composed = run("data", "compose", "--input", path, "--date-parts", "Year,Month,Day", "--single-series",
                   "--output", tmp_path / "clock")  # fmt: skip
    assert composed["data"]["calendar_days"] is True and composed["data"]["timezone"] is None
    assert run("data", "inspect", "--result", tmp_path / "clock")["status"] == "ok"
    assert "2025-02-03T00:00:00Z" in (tmp_path / "clock" / "data.csv").read_text().splitlines()[-1]
