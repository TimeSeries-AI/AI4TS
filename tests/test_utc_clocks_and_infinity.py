"""Plans read a naive clock only as declared UTC; compose refuses infinite measurements, which accounts count."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.contracts.fingerprints import content_sha256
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
               "--split_policy", "chronological", "--window_size", "6", "--output", folder, *extra, code=code)  # fmt: skip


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


@pytest.mark.parametrize("plan", [data_plan, analyze_plan])
def test_a_clock_that_mixes_naive_and_aware_times_is_refused(tmp_path, plan):
    path = wide(tmp_path, [f"{stamp}Z" if h % 2 else stamp for h, stamp in enumerate(NAIVE)])
    refused = plan(path, tmp_path / "plan", "--timezone", "UTC", code=1)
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


def test_compose_refuses_infinity_and_names_both_remedies(tmp_path):
    """Infinity is read by convention and never asked about; a composed measurement holding it is refused."""
    cells = ["inf" if h % 17 == 0 else "-Infinity" if h == 50 else str(h % 7) for h in range(96)]
    path = wide(tmp_path, [f"{stamp}Z" for stamp in NAIVE], cells)
    compose = ("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series")
    refused = run(*compose, "--output", tmp_path / "refused", code=1)
    details = {"check": "finite", "column": "v", "count": 7}
    assert_produced(refused, REGISTRY, "ARRAY_VALUES_INVALID", "non_finite", details=details)
    assert not (tmp_path / "refused").exists()
    for command in (("data", "inspect", path), ("data", "profile", "--input", path, "--task", "forecasting")):
        described = run(*command)
        assert described["data"]["column_account"]["non_finite"] == {"v": 7}, described
    missing = '{"missing": ["inf", "-Infinity"]}'
    composed = run(*compose, "--reading", "v", missing, "--output", tmp_path / "declared")
    assert composed["status"] == "ok", composed
    assert "inf" not in (tmp_path / "declared" / "data.csv").read_text().lower()


def test_text_that_spells_infinity_is_not_a_measurement(tmp_path):
    """A column holding other text is not read as numbers: its cells are left to the reading questions."""
    path = tmp_path / "wide.csv"
    rows = [f"{stamp}Z,{h % 7},{'inf' if h == 3 else f'site-{h % 3}'}\n" for h, stamp in enumerate(NAIVE)]
    path.write_text("time,v,note\n" + "".join(rows))
    composed = run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", "--output",
                   tmp_path / "out")  # fmt: skip
    assert composed["status"] == "ok", composed
    assert "non_finite" not in composed["data"]["column_account"]
