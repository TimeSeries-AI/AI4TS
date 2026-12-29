"""Statistical parameter, support and resource refusal producer tests."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from ai4ts.analysis.statistical_tests import run_test
from ai4ts.analysis.verify import _numeric_archive, verify_analysis
from ai4ts.client import TimeSeriesAI
from ai4ts.data_protocols.preparation import forecast_windows
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.data_protocols.profiling.analysis_plans import create_analysis_plan
from ai4ts.data_protocols.temporal.plans import create_temporal_plan
from ai4ts.data_protocols.temporal.results import inspect_temporal_result
from ai4ts.tsa_cli_core import from_error
from tests.test_analysis_execution import baseline, compute, publish_computed, reseal
from tests.test_plan_entries import forecast_plan
from tests.test_round7b_fingerprints import ROLES, _cli, _library, _source
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage


@pytest.mark.parametrize(
    "family,parameter,value,check,minimum",
    [
        ("ccf", "max_lag", 0, "range", 1),
        ("ccf", "max_lag", -1, "range", 1),
        ("ccf", "max_lag", 2.5, "type", 1),
        ("ccf", "max_lag", True, "type", 1),
        ("granger", "max_lag", "7", "type", 1),
        ("autocorrelation", "lag", -1, "range", 1),
        ("autocorrelation", "lag", True, "type", 1),
        ("seasonality", "period", 1, "range", 2),
        ("seasonality", "period", "4", "type", 2),
        ("trend", "min_bins", True, "type", 5),
    ],
)
def test_parameter_invalid(family, parameter, value, check, minimum):
    x = np.arange(32, dtype=float)
    with pytest.raises(ValueError) as caught:
        run_test(family, x, x[::-1], **{parameter: value})
    details = {"parameter": parameter, "check": check, "minimum": minimum}
    if type(value) in (int, float):
        details["actual"] = value
    else:
        details["actual_type"] = type(value).__name__
    actual = assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "STATISTICAL_PARAMETER_INVALID", "recover", details=details
    )
    assert actual["requires_approval"] is True
    assert_produced(
        from_error(caught.value, "agentictsa"),
        REGISTRY,
        "STATISTICAL_PARAMETER_INVALID",
        "recover",
        details=details,
        wrapped=True,
    )
    if parameter == "max_lag":
        assert str(caught.value) == "The stated maximum lag is too large for the available observations."


@pytest.mark.parametrize(
    "family,parameter,bound",
    [
        ("ccf", "max_lag", 27),
        ("granger", "max_lag", 9),
        ("autocorrelation", "lag", 31),
    ],
)
def test_lag_support_bound(family, parameter, bound):
    rng = np.random.default_rng(2024)
    x, y = rng.normal(size=(2, 32))
    result = run_test(family, x, y, **{parameter: bound})
    assert result
    _library(
        lambda: run_test(family, x, y, **{parameter: bound + 1}),
        "STATISTICAL_SUPPORT_TOO_SHORT",
        "choice",
        {"parameter": parameter, "maximum": bound, "available": 32},
    )


def test_resource_producers(tmp_path, monkeypatch):
    cases = set()
    x = np.arange(32, dtype=float)
    cases.add(
        _library(
            lambda: run_test("trend", x, alpha=0),
            "STATISTICAL_PARAMETER_INVALID",
            "recover",
            {"parameter": "alpha", "check": "range", "minimum": 0, "maximum": 1, "actual": 0},
        )
    )
    cases.add(
        _library(
            lambda: run_test("trend", x, method="unknown"),
            "STATISTICAL_PARAMETER_INVALID",
            "recover",
            {"parameter": "method", "check": "range", "actual_type": "str"},
        )
    )
    cases.add(
        _library(
            lambda: run_test("ccf", x, x[::-1], max_lag=28),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            "choice",
            {"parameter": "max_lag", "maximum": 27, "available": 32},
        )
    )
    cases.add(
        _library(
            lambda: run_test("seasonality", x, period=17),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            "choice",
            {"parameter": "period", "minimum": 34, "available": 32},
        )
    )
    cases.add(
        _library(
            lambda: run_test("trend", x, method="seasonal_trend", period=17),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            "choice",
            {"parameter": "period", "minimum": 34, "available": 32},
        )
    )
    cases.add(
        _library(
            lambda: run_test("trend", x, min_bins=33),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            "choice",
            {"parameter": "min_bins", "minimum": 33, "available": 32},
        )
    )
    cases.add(
        _library(
            lambda: run_test("trend", np.arange(5001.0)),
            "RESOURCE_LIMIT_EXCEEDED",
            "scope_limit",
            {"limit": "sen_slope_points", "measured": 5001, "maximum": 5000, "unit": "points"},
        )
    )
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 200)
    plan = forecast_plan(tmp_path)
    assert plan["status"] == "blocked"
    entry = assert_produced(plan, REGISTRY, "RESOURCE_LIMIT_EXCEEDED", "stride_found")
    assert entry["requires_approval"] is False
    assert forecast_plan(tmp_path, stride=entry["details"]["min_stride"])["status"] == "ready"
    cases.add(("RESOURCE_LIMIT_EXCEEDED", "stride_found"))
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 1)
    assert_produced(forecast_plan(tmp_path), REGISTRY, "RESOURCE_LIMIT_EXCEEDED", "scope_limit")
    archive = tmp_path / "arrays.npz"
    with ZipFile(archive, "w") as z:
        for i in range(513):
            z.writestr(f"entry-{i}", "")
    cases.add(
        _library(
            lambda: _numeric_archive(archive),
            "RESOURCE_LIMIT_EXCEEDED",
            "artifact_limit",
            {"limit": "numeric_archive_members", "measured": 513, "maximum": 512, "unit": "members"},
        )
    )
    source = _source(tmp_path / "series2.csv")
    result = create_analysis_plan(source, roles=ROLES, diagnostic_compute_seconds=30)
    assert_produced(result, REGISTRY, "RESOURCE_DECLARATION_INVALID", "correct_request")
    cases.add(("RESOURCE_DECLARATION_INVALID", "correct_request"))
    cases.add(
        _library(
            lambda: inspect_temporal_result(tmp_path, timeout=31),
            "RESOURCE_DECLARATION_INVALID",
            "correct_timeout",
            {"parameter": "timeout", "minimum": 0, "maximum": 30, "actual": 31.0},
        )
    )
    _cli(
        ["analyze", "plan", "--input", source, "--output", tmp_path / "plan", "--rows", "0:32769"],
        "RESOURCE_OPTIONS_INVALID",
        "rerun",
        2,
        {"option": "--rows", "actual": "invalid range", "minimum": 1, "maximum": 32768},
    )
    cases.add(("RESOURCE_OPTIONS_INVALID", "rerun"))
    assert not (tmp_path / "plan").exists()
    plan_path = tmp_path / "worker-plan.json"
    plan_path.write_text("{}")
    for tool in ("temporal", "reshape", "merge"):
        flags = [] if tool == "merge" else ["--input", source]
        _cli(
            ["data", tool, "run", *flags, "--plan", plan_path, "--output", tmp_path / tool, "--seconds", "nan"],
            "RESOURCE_OPTIONS_INVALID",
            "rerun",
            2,
            {"option": "--seconds", "actual": "nan", "minimum": 0, "maximum": 60},
        )
        assert not (tmp_path / tool).exists()
    # A worker stopped at its time limit: the run's failure and an inspection's verifier alike.
    temporal_plan = tmp_path / "timeout-plan" / "plan.json"
    temporal_plan.parent.mkdir()
    temporal_plan.write_text(json.dumps(create_temporal_plan(source, roles=ROLES, mode="normalize", timezone="UTC")))
    _cli(
        [
            "data",
            "temporal",
            "run",
            "--input",
            source,
            "--plan",
            temporal_plan,
            "--output",
            tmp_path / "late",
            "--seconds",
            "0.0001",
        ],
        "WORKER_TIME_LIMIT_EXCEEDED",
        "rerun",
        1,
        None,  # the elapsed seconds vary; the limit is checked by the result family's tests
        separate_output=True,
    )
    cases.add(("WORKER_TIME_LIMIT_EXCEEDED", "rerun"))
    # The check of a saved result has no output directory to renew.
    compose_sources([source], output=tmp_path / "saved", timestamp_column=ROLES["timestamp_col"], timezone="UTC")
    late = inspect_temporal_result(tmp_path / "saved", timeout=0.0001)
    assert_produced(late, REGISTRY, "WORKER_TIME_LIMIT_EXCEEDED", "check", details=None)
    cases.add(("WORKER_TIME_LIMIT_EXCEEDED", "check"))
    client = TimeSeriesAI(api_key="synthetic-test-key")
    client.chat_session_id = "synthetic-session"
    client.max_file_size_in_mb = 0

    def no_remote(*args, **kwargs):
        pytest.fail("An upload refusal must not contact the service.")

    monkeypatch.setattr(client, "_post", no_remote)
    cases.add(
        _library(
            lambda: client._post_to_endpoint("learn", source),
            "UPLOAD_LIMIT_EXCEEDED",
            "choice",
            {"measured_bytes": source.stat().st_size, "maximum_bytes": 0},
        )
    )
    cases.add(_record_type_case(tmp_path, "files"))
    cases.add(_record_type_case(tmp_path, "records"))
    from tests.test_round7b_split_cap import OPTIONS as STEPS
    from tests.test_round7b_split_cap import ROLES as CLOCK
    from tests.test_round7b_split_cap import source_file

    (tmp_path / "steps").mkdir()
    plan = create_analysis_plan(source_file(tmp_path / "steps", 430), roles=CLOCK, **STEPS)
    assert_produced(plan, REGISTRY, "RESOURCE_LIMIT_EXCEEDED", "forecast_steps")
    cases.add(("RESOURCE_LIMIT_EXCEEDED", "forecast_steps"))
    assert_producing_coverage(REGISTRY, cases, ["resource_bounds"])


def _record_type_case(tmp_path, field):
    import pandas as pd

    from ai4ts.analysis import artifacts

    root = tmp_path / ("record-" + field)
    root.mkdir()
    source = root / "source.csv"
    pd.DataFrame(
        {
            "id": "001",
            "time": pd.date_range("2024-01-01", periods=240, freq="5min", tz="UTC"),
            "x": np.tile(np.arange(12, dtype=float), 20),
        }
    ).to_csv(source, index=False)
    plan = baseline(source)
    ledger = root / "ledger.jsonl"
    bundle = publish_computed(root / "bundle", source, plan, ledger, compute(source, plan, ledger))
    verify_analysis(bundle)
    filename = "complete.json" if field == "files" else "results.json"
    path = bundle / filename
    obj = artifacts.read_json(path)
    obj[field] = [] if field == "files" else {}
    artifacts.write_json(path, obj)
    if field == "records":
        reseal(bundle)
    before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    details = {"field": field, "check": "type", "path": filename}
    pair = _library(lambda: verify_analysis(bundle), "ANALYSIS_RECORD_INVALID", "restore", details)
    _cli(["analyze", "inspect", "--analysis", bundle], "ANALYSIS_RECORD_INVALID", "restore", 1, details)
    assert {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before
    # Same bundle, correct container but too many records: numeric budget, not type.
    obj[field] = {str(i): {} for i in range(257)} if field == "files" else [{} for _ in range(65)]
    artifacts.write_json(path, obj)
    if field == "records":
        reseal(bundle)
    limit, measured, maximum, unit = (
        ("analysis_manifest_files", 257, 256, "files")
        if field == "files"
        else ("analysis_result_records", 65, 64, "records")
    )
    details = {"limit": limit, "measured": measured, "maximum": maximum, "unit": unit}
    _library(lambda: verify_analysis(bundle), "RESOURCE_LIMIT_EXCEEDED", "artifact_limit", details)
    _cli(["analyze", "inspect", "--analysis", bundle], "RESOURCE_LIMIT_EXCEEDED", "artifact_limit", 1, details)
    return pair


def test_recorded_manifest_limit(tmp_path):
    (tmp_path / "complete.json").write_text(
        json.dumps(
            {
                "schema": "timeseries-analysis-v1",
                "status": "success",
                "files": {f"entry-{i}": {} for i in range(257)},
            }
        )
    )
    from ai4ts.analysis.artifacts import SCHEMA

    path = tmp_path / "complete.json"
    obj = json.loads(path.read_text())
    obj["schema"] = SCHEMA
    path.write_text(json.dumps(obj))
    _library(
        lambda: verify_analysis(tmp_path),
        "RESOURCE_LIMIT_EXCEEDED",
        "artifact_limit",
        {"limit": "analysis_manifest_files", "measured": 257, "maximum": 256, "unit": "files"},
    )


def test_resource_ast_coverage():
    from tests.round7b_resource_coverage import snapshot
    from tests.test_tsa_cli_reasons import PACKAGE, core, coverage_problems

    actual, required = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_resource_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "resource_bounds" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path
