"""Actual split, leakage and replay refusal producers, with group coverage."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation import source_splits as splits
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.data_protocols.temporal import sources
from ai4ts.evaluation import sample_data, samples
from ai4ts.evaluation.positions import build_positions
from ai4ts.evaluation.tables import prediction_table
from tests.test_round7b_fingerprints import _library
from tests.test_round7b_split_cap import ROLES, source_file
from tests.test_sample_provenance import window_source
from tests.test_tsa_cli_reasons import (
    PACKAGE,
    REGISTRY,
    assert_produced,
    assert_producing_coverage,
    core,
    coverage_problems,
)


def test_split_producing_coverage(tmp_path, monkeypatch):
    cases = []
    source = source_file(tmp_path, 100)
    data = pd.DataFrame({"id": ["a", "a", "b", "b"], "x": [1, 2, 3, 4]})
    roles = {**ROLES, "sample_id_col": "id", "timestamp_col": None}
    cases.append(
        _library(
            lambda: splits.split_by_sample_id(data, sample_id_col="id"),
            "SPLIT_SUPPORT_TOO_SHORT",
            "choice",
            {"measured": 2, "minimum": 3, "unit": "entities"},
        )
    )
    cases.append(
        _library(
            lambda: splits.split_by_sample_id(
                data, train_ratio=-0.1, val_ratio=0.6, test_ratio=0.5, sample_id_col="id"
            ),
            "SPLIT_DECLARATION_INVALID",
            "correct",
            {"check": "range", "field": "split_ratio", "minimum": 0},
        )
    )
    cases.append(
        _library(
            lambda: splits.split_source_rows(source, ROLES, policy="invalid"), "SPLIT_POLICY_UNSUPPORTED", "choice"
        )
    )
    record = {"policy": "entity", "rows": {"train": [0], "val": [1], "test": [2]}}
    cases.append(
        _library(
            lambda: splits.validate_source_split(data, roles, record, "imputation", strict=True),
            "SPLIT_COVERAGE_INVALID",
            "bound",
        )
    )
    record["rows"]["test"].append(3)
    cases.append(
        _library(
            lambda: splits.validate_source_split(data, roles, record, "classification", set_type="full"),
            "SPLIT_ISOLATION_INVALID",
            "redesign",
            {"check": "entity_overlap"},
        )
    )
    cases.append(
        _library(
            lambda: prepare_for_pypots(source, missing_rate=float("nan")),
            "SPLIT_DECLARATION_INVALID",
            "correct",
            {"check": "range", "field": "missing_rate"},
        )
    )

    # Direct public planner rejection; a plan carries the producing diagnostic.
    plan = create_ingestion_plan(
        source,
        "forecasting",
        roles=ROLES,
        split_policy="chronological",
        window_size=8,
        horizon=2,
        targets=["x"],
        window_stride=100,
        window_phase="aligned",
    )
    assert plan["status"] == "blocked", plan
    assert_produced(plan, REGISTRY, "FORECAST_WINDOWS_MISSING", "choice")
    cases.append(("FORECAST_WINDOWS_MISSING", "choice"))

    plan = create_ingestion_plan(
        source, "forecasting", roles=ROLES, split_policy="chronological", window_size=4, horizon=2, targets=["x"]
    )
    assert plan["status"] == "ready", plan
    positions = build_positions(source, plan, "val")
    cases.append(_library(lambda: prediction_table(positions, np.zeros(1)), "EVALUATION_POSITIONS_MISMATCH", "bound"))

    from tests.test_covariates import frames, validate

    history, future = frames.__wrapped__()
    cases.append(_library(lambda: validate((history, future.assign(sales=1))), "HELDOUT_READING_UNSAFE", "draft"))

    # Replay checks see the partition and physical-time mapping after donor validation.
    # Use a seam at the earlier validator to witness the otherwise unwitnessed downstream guards.
    monkeypatch.setattr(sources, "validate_ingestion_plan", lambda donor, path: donor)
    donor = {"roles": roles, "split": record}
    cases.append(
        _library(
            lambda: sources._partition(data, roles, {i: i for i in data.index}, donor, source),
            "RECORDED_SPLIT_ENTITY_ISOLATION_INVALID",
            "restore",
        )
    )
    donor["split"] = {"policy": "chronological", "rows": {"train": [2], "val": [0], "test": [1, 3]}}
    one = data.assign(id="a")
    cases.append(
        _library(
            lambda: sources._partition(one, roles, {i: i for i in one.index}, donor, source),
            "RECORDED_SPLIT_CHRONOLOGY_INVALID",
            "restore",
        )
    )

    sample = window_source(tmp_path, split=["train"] * 200)
    cases.append(_library(lambda: sample_data.create_plan(sample, "classification"), "SPLIT_ROLES_MISSING", "declare"))
    sample = window_source(tmp_path)
    plan = sample_data.create_plan(sample, "classification")
    bound = copy.deepcopy(plan)
    bound["validation_fraction"] = -0.1
    cases.append(
        _library(
            lambda: sample_data.validate_source(sample, bound),
            "SPLIT_COVERAGE_INVALID",
            "bound",
            {"check": "validation_fraction"},
        )
    )
    cases.append(
        _library(
            lambda: sample_data.create_plan(sample, "classification", test_fraction=float("nan")),
            "SPLIT_DECLARATION_INVALID",
            "correct",
            {"check": "range", "field": "test_fraction", "minimum": 0, "maximum": 1},
        )
    )
    bound = copy.deepcopy(plan)
    bound["classes"] = []
    cases.append(_library(lambda: samples.build_positions(sample, bound, "val"), "TRAINING_CLASS_MISSING", "choice"))
    short = tmp_path / "short.csv"
    short.write_text("clock,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7}\n" for h in range(20)))
    blocked = create_ingestion_plan(
        short, "forecasting", roles=ROLES, split_policy="chronological", window_size=4, horizon=2, targets=["x"]
    )
    details = {"role": "val", "entity": "0", "measured": 2, "minimum": 6, "unit": "rows"}
    details |= {"series_rows": 20, "series_rows_needed": 60, "longest_horizon": 0}
    assert_produced(blocked, REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "window", details=details)
    late = tmp_path / "late.csv"
    late.write_text("clock,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h if h > 20 else ''}\n" for h in range(24)))
    late = create_ingestion_plan(late, "imputation", roles=ROLES, split_policy="chronological", window_size=2)
    assert_produced(late, REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "empty_column")
    cases.append(("SPLIT_SUPPORT_TOO_SHORT", "empty_column"))
    # Several series cut at the same times need a clock.
    clockless = tmp_path / "clockless.csv"
    clockless.write_text("id,x\n" + "".join(f"{i},{h % 7}\n" for i in "ab" for h in range(80)))
    named = {**ROLES, "sample_id_col": "id", "timestamp_col": None}
    clockless = create_ingestion_plan(
        clockless, "imputation", roles=named, split_policy="chronological", window_size=4, rows_are_time=True
    )
    assert_produced(clockless, REGISTRY, "SPLIT_POLICY_UNSUPPORTED", "shared_clock")
    cases.append(("SPLIT_POLICY_UNSUPPORTED", "shared_clock"))
    cases.append(("SPLIT_SUPPORT_TOO_SHORT", "window"))
    assert_producing_coverage(REGISTRY, cases, ["splits_leakage"])


def test_split_ast_coverage():
    from tests.round7b_splits_coverage import snapshot

    actual, required = snapshot(PACKAGE, REGISTRY)
    expected = json.loads(Path(__file__).with_name("round7b_splits_sites.json").read_text())
    assert actual == expected
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "splits_leakage" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path
