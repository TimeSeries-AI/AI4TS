"""Forecast table alignment, manual scoring and test-access receipts."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.ingestion import create_ingestion_plan
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.evaluation import FORECAST_PROTOCOL_VERSION
from ai4ts.evaluation.positions import POSITION_KEYS, build_positions, seasonal_period
from ai4ts.evaluation.receipts import (
    TEST_ARTIFACTS,
    artifact_hashes,
    begin_test,
    complete_test,
    read_json,
    write_json,
    write_manifest,
)
from ai4ts.evaluation.receipts import (
    test_state as heldout_state,
)
from ai4ts.evaluation.scoring import score
from ai4ts.evaluation.tables import (
    prediction_table,
    prediction_table_from_rows,
    read_tables,
    write_tables,
)
from ai4ts.evaluation.verification import verify_run, verify_score


@pytest.fixture
def plan_and_source(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame({"series": ["a"] * 60 + ["b"] * 60, "y": np.tile(np.arange(60, dtype=float), 2)}).to_csv(
        source,
        index=False,
    )
    plan = create_ingestion_plan(
        source,
        "forecasting",
        roles={
            "sample_id_col": "series",
            "timestamp_col": None,
            "label_col": None,
            "feature_cols": ["y"],
        },
        split_policy="entity_chronological",
        window_size=2,
        horizon=2,
        targets=["y"],
        allow_irregular=True,
        rows_are_time=True,
    )
    assert plan["status"] == "ready", plan
    return plan, source


def test_raw_positions_and_scores(plan_and_source, tmp_path):
    plan, source = plan_and_source
    raw = pd.read_csv(source)
    missing_row = plan["split"]["rows"]["val"][-1]
    raw.loc[missing_row, "y"] = np.nan
    raw.to_csv(source, index=False)
    plan = create_ingestion_plan(source, **plan["request"])
    positions = build_positions(source, plan, "val")
    assert not positions.mask.all()
    np.testing.assert_allclose(
        positions.frame["truth"],
        raw.loc[positions.frame["target_row"], "y"],
        equal_nan=True,
    )
    assert positions.sha256 != build_positions(source, plan, "test").sha256
    assert positions.sha256 == build_positions(source, plan, "val").sha256

    # Entity A has errors of (1, 3) per origin. Entity B has error 4 at every observed position.
    errors = np.array([[1], [3]]) + np.where(
        positions.frame["entity"].to_numpy().reshape(positions.truth.shape) == "a",
        0,
        np.array([[3], [1]]),
    )
    forecasts = positions.truth + errors
    baseline = prediction_table(positions, positions.truth + 8)
    rows = positions.frame[POSITION_KEYS].assign(prediction=forecasts.ravel(), fallback=2)
    table = prediction_table_from_rows(positions, rows.sample(frac=1, random_state=19))
    array = prediction_table(positions, forecasts, fallback=np.full(forecasts.shape, 2))
    np.testing.assert_array_equal(table.values, forecasts)
    result = score(table, positions, rmse=True, persistence=baseline, training_means=True)
    assert result == score(array, positions, rmse=True, persistence=baseline, training_means=True)
    n_a = int((positions.frame["entity"] == "a").sum())
    n_b = int(positions.mask.sum()) - n_a
    # Three complete windows per entity, except for the final missing B target.
    assert (n_a, n_b) == (6, 5)
    assert result["metrics"]["per_entity"]["a"]["scored_positions"] == 6
    assert result["metrics"]["per_entity"]["b"]["scored_positions"] == 5
    assert result["metrics"]["macro_mae"] == 3
    assert result["metrics"]["macro_rmse"] == pytest.approx((np.sqrt(5) + 4) / 2)
    assert result["metrics"]["micro_mae"] == pytest.approx((2 * n_a + 4 * n_b) / (n_a + n_b))
    assert result["skill"]["macro_mae"] == 1 - 3 / 8
    assert result["scored_entity_mean_count"] == n_a + n_b
    assert result["fallback_count"] == len(rows)
    with pytest.raises(ValueError, match="exactly once"):
        prediction_table_from_rows(positions, rows.iloc[:-1])
    with pytest.raises(ValueError, match="evaluation positions"):
        score(replace(table, positions_sha256="different"), positions)

    path = tmp_path / "forecasts.csv"
    receipt = write_tables(path, positions, {"a": table, "persistence": baseline})
    assert receipt["version"] == FORECAST_PROTOCOL_VERSION
    restored = read_tables(path, positions, ["a", "persistence"], receipt=receipt)
    verify_score(
        result,
        restored["a"],
        positions,
        rmse=True,
        persistence=restored["persistence"],
        training_means=True,
    )
    result["metrics"]["macro_mae"] += 1
    with pytest.raises(ValueError, match="macro_mae"):
        verify_score(
            result,
            restored["a"],
            positions,
            rmse=True,
            persistence=restored["persistence"],
            training_means=True,
        )
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="protocol receipt"):
        read_tables(path, positions, ["a", "persistence"], receipt=receipt)


def _receipt_run(tmp_path):
    write_json(tmp_path / "selection.json", {"selected_method": "persistence"})
    manifest = {
        "version": 2,
        "task": "forecasting",
        "selection_status": "completed",
        "test_access": [],
        "active_test": None,
        "artifacts": artifact_hashes(tmp_path),
        "commands": [],
    }
    write_json(tmp_path / "manifest.json", manifest)
    return manifest


def test_heldout_intent_retry_and_exploratory_receipts(tmp_path):
    _receipt_run(tmp_path)
    begin_test(tmp_path, mode="first")
    assert read_json(tmp_path / "manifest.json")["test_access"][0]["status"] == "started"
    assert heldout_state(tmp_path)["retry_allowed"]
    with pytest.raises(ValueError, match="--retry"):
        begin_test(tmp_path, mode="first")
    attempt = begin_test(tmp_path, mode="retry")
    for name in TEST_ARTIFACTS:
        (tmp_path / name).write_text("confirmatory")
    complete_test(tmp_path, attempt, {})
    with pytest.raises(ValueError, match="--exploratory"):
        begin_test(tmp_path, mode="retry")
    exploratory = begin_test(tmp_path, mode="exploratory", reason="Check determinism")
    for name in TEST_ARTIFACTS:
        (tmp_path / exploratory["directory"] / name).write_text("exploratory")
    complete_test(tmp_path, exploratory, {})
    state = heldout_state(tmp_path)
    assert state["used"] and not state["retry_allowed"]
    assert state["confirmatory"] == state["attempts"][1]
    assert [row["status"] for row in state["attempts"]] == ["failed", "completed", "completed"]
    assert state["attempts"][-1]["exploratory"] is True
    assert (tmp_path / "test.json").read_text() == "confirmatory"


def test_partial_test_write_seals_late(tmp_path):
    _receipt_run(tmp_path)
    begin_test(tmp_path, mode="first")
    (tmp_path / "test_forecasts.csv").write_text("predictions")
    state = heldout_state(tmp_path)
    assert state["used"] and not state["retry_allowed"] and state["confirmatory"] is None
    assert state["attempts"][0]["sealed_late"] is True
    with pytest.raises(ValueError, match="--exploratory"):
        begin_test(tmp_path, mode="retry")


@pytest.mark.parametrize("status,used", [("completed", True), ("incomplete", True), ("failed", False)])
def test_legacy_ledger_without_artifacts(tmp_path, status, used):
    manifest = _receipt_run(tmp_path)
    manifest["test_access"] = [{"status": status, "selection_sha256": "prior", "started_at": "2024-01-01"}]
    write_json(tmp_path / "manifest.json", manifest)
    state = heldout_state(tmp_path)
    assert state["used"] is used and state["retry_allowed"] is not used
    assert state["confirmatory"] is None
    assert state["attempts"][0]["selection_sha256"] == "prior"


def test_legacy_snapshot_supplies_the_first_confirmatory_result(tmp_path):
    from ai4ts.evaluation.receipts import read_receipts

    manifest = _receipt_run(tmp_path)
    snapshot = tmp_path / ".test-attempts/0"
    snapshot.mkdir(parents=True)
    for name in TEST_ARTIFACTS:
        write_json(snapshot / name, {"result": "original"})
        write_json(tmp_path / name, {"result": "repeat"})
    selection = manifest["artifacts"]["selection.json"]
    manifest["test_access"] = [
        {
            "status": "completed",
            "started_at": f"2024-01-0{index}",
            "selection_sha256": selection,
            "artifacts": {name: file_sha256(directory / name) for name in TEST_ARTIFACTS},
        }
        for index, directory in enumerate((snapshot, tmp_path), start=1)
    ]
    manifest["active_test"] = 1
    manifest["artifacts"].update(manifest["test_access"][1]["artifacts"])
    write_json(tmp_path / "manifest.json", manifest)
    assert heldout_state(tmp_path)["confirmatory"]["directory"] == ".test-attempts/0"
    assert read_receipts(tmp_path, test=True)[1] == {"result": "original"}
    assert read_json(tmp_path / "test.json") == {"result": "repeat"}


def test_legacy_failed_ledger_does_not_discard_leftover_test_artifacts(tmp_path):
    manifest = _receipt_run(tmp_path)
    manifest["failed_test_attempts"] = [{"status": "failed", "selection_sha256": "prior", "started_at": "2024-01-01"}]
    write_json(tmp_path / "manifest.json", manifest)
    (tmp_path / "test_forecasts.csv").write_text("partial")
    state = heldout_state(tmp_path)
    assert state["used"] and not state["retry_allowed"]
    assert state["attempts"][0]["sealed_late"] is True
    assert state["confirmatory"] is None


@pytest.mark.parametrize("interruption", [1, 2, 3, 4])
def test_selection_commit_recovers_interrupted_writes(tmp_path, monkeypatch, interruption):
    from ai4ts.evaluation import receipts

    manifest = _receipt_run(tmp_path)
    original_write = receipts.write_bytes
    writes = 0

    def interrupted(path, contents):
        nonlocal writes
        writes += 1
        if writes == interruption:
            raise OSError("interrupted")
        original_write(path, contents)

    prior = manifest["artifacts"]["selection.json"]
    new = {"selected_method": "seasonal_naive"}
    selector = {"name": "external", "metric": "mae"}
    original_unlink = Path.unlink

    def interrupt_cleanup(path, *args, **kwargs):
        if interruption == 4 and path.name == ".selection-commit.json":
            raise OSError("interrupted")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="interrupted"):
        patch.setattr(receipts, "write_bytes", interrupted)
        patch.setattr(Path, "unlink", interrupt_cleanup)
        receipts.commit_selection(tmp_path, new, selector=selector, prior_sha256=prior)
    selected, _, hashes = receipts.read_receipts(tmp_path, selection=True)
    assert hashes["selection.json"] == file_sha256(tmp_path / "selection.json")
    if interruption == 1:
        assert selected == {"selected_method": "persistence"}
    else:
        assert selected == new
        assert read_json(tmp_path / "manifest.json")["selector"] == selector
        with pytest.raises(ValueError, match="changed"):
            receipts.commit_selection(tmp_path, new, selector=selector, prior_sha256=prior)


def test_selection_commit_refuses_after_test_use(tmp_path):
    from ai4ts.evaluation.receipts import commit_selection

    manifest = _receipt_run(tmp_path)
    begin_test(tmp_path, mode="first")
    (tmp_path / "test_forecasts.csv").write_text("metrics")
    with pytest.raises(ValueError, match="new run directory"):
        commit_selection(
            tmp_path,
            {"selected_method": "other"},
            selector={"name": "external"},
            prior_sha256=manifest["artifacts"]["selection.json"],
        )


@pytest.mark.parametrize(
    ("seconds", "declared", "expected"),
    [(3600, None, (24, "default", "24h")), (86400, None, (7, "default", "7d")), (86400, "30d", (30, "user", "30d"))],
)
def test_the_default_season_is_a_day_and_a_week_for_daily_data(seconds, declared, expected):
    plan = {"sampling": [{"regular_step_seconds": seconds}], "time_basis": "regular_timestamp"}
    assert tuple(seasonal_period(plan, declared).values()) == expected


def test_seasonal_period_names_observation_units_and_cadence():
    plan = {
        "sampling": [{"regular_step_seconds": 3600}],
        "time_basis": "regular_timestamp",
    }
    with pytest.raises(ValueError, match=r"plan's regular interval \(3600 seconds\)"):
        seasonal_period(plan, "90min")
    plan["time_basis"] = "observation_index"
    with pytest.raises(ValueError, match="set --seasonal_period to positive observation steps"):
        seasonal_period(plan, "90min")


@pytest.mark.parametrize(
    ("alteration", "message"),
    [
        ("persistence", "persistence.validation"),
        ("origin_row", "alignment or truth mismatch"),
        ("hash", "protocol receipt mismatch"),
        ("registry", "Unsupported registry format: 999"),
        ("registry_structure", "Invalid registry structure"),
    ],
)
def test_verify_run_rejects_altered_table(plan_and_source, tmp_path, alteration, message):
    plan, source = plan_and_source
    positions = build_positions(source, plan, "val")
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "plan.json", plan)
    write_json(run / "run.json", {"source": str(source)})
    write_json(run / "val_registry.json", positions.registry.to_dict())
    table = prediction_table(positions, positions.truth + 1)
    csv_path = run / "val_forecasts.csv"
    receipt = write_tables(csv_path, positions, {"persistence": table})
    write_json(
        run / "selection.json",
        {
            "status": "baseline_selected",
            "selected_method": "persistence",
            "baselines": [
                {
                    "method": "persistence",
                    "n_parameters": 0,
                    "validation": score(table, positions)["metrics"],
                }
            ],
            "candidates": [],
            "protocol": {
                "version": FORECAST_PROTOCOL_VERSION,
                "positions_sha256": positions.sha256,
                "seasonal_period": {"steps": 2},
            },
        },
    )
    state = {
        "task": "forecasting",
        "commands": [],
        "identity": {
            "versions": {},
            "device": "cpu",
            "seed": 1,
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(run / "plan.json"),
        },
    }
    write_manifest(run, state, None, [], receipt)
    assert verify_run(run)["status"] == "verified"

    # Reseal file hashes so each mutation reaches the protocol's semantic checks.
    if alteration == "hash":
        receipt["table_sha256"] = "0" * 64
    elif alteration.startswith("registry"):
        document = read_json(run / "val_registry.json")
        if alteration == "registry":
            document["format_version"] = 999
        else:
            document = {}
        write_json(run / "val_registry.json", document)
    else:
        with csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        rows[0][alteration] = "999"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        receipt["table_sha256"] = file_sha256(csv_path)
    write_manifest(run, state, None, [], receipt)
    with pytest.raises(ValueError, match=message) as caught:
        verify_run(run)
    if alteration.startswith("registry"):
        from ai4ts.tsa_cli_core import from_error
        from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

        assert_produced(
            from_error(caught.value, "ai4ts-cli"),
            REGISTRY,
            "ANALYSIS_RECORD_INVALID",
            "restore",
            details={
                "path": "val_registry.json",
                "field": "registry",
                "check": "format_version" if alteration == "registry" else "structure",
            },
        )


def test_prediction_csv_preserves_float64_bits(plan_and_source, tmp_path):
    plan, source = plan_and_source
    positions = build_positions(source, plan, "val")
    values = np.array(
        [
            -0.0,
            np.nextafter(0.0, 1.0),
            np.finfo(np.float64).tiny,
            np.nextafter(1.0, 0.0),
            np.nextafter(1.0, 2.0),
            np.finfo(np.float64).max,
        ]
    )
    forecasts = np.resize(values, positions.truth.shape)
    path = tmp_path / "forecasts.csv"
    receipt = write_tables(path, positions, {"model": prediction_table(positions, forecasts)})
    actual = read_tables(path, positions, ["model"], receipt=receipt)["model"].values
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual.view(np.uint64), forecasts.view(np.uint64))


def test_evaluation_csv_is_platform_independent(plan_and_source, tmp_path, monkeypatch):
    import os

    from ai4ts.evaluation import anomaly, imputation, samples
    from tests.test_anomaly_evaluation import source_for
    from tests.test_sample_evaluation import source as sample_source

    plan, source = plan_and_source
    gaps = create_ingestion_plan(
        source,
        "imputation",
        roles=plan["request"]["roles"],
        split_policy="entity_chronological",
        window_size=4,
        rows_are_time=True,
        missing_rate=0.5,
    )
    series = source_for(tmp_path, "unlabelled")
    detection = anomaly.build_plan(series)
    folder = tmp_path / "samples"
    folder.mkdir()
    labels = sample_source(folder)
    classification = samples.create_plan(labels, "classification")
    path = tmp_path / "table.csv"

    def evidence(ending):
        monkeypatch.setattr(os, "linesep", ending)
        forecast = build_positions(source, plan, "val")
        missing, _ = imputation.build_positions(source, gaps, "val")
        scores, _ = anomaly.build_positions(series, detection, "val")
        results = []
        for positions in (forecast, missing, scores):
            tables = {"baseline": prediction_table(positions, np.zeros_like(positions.truth))}
            receipt = write_tables(path, positions, tables)
            results.append((positions.sha256, receipt, path.read_bytes()))
            if positions is scores:
                anomaly.rank_csv(path, scores, tables, None)
                results.append(path.read_bytes())
        rows = samples.build_positions(labels, classification, "val")
        samples.write_tables(
            path, rows, {"baseline": samples.prediction_table(rows, np.zeros(len(rows.ids), dtype=int))}
        )
        results.append(path.read_bytes())
        return results

    assert evidence("\n") == evidence("\r\n")
