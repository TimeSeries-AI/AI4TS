"""Tests for source-bound ingestion plans and prepared windows."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols import pipeline
from ai4ts.data_protocols.ingestion import (
    content_sha256,
    create_ingestion_plan,
    render_ingestion_preview,
    validate_ingestion_plan,
    verify_prepared_plan,
)

ROLES = {"sample_id_col": "device_id", "timestamp_col": "time", "feature_cols": ["temperature"], "label_col": None}


def source_file(tmp_path, n=51, entities=("001", "NA"), freq="5min"):
    frame = pd.DataFrame(
        [
            {"device_id": sid, "time": str(t), "temperature": np.sin(i / 3) + e, "note": "unchanged"}
            for e, sid in enumerate(entities)
            for i, t in enumerate(pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC"))
        ]
    )
    path = tmp_path / "source.csv"
    frame.iloc[::-1].to_csv(path, index=False)
    return path


def plan_for(path, task="imputation", **kw):
    return create_ingestion_plan(path, task, roles=ROLES, split_policy="entity_chronological", window_size=3, **kw)


def test_roles_clarification_and_preserved_ids(tmp_path):
    path = source_file(tmp_path)
    before = path.read_bytes()
    pending = create_ingestion_plan(path, "imputation")
    assert pending["status"] == "needs_clarification"
    assert pending["source"]["candidates"]["device_id"]["role"] == "sample_id_col"
    plan = plan_for(path)
    assert plan["status"] == "ready", plan
    assert {s["sample_id"] for s in plan["sampling"]} == {"001", "NA"}
    assert not plan["unresolved"] and plan["roles"]["feature_cols"] == ["temperature"]
    assert path.read_bytes() == before
    assert "Actual artificial mask counts" in render_ingestion_preview(plan)


@pytest.mark.parametrize("header", ["x,x", "x,", ""])
def test_bad_headers(tmp_path, header):
    p = tmp_path / "source.csv"
    p.write_text(header + "\n1,2\n")
    assert create_ingestion_plan(p, "imputation")["status"] == "blocked"


@pytest.mark.parametrize(
    "task,options",
    [
        ("imputation", {}),
        ("forecasting", {"horizon": 2, "targets": ["temperature"]}),
        ("anomaly_detection", {"anomaly_rate": 0.1}),
    ],
)
def test_real_preparation_matches_manual_counts_and_source_rows(tmp_path, task, options):
    path = source_file(tmp_path)
    plan = plan_for(path, task, **options)
    assert plan["status"] == "ready", plan
    validate_ingestion_plan(plan, path)
    # Each entity: 36 train, 5 validation, 10 test rows. L=3, H=2.
    expected = [64, 2, 12] if task == "forecasting" else [24, 4, 8]
    assert [plan["preview"][r]["windows"] for r in ("train", "val", "test")] == expected
    state = scaler = None
    for role in plan["preview"]:
        data = pipeline.prepare_for_pypots(
            path,
            task=task,
            schema_mapping=ROLES,
            window_size=3,
            missing_rate=0.2,
            set_type=role,
            row_indices=plan["split"]["rows"].get(role),
            split_info=plan["split"],
            preprocessing="standard-v1",
            task_state=state,
            scaler_state=scaler,
            n_pred_steps=options.get("horizon"),
            target_features=options.get("targets"),
        )
        verify_prepared_plan(plan, role, data)
        state, scaler = data.get("task_state"), data.get("scaler_state")
        allowed = set(plan["split"]["rows"].get(role, range(102)))
        for e in data["registry"].entries:
            assert set(e.row_indices + e.target_row_indices).issubset(allowed)
            raw = pd.read_csv(path, dtype=str, keep_default_na=False)
            assert set(raw.iloc[e.row_indices]["device_id"]) == {e.original_sample_id}
        if task == "imputation":
            flat = [i for e in data["registry"].entries for i in e.row_indices]
            assert set(flat) == allowed and len(flat) == len(allowed)
    changed = copy.deepcopy(plan)
    changed["preview"]["train"]["mapping_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from plan"):
        verify_prepared_plan(changed, "train", pipeline.prepare_for_pypots(path, schema_mapping=ROLES, window_size=3))


def test_plan_is_no_fit_no_mask_no_tensor_and_bounded(tmp_path, monkeypatch):
    path = source_file(tmp_path)
    from ai4ts.data_protocols import preprocessing

    def forbidden(*a, **kw):
        pytest.fail("plan cannot prepare/fit/mask")

    for name in ("prepare_for_pypots", "_transform", "_inject_artificial_missing"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setattr(preprocessing, "fit_scaler", forbidden)
    assert plan_for(path)["status"] == "ready"
    huge = create_ingestion_plan(
        path, "imputation", roles=ROLES, split_policy="entity_chronological", window_size=10_000_001
    )
    assert huge["status"] == "blocked" and "cells" in huge["errors"][0]
    assert {p.name for p in tmp_path.iterdir()} == {"source.csv"}


def test_plan_tampering_recomputed_hash_and_relocation(tmp_path):
    path = source_file(tmp_path)
    plan = plan_for(path)
    moved = tmp_path / "moved.csv"
    moved.write_bytes(path.read_bytes())
    validate_ingestion_plan(plan, moved)
    for key in ("version", "split", "source"):
        changed = copy.deepcopy(plan)
        if key == "version":
            changed[key] = 2
        elif key == "split":
            changed[key]["rows"]["val"][0] = changed[key]["rows"]["train"][0]
        else:
            changed[key]["columns"].reverse()
        changed["sha256"] = content_sha256({k: v for k, v in changed.items() if k != "sha256"})
        with pytest.raises(ValueError):
            validate_ingestion_plan(changed, path)
    moved.write_bytes(path.read_bytes().replace(b"unchanged", b"changed", 1))
    with pytest.raises(ValueError, match="mismatch"):
        validate_ingestion_plan(plan, moved)


def test_durations_gaps_and_independent_policy(tmp_path):
    path = source_file(tmp_path, n=4000, entities=("001",))
    plan = create_ingestion_plan(
        path,
        "forecasting",
        roles=ROLES,
        split_policy="chronological",
        window_size="24h",
        horizon="2h",
        targets=["temperature"],
    )
    assert plan["status"] == "ready", plan
    assert (plan["parameters"]["window_size"], plan["parameters"]["horizon"]) == (288, 24)
    bad = create_ingestion_plan(
        path,
        "forecasting",
        roles=ROLES,
        split_policy="chronological",
        window_size="1min",
        horizon=1,
        targets=["temperature"],
    )
    assert bad["status"] == "blocked" and "exact" in bad["errors"][0]
    frame = pd.read_csv(path)
    frame = frame.drop(5)
    frame.to_csv(path, index=False)
    bad = create_ingestion_plan(
        path,
        "forecasting",
        roles=ROLES,
        split_policy="chronological",
        window_size="1h",
        horizon=1,
        targets=["temperature"],
        allow_irregular=True,
    )
    assert bad["status"] == "blocked" and "regular frequency" in bad["errors"][0]
    missing_label = plan_for(source_file(tmp_path), "classification")
    assert missing_label["status"] == "needs_clarification"
    assert missing_label["unresolved"] == ["Classification requires a confirmed sample label"]
    assert missing_label["questions"][0]["reason"] == "ROLES_UNDECLARED"
    assert missing_label["questions"][0]["target"] == "--label"
    with pytest.raises(ValueError, match="Two entities"):
        pipeline.split_source_rows(source_file(tmp_path), ROLES)


def test_short_and_bad_entity_splits(tmp_path):
    path = source_file(tmp_path, n=5)
    assert plan_for(path)["status"] == "blocked"
    path = source_file(tmp_path)
    plan = plan_for(path)
    source, _ = pipeline._read_source(path, "imputation", ROLES, False)
    for kind in ("omit", "reverse", "duplicate"):
        split = copy.deepcopy(plan["split"])
        if kind == "omit":
            split["rows"]["train"].pop()
        elif kind == "reverse":
            split["rows"]["train"][0], split["rows"]["test"][0] = split["rows"]["test"][0], split["rows"]["train"][0]
        else:
            split["rows"]["val"][0] = split["rows"]["train"][0]
        with pytest.raises(ValueError):
            pipeline.validate_source_split(source, ROLES, split, "imputation", split["rows"]["train"])
    for task in ("classification", "clustering", "representation"):
        with pytest.raises(ValueError, match="Independent"):
            pipeline.validate_source_split(source, ROLES, plan["split"], task, plan["split"]["rows"]["train"])


@pytest.mark.parametrize("task", ["classification", "clustering", "representation"])
def test_whole_sample_padding_plan_consumption_without_models(tmp_path, task):
    path = tmp_path / "samples.csv"
    pd.DataFrame(
        [{"id": str(sid), "label": str(sid % 2), "x": np.sin(t)} for sid in range(12) for t in range(8)]
    ).to_csv(path, index=False)
    roles = {"sample_id_col": "id", "timestamp_col": None, "feature_cols": ["x"], "label_col": "label"}
    plan = create_ingestion_plan(
        path, task, roles=roles, split_policy="entity", n_clusters=2 if task == "clustering" else None
    )
    assert plan["status"] == "ready", plan
    state = None
    for role in ("train", "val", "test"):
        result = pipeline.prepare_for_pypots(
            path, task=task, set_type=role, ingestion_plan=plan, preprocessing="standard-v1", task_state=state
        )
        state = result["task_state"]
        verify_prepared_plan(plan, role, result)
        ids = result["registry"].original_sample_ids
        assert len(ids) == result["X"].shape[0]
        assert result["X"].shape[1:] == (8, 1)


@pytest.mark.parametrize(
    "stride,plan_digest,preview_digest,registry_digest,registry_fingerprint",
    [
        (
            1,
            "d5e4bbe586609cbaa2b94465cb860e80074c09eeee6664d4e2f41bfeaac880f1",
            "560f448b35d6b13872bfe5165e5ab6c157a6d72bb1fec847d9c746284bc7ce9f",
            "772bc9bacb9b5b8a99125b81d1bba53ef7691f968354a61d100f575322442756",
            "8fe9681cba66d3d6a9fb6df1a4c50cda76e9a53470aa8e6ede5e89d08d8f4c14",
        ),
        (
            3,
            "59e3abfef803ab96e70c387a7053df6490eae0431d720bf769ab5b5daa4fa334",
            "8cbeb9ca7e9ab25ac77973f974ccaf31da1a11d703773d4e126d56160040dd86",
            "85720cffc17be67b085c5e094ab81789b3de341e130699bcd300b590d334d19a",
            "5cb27f9b00005d144cb86e60b370796d2d97c0e648ade06d207d637e84408852",
        ),
    ],
)
def test_split_phase_preserves_plan_preview_and_registry_bytes(
    tmp_path,
    monkeypatch,
    stride,
    plan_digest,
    preview_digest,
    registry_digest,
    registry_fingerprint,
):
    path = tmp_path / "source.csv"
    rows = "".join(f"2024-01-{i:02}T00:00:00Z,2024,{i}\n" for i in range(1, 31))
    path.write_bytes(("time,year,x\n" + rows).encode())
    options = {
        "roles": {"timestamp_col": "time", "feature_cols": ["x"]},
        "split_policy": "chronological",
        "window_size": 2,
        "horizon": 1,
        "targets": ["x"],
    }
    plan = create_ingestion_plan(path, "forecasting", window_stride=stride, **options)
    if stride == 1:
        assert create_ingestion_plan(path, "forecasting", **options) == plan
    validate_ingestion_plan(plan, path)
    assert plan["sha256"] == plan_digest
    assert hashlib.sha256(render_ingestion_preview(plan).encode()).hexdigest() == preview_digest
    assert create_ingestion_plan(path, "forecasting", window_stride=stride, window_phase="split", **options) == plan
    monkeypatch.setattr(os, "linesep", "\r\n")
    default = pipeline.prepare_for_pypots(path, task="forecasting", ingestion_plan=plan)["registry"]
    explicit = pipeline.prepare_for_pypots(
        path,
        task="forecasting",
        ingestion_plan=plan,
        window_phase="split",
    )["registry"]
    assert explicit.to_dict() == default.to_dict()
    assert hashlib.sha256(json.dumps(default.to_dict()).encode()).hexdigest() == registry_digest
    assert default.fingerprint() == registry_fingerprint


@pytest.mark.parametrize(
    "phase,val_starts,test_starts,hours",
    [("aligned", [19], [12, 36], [2, 2, 2, 2]), ("split", [0, 24], [0, 24, 48], [2, 7, 14, 2])],
)
def test_forecast_phase_preview_and_preparation(tmp_path, phase, val_starts, test_starts, hours):
    from ai4ts.data_protocols.registry import WindowRegistry

    path = source_file(tmp_path, n=314, freq="h")
    clock = pd.to_datetime(pd.read_csv(path)["time"])
    plan = plan_for(path, "forecasting", horizon=2, targets=["temperature"], window_stride=24, window_phase=phase)
    assert plan["status"] == "ready", plan
    assert plan["request"].get("window_phase", "split") == phase
    if phase == "aligned":
        assert "Window phase: aligned" in render_ingestion_preview(plan)
        with pytest.raises(ValueError, match="phase override conflict"):
            pipeline.prepare_for_pypots(path, task="forecasting", ingestion_plan=plan, window_phase="split")
    expected = (
        ("train", 0, 221, list(range(0, 217, 24))),
        ("val", 221, 31, val_starts),
        ("test", 252, 62, test_starts),
        ("full", 0, 314, list(range(0, 310, 24)) + [311]),
    )
    state = None
    for (role, offset, length, starts), hour in zip(expected, hours):
        data = pipeline.prepare_for_pypots(
            path,
            task="forecasting",
            set_type=role,
            task_state=state,
            ingestion_plan=plan,
        )
        state = data["task_state"]
        reg = WindowRegistry.from_dict(data["registry"].to_dict())
        assert reg.window_phase == phase
        assert plan["preview"][role]["windows"] == reg.n_windows == 2 * len(starts)
        reg.validate_task_binding(path, reg.prediction_binding(), state)
        for sid, base in (("001", 314), ("NA", 0)):
            rows = list(range(base + 313, base - 1, -1))
            entries = reg.get_entries_for_sample(sid)
            assert [e.start_step for e in entries] == starts
            for entry in entries:
                begin = offset + entry.start_step
                end = begin + 3
                assert entry.row_indices == rows[begin:end]
                assert entry.target_row_indices == rows[end : min(end + 2, offset + length)]
                assert entry.forecast_origin == end - 1
                assert clock[entry.row_indices[-1]].hour == (hour if entry.target_row_indices else 1)
        if phase == "aligned" and role == "val":
            reg.window_phase = "split"
            with pytest.raises(ValueError, match="differs from plan"):
                verify_prepared_plan(plan, role, dict(data, registry=reg))
            with pytest.raises(ValueError, match="coverage"):
                reg.validate_task_binding(path, reg.prediction_binding(), state)


def test_aligned_forecast_budget_uses_actual_split_offset(tmp_path, monkeypatch):
    from ai4ts.data_protocols import forecast_windows

    path = source_file(tmp_path, n=314, freq="h")
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 10)
    rows = list(range(62, 93)) + list(range(376, 407))
    options = {
        "task": "forecasting",
        "schema_mapping": ROLES,
        "window_size": 3,
        "n_pred_steps": 2,
        "target_features": ["temperature"],
        "window_stride": 24,
        "row_indices": rows,
    }
    with pytest.raises(ValueError, match="20 cells"):
        pipeline.prepare_for_pypots(path, **options)
    assert pipeline.prepare_for_pypots(path, window_phase="aligned", **options)["registry"].n_windows == 2


def test_aligned_forecast_plan_blocks_role_without_windows(tmp_path):
    plan = plan_for(
        source_file(tmp_path),
        "forecasting",
        horizon=2,
        targets=["temperature"],
        window_stride=24,
        window_phase="aligned",
    )
    assert plan["status"] == "blocked"
    assert "No aligned forecast windows in val" in plan["errors"][0]


def test_forecast_stride_preview_preparation_and_registry(tmp_path):
    from ai4ts.data_protocols.registry import WindowRegistry

    path = source_file(tmp_path)
    options = {"horizon": 2, "targets": ["temperature"]}
    plan = plan_for(path, "forecasting", window_stride=4, **options)
    assert plan["status"] == "ready", plan
    assert plan["window_policy"] == "forecast_stride_4"
    assert "forecast_stride_4" in render_ingestion_preview(plan)
    assert [facts["windows"] for facts in plan["preview"].values()] == [16, 2, 4, 26]

    state = None
    for role, count in zip(("train", "val", "test", "full"), (36, 5, 10, 51)):
        data = pipeline.prepare_for_pypots(
            path,
            task="forecasting",
            set_type=role,
            task_state=state,
            ingestion_plan=plan,
        )
        state = data["task_state"]
        reg = WindowRegistry.from_dict(data["registry"].to_dict())
        assert reg.window_stride == 4
        reg.validate_task_binding(path, reg.prediction_binding(), state)
        expected = list(range(0, count - 4, 4)) + ([count - 3] if role == "full" else [])
        for entity, base in (("001", 51), ("NA", 0)):
            rows = list(range(base + 50, base - 1, -1))
            offset = {"train": 0, "val": 36, "test": 41, "full": 0}[role]
            entries = reg.get_entries_for_sample(entity)
            assert [e.start_step for e in entries] == expected
            for entry in entries:
                begin = offset + entry.start_step
                end = begin + 3
                assert entry.row_indices == rows[begin:end]
                assert entry.target_row_indices == rows[end : min(end + 2, offset + count)]
                assert entry.forecast_origin == end - 1
        if role == "full":
            assert sum(not e.target_row_indices for e in reg.entries) == 2
        reg.entries.pop()
        with pytest.raises(ValueError, match="stride"):
            reg.validate_task_binding(path, reg.prediction_binding(), state)


@pytest.mark.parametrize("stride", [0, -1, True, 1.5])
def test_invalid_forecast_stride(tmp_path, stride):
    plan = plan_for(source_file(tmp_path), "forecasting", horizon=2, targets=["temperature"], window_stride=stride)
    assert plan["status"] == "blocked" and "positive integer" in plan["errors"][0]


def test_stride_requires_forecasting(tmp_path):
    path = source_file(tmp_path)
    for stride in (1, 2):
        assert "only supported for forecasting" in plan_for(path, window_stride=stride)["errors"][0]
    with pytest.raises(ValueError, match="forecasting"):
        pipeline.prepare_for_pypots(path, window_stride=2)


def test_forecast_budget_suggests_smallest_stride_for_all_roles(tmp_path, monkeypatch):
    from ai4ts.data_protocols import forecast_windows

    path = source_file(tmp_path)
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 130)
    options = {"horizon": 2, "targets": ["temperature"]}
    assert "480 cells" in plan_for(path, "forecasting", **options)["errors"][0]
    error = plan_for(path, "forecasting", window_stride=3, **options)["errors"][0]
    assert all(item in error for item in ("170 cells", "130 cells", "--window-stride 4", "shorter window", "fewer"))
    assert plan_for(path, "forecasting", window_stride=4, **options)["status"] == "ready"
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 19)
    error = plan_for(path, "forecasting", **options)["errors"][0]
    assert "No --window-stride" in error


def test_csv_byte_and_source_cell_errors(tmp_path, monkeypatch):
    from ai4ts.data_protocols import ingestion

    path = tmp_path / "source.csv"
    path.write_bytes(b"x,y\n1,2\n3,4\n")
    assert ingestion.MAX_CSV_BYTES == 256 * 1024**2
    with monkeypatch.context() as bounds:
        bounds.setattr(ingestion, "MAX_CSV_BYTES", 11)
        with pytest.raises(ValueError, match=r"12 bytes.*11 bytes.*columns.*per-entity"):
            ingestion.inspect_csv(path)
    monkeypatch.setattr(ingestion, "MAX_SOURCE_CELLS", 3)
    with pytest.raises(ValueError, match=r"4 cells.*3 cells.*columns.*per-entity"):
        ingestion.inspect_csv(path)
