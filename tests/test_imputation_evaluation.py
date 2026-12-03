"""Imputation holdout alignment, aggregation and compatibility checks."""

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.ingestion import create_ingestion_plan
from ai4ts.data_protocols.pipeline import prepare_for_pypots
from ai4ts.evaluation import IMPUTATION_PROTOCOL_VERSION
from ai4ts.evaluation.imputation import build_positions, prepare_training, score
from ai4ts.evaluation.tables import (
    prediction_table,
    prediction_table_from_rows,
    read_tables,
    write_tables,
)


@pytest.fixture
def source_plan(tmp_path):
    source = tmp_path / "source.csv"
    # Each feature has a training population std of 2. Natural gaps occur only outside training.
    values = np.where(np.arange(120) % 2, 4.0, 0.0)
    values[[43, 49, 103, 115]] = np.nan
    pd.DataFrame(
        {"site": ["NA"] * 60 + ["002"] * 60, "y": values, "z": values + 10}
    ).replace({"NA": "001"}).to_csv(source, index=False)
    plan = create_ingestion_plan(
        source,
        "imputation",
        roles={
            "sample_id_col": "site",
            "timestamp_col": None,
            "label_col": None,
            "feature_cols": ["y", "z"],
        },
        split_policy="entity_chronological",
        window_size=4,
        missing_rate=0.5,
    )
    assert plan["status"] == "ready", plan
    return source, plan


def test_points_reproduce_bridge_and_exclude_natural_gaps(source_plan):
    source, plan = source_plan
    train, scaler = prepare_training(source, plan)
    assert scaler["scale"] == [2.0, 2.0]
    assert np.isfinite(train.values[train.rows >= 0]).all()
    first, split = build_positions(source, plan, "val")
    again, _ = build_positions(source, plan, "val")
    changed, _ = build_positions(source, plan, "val", seed=55)
    other, _ = build_positions(source, plan, "test")
    assert first.sha256 == again.sha256
    assert first.sha256 != changed.sha256 != other.sha256
    bridge = prepare_for_pypots(
        source,
        "imputation",
        set_type="val",
        missing_rate=0.5,
        preprocessing="standard-v1",
        scaler_state=scaler,
        ingestion_plan=plan,
    )
    np.testing.assert_array_equal(first.window_mask, bridge["indicating_mask"])
    assert np.isnan(split.values[first.window_mask]).all()
    assert first.counts["natural_missing"] == 4
    assert first.counts["padding"] == 8
    assert 103 not in first.frame["time_row"].to_list()
    assert first.frame["time_row"].isin(plan["split"]["rows"]["val"]).all()


def test_blocks_are_observed_fixed_length_and_reproducible(source_plan):
    source, plan = source_plan
    first, _ = build_positions(source, plan, "test", pattern="blocks", block_length=3)
    again, _ = build_positions(source, plan, "test", pattern="blocks", block_length=3)
    assert first.sha256 == again.sha256
    for _, rows in first.frame.groupby(["entity", "feature"]):
        indices = rows["time_row"].to_numpy()
        assert 49 not in indices and 115 not in indices
        assert all(
            len(run) % 3 == 0
            for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
        )


def test_score_and_tampered_tables(source_plan, tmp_path):
    source, plan = source_plan
    positions, _ = build_positions(source, plan, "val")
    _, scaler = prepare_training(source, plan)
    errors = np.where(positions.frame["feature"] == "y", 2, 6)
    rows = positions.frame[["entity", "time_row", "feature"]].assign(
        prediction=positions.truth + errors
    )
    table = prediction_table_from_rows(positions, rows.sample(frac=1, random_state=7))
    result = score(table, positions, scaler)
    assert result == score(
        prediction_table(positions, positions.truth + errors), positions, scaler
    )
    assert [(row["mae"], row["rmse"]) for row in result["per_feature"].values()] == [
        (2, 2),
        (6, 6),
    ]
    sizes = positions.frame["feature"].value_counts()
    assert result["pooled_standardized_mae"] == (sizes["y"] + 3 * sizes["z"]) / len(
        rows
    )
    assert result["entity_aggregation"]["macro_mae"] == np.mean(
        [row["mae"] for row in result["per_entity"].values()]
    )
    with pytest.raises(ValueError, match="exactly once"):
        prediction_table_from_rows(positions, rows.assign(time_row=-1))
    path = tmp_path / "table.csv"
    receipt = write_tables(path, positions, {"method": table})
    assert receipt["version"] == IMPUTATION_PROTOCOL_VERSION
    assert (
        score(
            read_tables(path, positions, ["method"], receipt=receipt)["method"],
            positions,
            scaler,
        )
        == result
    )
    altered = pd.read_csv(path)
    altered.loc[0, "truth"] += 1
    altered.to_csv(path, index=False)
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_tables(path, positions, ["method"], receipt=receipt)
    with pytest.raises(ValueError, match="truth mismatch"):
        read_tables(path, positions, ["method"])
