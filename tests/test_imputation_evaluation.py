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
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


@pytest.fixture
def source_plan(tmp_path):
    source = tmp_path / "source.csv"
    # Each feature has a training population std of 2. Natural gaps occur only outside training.
    values = np.where(np.arange(120) % 2, 4.0, 0.0)
    values[[43, 49, 103, 115]] = np.nan
    pd.DataFrame({"site": ["NA"] * 60 + ["002"] * 60, "y": values, "z": values + 10}).replace({"NA": "001"}).to_csv(
        source, index=False
    )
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
        rows_are_time=True,
    )
    assert plan["status"] == "ready", plan
    return source, plan


def test_a_holdout_that_hides_nothing_states_its_fix(source_plan):
    with pytest.raises(ValueError, match="No scorable val") as caught:
        build_positions(*source_plan, "val", rate=1e-9)
    document = from_error(caught.value, "ai4ts-cli")
    assert_produced(document, REGISTRY, "BOOTSTRAP_OPTIONS_INVALID", "no_holdout")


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
        assert all(len(run) % 3 == 0 for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1))


def test_score_and_tampered_tables(source_plan, tmp_path):
    source, plan = source_plan
    positions, _ = build_positions(source, plan, "val")
    _, scaler = prepare_training(source, plan)
    errors = np.where(positions.frame["feature"] == "y", 2, 6)
    rows = positions.frame[["entity", "time_row", "feature"]].assign(prediction=positions.truth + errors)
    table = prediction_table_from_rows(positions, rows.sample(frac=1, random_state=7))
    result = score(table, positions, scaler)
    assert result == score(prediction_table(positions, positions.truth + errors), positions, scaler)
    assert [(row["mae"], row["rmse"]) for row in result["per_feature"].values()] == [
        (2, 2),
        (6, 6),
    ]
    sizes = positions.frame["feature"].value_counts()
    assert result["pooled_standardized_mae"] == (sizes["y"] + 3 * sizes["z"]) / len(rows)
    assert result["entity_aggregation"]["macro_mae"] == np.mean([row["mae"] for row in result["per_entity"].values()])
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


@pytest.mark.parametrize("delay", [0, 1, 2, 3, 2**100])
def test_causal_queries_mask_every_unavailable_cell(tmp_path, delay):
    from ai4ts.evaluation.imputation import build_causal_queries, check_causal_queries, prepare_imputation

    for seed in range(4):
        rng = np.random.default_rng(seed)
        source = tmp_path / "shuffled.csv"
        frame = pd.DataFrame(
            {
                "device": np.repeat(["A", "B"], 46),
                "time": np.tile(pd.date_range("2025-01-01", periods=46, freq="h", tz="UTC"), 2),
                "load": rng.normal(size=92),
                "voltage": rng.normal(size=92),
            }
        )
        frame.loc[rng.choice(len(frame), size=9, replace=False), "voltage"] = np.nan
        frame = frame.sample(frac=1, random_state=seed).reset_index(drop=True)
        frame.to_csv(source, index=False)
        window = int(rng.integers(5, 14))
        plan = create_ingestion_plan(
            source,
            "imputation",
            roles={"sample_id_col": "device", "timestamp_col": "time", "feature_cols": ["load", "voltage"]},
            split_policy="entity_chronological",
            window_size=window,
        )
        positions, _ = build_positions(source, plan, "test", context="causal", delay=delay, rate=0.65, seed=seed)
        queries = build_causal_queries(source, plan, "test", positions, window=window, delay=delay)
        held_out = set(positions.frame[["entity", "time_row", "feature"]].itertuples(index=False, name=None))
        expected_keys = list(
            dict.fromkeys(
                (entity, row) for entity, row, _ in positions.frame.iloc[:, :3].itertuples(index=False, name=None)
            )
        )
        assert list(zip(queries.entities, queries.rows[:, -1])) == expected_keys
        assert positions.counts["queries"] == len(expected_keys) <= len(positions.truth)
        assert len(prepare_imputation(source, plan, "full").features) == queries.values.shape[-1]
        assert check_causal_queries(source, plan, positions, queries)["queries"] == len(expected_keys)

        for index, (entity, target_row) in enumerate(expected_keys):
            ordered = frame[frame.device == entity].sort_values("time")
            offset = ordered.index.get_loc(target_row)
            history = ordered.iloc[max(0, offset - window + 1) : offset + 1]
            pad = window - len(history)
            np.testing.assert_array_equal(queries.rows[index], [-1] * pad + list(history.index))
            expected = np.full((window, 2), np.nan)
            for i, (row, readings) in enumerate(history.iterrows(), start=pad):
                for j, feature in enumerate(queries.features):
                    if i <= window - 1 - delay and (entity, row, feature) not in held_out:
                        expected[i, j] = readings[feature]
            np.testing.assert_allclose(queries.values[index], expected, atol=1e-12)

        predictions = np.arange(queries.values.size).reshape(queries.values.shape)
        np.testing.assert_array_equal(
            positions.from_queries(predictions),
            [
                predictions[expected_keys.index((entity, row)), -1, queries.features.index(feature)]
                for entity, row, feature in positions.frame[["entity", "time_row", "feature"]].itertuples(
                    index=False, name=None
                )
            ],
        )


def test_causal_block_queries_preserve_past_roles_and_hide_earlier_targets(source_plan):
    from ai4ts.evaluation.imputation import build_causal_queries, check_causal_queries

    source, plan = source_plan
    positions, _ = build_positions(source, plan, "test", pattern="blocks", block_length=3, context="causal")
    queries = build_causal_queries(source, plan, "test", positions, window=14, delay=0)
    for role in ("train", "val"):
        assert np.isfinite(queries.values[np.isin(queries.rows, plan["split"]["rows"][role])]).any()
    for entity, row, feature in positions.frame[["entity", "time_row", "feature"]].itertuples(index=False, name=None):
        assert np.isnan(
            queries.values[..., queries.features.index(feature)][
                (queries.entities[:, None] == entity) & (queries.rows == row)
            ]
        ).all()
    target = positions.frame[["entity", "time_row", "feature"]]
    assert any(
        row + 1 in group["time_row"].values
        for _, group in target.groupby(["entity", "feature"])
        for row in group["time_row"]
    )
    assert check_causal_queries(source, plan, positions, queries) == {
        "queries": len(queries.values),
        "cutoff": "passed",
        "held_out": "passed",
    }
    query, step, feature = positions.query_indices()
    queries.values[query[0], step, feature[0]] = positions.truth[0]
    with pytest.raises(ValueError, match="contains a held-out reading"):
        check_causal_queries(source, plan, positions, queries)


def test_context_and_delay_bind_positions_and_receipts(source_plan, tmp_path):
    from hashlib import sha256

    from ai4ts.data_protocols.preparation.scaling import state_sha256

    source, plan = source_plan
    original, _ = build_positions(source, plan, "val")
    explicit, _ = build_positions(source, plan, "val", context="retrospective", delay=0)
    causal, _ = build_positions(source, plan, "val", context="causal")
    delayed, _ = build_positions(source, plan, "val", context="causal", delay=1)
    for current, context, delay in ((original, "retrospective", 0), (causal, "causal", 0), (delayed, "causal", 1)):
        pd.testing.assert_frame_equal(
            original.frame.drop(columns=["context", "delay"]), current.frame.drop(columns=["context", "delay"])
        )
        assert (current.frame["context"] == context).all() and (current.frame["delay"] == delay).all()
        receipt = write_tables(tmp_path / "values.csv", current, {"mean": prediction_table(current, current.truth)})
        assert (receipt["version"], receipt["context"], receipt["delay"]) == (1, context, delay)
    assert len({causal.sha256, delayed.sha256, original.sha256}) == 3
    assert (
        original.settings
        == explicit.settings
        == {
            "role": "val",
            "context": "retrospective",
            "delay": 0,
            "rate": 0.5,
            "pattern": "points",
            "block_length": None,
            "seed": plan["parameters"]["seed"],
        }
    )
    digest = state_sha256({"version": 1, "plan": plan["sha256"], **original.settings})
    expected = sha256(digest.encode() + original.frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    assert original.sha256 == explicit.sha256 == expected
    path = tmp_path / "val_imputations.csv"
    receipt = write_tables(path, original, {"mean": prediction_table(original, original.truth)})
    assert receipt == {
        "version": 1,
        "context": "retrospective",
        "delay": 0,
        "positions_sha256": expected,
        "table_sha256": sha256(path.read_bytes()).hexdigest(),
    }
