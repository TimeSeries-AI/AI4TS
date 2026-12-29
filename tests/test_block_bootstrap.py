from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.preparation.scaling import fit_scaler
from ai4ts.evaluation.bootstrap import block_wins, bootstrap_settings, default_block, filled_blocks
from ai4ts.evaluation.imputation_bootstrap import paired_intervals, plan_bootstrap
from ai4ts.evaluation.scoring import bootstrap_comparisons


def test_forecast_resamples_the_same_origin_blocks_for_every_entity():
    span, block, count, seed = 40, 2, 100, 2024
    times = np.tile(np.arange(span), 2)
    registry = SimpleNamespace(
        entries=[SimpleNamespace(original_sample_id=i // span, window_id=i) for i in range(len(times))]
    )
    truth = np.zeros((len(times), 1, 1))
    forecasts = {"selected": times.reshape(-1, 1, 1), "baseline": truth}
    result = bootstrap_comparisons(
        forecasts,
        "selected",
        ["baseline"],
        truth,
        np.ones_like(truth, dtype=bool),
        registry,
        count,
        block,
        seed,
        grid=(times, span),
    )
    starts = np.random.default_rng(seed).integers(0, span - block + 1, size=(count, span // block))
    expected = np.percentile((starts + 0.5).mean(axis=1), [2.5, 97.5])
    assert result["baseline"]["interval_95"] == pytest.approx(expected)
    legacy = bootstrap_comparisons(
        forecasts,
        "selected",
        ["baseline"],
        truth,
        np.ones_like(truth, dtype=bool),
        registry,
        count,
        block,
        seed,
    )
    assert np.ptp(expected) > np.ptp(legacy["baseline"]["interval_95"])


def test_block_validation_counts_complete_blocks_in_the_evaluated_span():
    from ai4ts.evaluation.bootstrap import bootstrap_settings

    assert bootstrap_settings(41, 2, 100, 2024)["block_count"] == 20
    short = bootstrap_settings(39, 2, 100, 2024)
    assert (short["scheme"], short["declared"], short["block_count"]) == (None, "shared_time_blocks", 19)
    assert short["reason"] == "The test holds 19 complete blocks of 2 positions. An interval needs at least 20."


def test_a_short_forecast_test_counts_the_blocks_won_instead_of_an_interval():
    # Two series on 11 positions: blocks of 3 start at 0, 3 and 6, and the last one keeps the rest.
    span = 11
    times = np.tile(np.arange(span), 2)
    registry = SimpleNamespace(
        entries=[SimpleNamespace(original_sample_id=i // span, window_id=i) for i in range(len(times))]
    )
    truth = np.zeros((len(times), 1, 1))
    error = np.ones(span * 2)
    error[:3] = 0  # the first series wins block 0 by more than the second one loses it
    error[span : span + 3] = 1.5
    error[[8, 9, 10, span + 8, span + 9, span + 10]] = 0  # in the last block the selected method wins its larger part
    mask = np.ones_like(truth, dtype=bool)
    mask[[3, 4, 5, span + 3, span + 4, span + 5]] = False  # no scored target in block 1
    forecasts = {"selected": error.reshape(-1, 1, 1), "baseline": np.ones_like(truth)}
    compared = bootstrap_comparisons(
        forecasts, "selected", ["baseline"], truth, mask, registry, 100, 3, 1, grid=(times, span)
    )
    assert compared == {"baseline": {"interval_95": None, "valid_replicates": 0, "blocks": 2, "blocks_won": 2}}


@pytest.mark.parametrize("observed_blocks", [19, 20])
def test_blocks_without_observed_truth_do_not_count_toward_the_interval(observed_blocks):
    span, block = 60, 2
    registry = SimpleNamespace(entries=[SimpleNamespace(original_sample_id="a", window_id=i) for i in range(span)])
    truth = np.zeros((span, 1, 1))
    forecasts = {"selected": truth, "baseline": np.arange(1, span + 1).reshape(-1, 1, 1)}
    mask = (np.arange(span) < observed_blocks * block).reshape(-1, 1, 1)
    grid = (np.arange(span), span)
    result = bootstrap_comparisons(
        forecasts, "selected", ["baseline"], truth, mask, registry, 50, block, 2024, grid=grid
    )["baseline"]
    if observed_blocks == 20:
        assert result["interval_95"][1] < 0
    else:
        assert result == {"interval_95": None, "valid_replicates": 0, "blocks": 19, "blocks_won": 19}


def test_empty_blocks_leave_a_plan_without_an_interval():
    positions = np.r_[np.arange(30), 99]
    stats = np.zeros((100, 1, 2))
    stats[positions, 0, 0] = 1
    assert filled_blocks(positions, 3) == block_wins(stats, 3)[1][0]["blocks"] == 11
    settings = bootstrap_settings(100, 3, 50, 2024, filled=11)
    assert (settings["scheme"], settings["declared"]) == (None, "shared_time_blocks")
    assert settings["reason"] == "Only 11 of the 33 blocks in the test period hold data. An interval needs at least 20."
    assert bootstrap_settings(100, 3, 50, 2024, filled=20)["scheme"] == "shared_time_blocks"


def test_imputation_default_block_rule_and_training_scaled_feature_intervals(tmp_path):
    source = tmp_path / "load.csv"
    span = 20 * 7 * 24
    pd.DataFrame({"time": pd.date_range("2024-01-01", periods=span, freq="h", tz="UTC")}).to_csv(source, index=False)
    plan = {
        "roles": {"timestamp_col": "time", "sample_id_col": None},
        "split": {"rows": {"test": list(range(span))}},
        "parameters": {"window_size": 24},
        "sampling": [{"regular_step_seconds": 3600}],
        "time_basis": "regular_timestamp",
    }
    settings, grid = plan_bootstrap(source, plan, replicates=10, block=None, seed=2024)
    # The window (24) exceeds the cube root of the span (15), and the rule records what decided it.
    assert (settings["block"], settings["block_length"], settings["block_count"]) == (None, 24, span // 24)
    assert settings["block_rule"] == {"origin": "default", "span": span, "floor": 24, "season": None}
    small = {**plan, "split": {"rows": {"test": list(range(24 * 19))}}}
    short, short_grid = plan_bootstrap(source, small, replicates=10, block=None, seed=2024)
    assert short["scheme"] is None
    assert short["reason"] == "The test holds 19 complete blocks of 24 steps. An interval needs at least 20."
    features = ("x", "y")
    scaler = fit_scaler(np.array([[0, 0], [2, 4]], dtype=float), features)
    positions = SimpleNamespace(
        features=features,
        frame=pd.DataFrame(
            {"time_row": np.repeat(np.arange(span), 2), "feature": list(features) * span, "entity": "a"}
        ),
        truth=np.zeros(span * 2),
    )
    tables = {
        "selected": SimpleNamespace(values=np.tile([2, 6], span)),
        "baseline": SimpleNamespace(values=np.zeros(span * 2)),
    }
    intervals = paired_intervals(tables, "selected", positions, scaler, settings, grid)["baseline"]
    assert intervals["per_feature"]["x"]["interval_95"] == [2, 2]
    assert intervals["per_feature"]["y"]["interval_95"] == [3, 3]
    assert intervals["macro_mae"]["interval_95"] == intervals["micro_mae"]["interval_95"] == [2.5, 2.5]
    # Below 20 blocks the same comparison counts blocks: x always loses, y wins the first of the 19.
    rows = 24 * 19 * 2
    positions.frame, positions.truth = positions.frame.iloc[:rows], positions.truth[:rows]
    selected = np.tile([2.0, 6.0], 24 * 19)
    selected[1:48:2] = 0
    tables = {"selected": SimpleNamespace(values=selected), "baseline": SimpleNamespace(values=np.ones(rows))}
    wins = paired_intervals(tables, "selected", positions, scaler, short, short_grid)["baseline"]
    none = {"interval_95": None, "valid_replicates": 0, "blocks": 19}
    assert wins["per_feature"] == {"x": {**none, "blocks_won": 0}, "y": {**none, "blocks_won": 1}}
    assert wins["macro_mae"] == wins["micro_mae"] == {**none, "blocks_won": 0}


def test_imputation_intervals_follow_the_weights_of_the_scores(monkeypatch):
    """The interval of a metric holds its point difference, also when entities and features have unequal cells."""
    span, features = 400, ("x", "y")
    # Entity a has both features at every step, b only x at every fourth step.
    rows = [(t, f, "a") for t in range(span) for f in features] + [(t, "x", "b") for t in range(0, span, 4)]
    frame = pd.DataFrame(rows, columns=["time_row", "feature", "entity"])
    positions = SimpleNamespace(features=features, entities=("a", "b"), frame=frame, truth=np.zeros(len(rows)))
    scaler = fit_scaler(np.array([[0, 0], [2, 4]], dtype=float), features)
    noise = np.random.default_rng(0).uniform(0.9, 1.1, len(rows))
    level = np.select([frame["entity"] == "b", frame["feature"] == "y"], [5.0, 4.0], 1.0)
    tables = {
        "selected": SimpleNamespace(values=level * noise),
        "baseline": SimpleNamespace(values=np.full(len(rows), 2.0)),
    }
    settings = bootstrap_settings(span, 10, 200, 2024)
    found = paired_intervals(tables, "selected", positions, scaler, settings, (pd.Series(range(span)), span))[
        "baseline"
    ]
    scores = {
        name: pd.DataFrame({"e": frame["entity"], "v": table.values / frame["feature"].map({"x": 1, "y": 2})})
        for name, table in tables.items()
    }
    macro = np.subtract(*(s.groupby("e")["v"].mean().mean() for s in scores.values()))
    micro = np.subtract(*(s["v"].mean() for s in scores.values()))
    by_feature = np.mean([np.mean(v["interval_95"]) for v in found["per_feature"].values()])
    assert found["macro_mae"]["interval_95"][0] < macro < found["macro_mae"]["interval_95"][1]
    assert found["micro_mae"]["interval_95"][0] < micro < found["micro_mae"]["interval_95"][1]
    # Entities summed one at a time, to save memory, give the same numbers.
    monkeypatch.setattr("ai4ts.evaluation.imputation_bootstrap._GROUPS_AT_ONCE", 1)
    grid = pd.Series(range(span)), span
    assert paired_intervals(tables, "selected", positions, scaler, settings, grid)["baseline"] == found
    # The three weightings differ here by far more than the intervals are wide.
    assert macro > micro + 0.5 and abs(by_feature - macro) > 0.5


def test_forecast_default_block_follows_the_horizon_span_and_season():
    from ai4ts.evaluation.scoring import forecast_block

    plan = {
        "roles": {"timestamp_col": "time"},
        "parameters": {"horizon": 24, "window_stride": 6},
        "sampling": [{"regular_step_seconds": 3600}],
        "time_basis": "regular_timestamp",
    }
    # A declared block wins and records no rule.
    assert forecast_block(plan, "2d", 400) == (8, None)
    # The horizon of 24 steps exceeds the cube root of the 2400-step span (14), and 24 steps are 4 origins.
    rule = {"origin": "default", "span": 2400, "floor": 24, "season": None, "stride": 6}
    assert forecast_block(plan, None, 400) == (4, rule)
    # A weekly season of 28 origins rounds up only while 20 blocks still fit.
    assert forecast_block(plan, None, 20 * 28, 168)[0] == 28
    assert forecast_block(plan, None, 20 * 28 - 1, 168)[0] == 4
    # Three seasons of 10 steps cover the horizon and end within the fifth origin.
    assert forecast_block(plan, None, 400, 10)[0] == 5
    # The same 36 days get the same block of 24 hours at every stride.
    for stride in (1, 2, 6, 12, 24):
        plan["parameters"]["window_stride"] = stride
        assert forecast_block(plan, None, 864 // stride)[0] * stride == 24
    unordered = {**plan, "roles": {"timestamp_col": None}, "split": {"policy": "entity"}}
    with pytest.raises(ValueError) as caught:
        forecast_block(unordered, None, 400)
    assert (caught.value.reason, caught.value.details) == ("BOOTSTRAP_BLOCK_REQUIRED", {"method": "forecast_bootstrap"})
    ordered = {**unordered, "split": {"policy": "chronological"}}
    assert forecast_block(ordered, None, 400)[0] == 1


def test_a_coarse_stride_is_named_when_a_finer_one_leaves_enough_blocks():
    length, rule = default_block(11, 24, None, 48)
    assert bootstrap_settings(11, length, 100, 1, rule=rule)["reason"] == (
        "The test holds 11 complete blocks of 48 steps. An interval needs at least 20. "
        "A stride of 24 steps would leave enough."
    )
    # The same 480 steps give 21 positions at that stride.
    assert bootstrap_settings(21, default_block(21, 24, None, 24)[0], 100, 1)["block_count"] == 21
    # A shorter span needs more data, whatever the stride.
    length, rule = default_block(5, 24, None, 48)
    assert "stride" not in bootstrap_settings(5, length, 100, 1, rule=rule)["reason"]


@pytest.mark.parametrize("ids", [("1", "2"), ("001", "002")])
def test_the_forecast_grid_reads_numeric_looking_identifiers_as_their_text(tmp_path, ids):
    """The ordering read keeps identifiers as the plan and its registry do, so the mapping digests agree."""
    from ai4ts.data_protocols import create_ingestion_plan
    from ai4ts.evaluation.bootstrap import read_time_metadata
    from ai4ts.evaluation.positions import build_positions, forecast_bootstrap_grid

    source = tmp_path / "sites.csv"
    times = pd.date_range("2024-01-01", periods=600, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    source.write_text("time,site,x\n" + "".join(f"{t},{s},{i % 11}\n" for s in ids for i, t in enumerate(times)))
    roles = {"sample_id_col": "site", "timestamp_col": "time", "feature_cols": ["x"], "label_col": None}
    plan = create_ingestion_plan(source, task="forecasting", roles=roles, window_size=6, horizon=2, targets=["x"],
                                 split_policy="entity_chronological")  # fmt: skip
    assert plan["status"] == "ready", plan["errors"]
    assert sorted(read_time_metadata(source, plan)["site"].unique()) == list(ids)
    _, span = forecast_bootstrap_grid(source, plan)
    assert span > 0
    build_positions(source, plan, "test")


def test_a_plan_clock_is_read_as_utc_instants_with_the_offsets_written(tmp_path):
    from ai4ts.data_protocols import create_ingestion_plan, plan_clock

    source = tmp_path / "sites.csv"
    times = pd.date_range("2024-01-01", periods=600, freq="h", tz="Asia/Shanghai")
    source.write_text(
        "time,site,x\n"
        + "".join(f"{t.isoformat()},{s},{i % 11}\n" for s in ("001", "002") for i, t in enumerate(times))
    )
    roles = {"sample_id_col": "site", "timestamp_col": "time", "feature_cols": ["x"], "label_col": None}
    plan = create_ingestion_plan(source, task="forecasting", roles=roles, window_size=6, horizon=2, targets=["x"],
                                 split_policy="entity_chronological")  # fmt: skip
    frame, offsets = plan_clock(source, plan)
    assert list(frame["site"].unique()) == ["001", "002"]
    assert list(frame["time"][:600]) == list(times.tz_convert("UTC"))
    assert set(offsets) == {pd.Timedelta(hours=8)}
