from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.preparation.scaling import fit_scaler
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
    with pytest.raises(ValueError, match="20 blocks"):
        bootstrap_settings(39, 2, 100, 2024)


def test_imputation_hourly_default_and_training_scaled_feature_intervals(tmp_path):
    source = tmp_path / "load.csv"
    span = 20 * 7 * 24
    pd.DataFrame({"time": pd.date_range("2024-01-01", periods=span, freq="h")}).to_csv(source, index=False)
    plan = {
        "roles": {"timestamp_col": "time", "sample_id_col": None},
        "split": {"rows": {"test": list(range(span))}},
        "sampling": [{"regular_step_seconds": 3600}],
        "time_basis": "regular_timestamp",
    }
    settings, grid = plan_bootstrap(source, plan, replicates=10, block=None, seed=2024)
    assert settings["block_length"] == 7 * 24
    assert settings["block_count"] == 20
    features = ("x", "y")
    scaler = fit_scaler(np.array([[0, 0], [2, 4]], dtype=float), features)
    positions = SimpleNamespace(
        features=features,
        frame=pd.DataFrame({"time_row": np.repeat(np.arange(span), 2), "feature": list(features) * span}),
        truth=np.zeros(span * 2),
    )
    tables = {
        "selected": SimpleNamespace(values=np.tile([2, 6], span)),
        "baseline": SimpleNamespace(values=np.zeros(span * 2)),
    }
    intervals = paired_intervals(tables, "selected", positions, scaler, settings, grid)["baseline"]
    assert intervals["per_feature"]["x"]["interval_95"] == [2, 2]
    assert intervals["per_feature"]["y"]["interval_95"] == [3, 3]
    assert intervals["macro"]["interval_95"] == [2.5, 2.5]
