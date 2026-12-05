from types import SimpleNamespace

import numpy as np
import pytest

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
