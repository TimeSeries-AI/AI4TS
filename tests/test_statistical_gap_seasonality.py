"""Seasonality on grids with missing bins, by input class, with its statistical checks."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import numpy as np
import pytest
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import acorr_ljungbox

from ai4ts.analysis.gap_statistics import seasonality_with_gaps
from ai4ts.analysis.statistical_tests import run_test

GAP_TEST = "Gap-aware seasonal decomposition and Ljung–Box"


def _seasonal(seed, n=240, period=24, amplitude=1.0):
    time = np.arange(n)
    return amplitude * np.sin(2 * np.pi * time / period) + 0.3 * np.random.default_rng(seed).normal(size=n)


def _scattered(x, share, seed):
    x = x.copy()
    x[np.random.default_rng(seed).random(len(x)) < share] = np.nan
    return x


def _refusal(x, period):
    with pytest.raises(ValueError) as caught:
        run_test("seasonality", x, period=period)
    assert caught.value.reason == "STATISTICAL_SUPPORT_TOO_SHORT"
    return caught.value.details


@pytest.mark.parametrize("share", [0.05, 0.2, 0.4])
def test_scattered_missing_bins_take_the_gap_path(share):
    x = _scattered(_seasonal(1), share, 2)
    record = run_test("seasonality", x, period=24)[0]
    details = record["details"]
    missing = np.flatnonzero(np.isnan(x)).tolist()
    assert record["test"] == GAP_TEST and record["library"]["name"] == "statsmodels"
    assert record["sample_size"] == details["n_bins_used"] == 240 - len(missing)
    assert details["n_bins_missing"] == len(missing) and details["missing_bin_positions"] == missing
    assert len(details["pairs_per_lag"]) == 24 and min(details["pairs_per_lag"]) >= 8
    assert details["lowess_fraction"] == pytest.approx(37 / 240) and details["lowess_iterations"] == 2
    assert record["effect_size"]["name"] == "seasonal strength (gap-aware decomposition)"
    assert 0.5 < record["effect_size"]["value"] <= 1
    assert record["p_value"] < 0.001
    assert any("approximate robust STL" in line for line in details["caveats"])
    assert [item["check"] for item in record["assumption_checks"]] == [
        "at least two cycles",
        "observations at every phase",
        "observed pairs at every lag",
    ]


@pytest.mark.parametrize(
    "missing",
    [slice(100, 140), slice(0, 30), slice(210, 240)],
    ids=["block-outage", "gap-at-start", "gap-at-end"],
)
def test_block_and_edge_gaps_take_the_gap_path(missing):
    x = _seasonal(3)
    x[missing] = np.nan
    record = run_test("seasonality", x, period=24)[0]
    assert record["test"] == GAP_TEST
    assert record["details"]["missing_bin_positions"] == list(range(240))[missing]
    assert record["p_value"] < 0.001


def test_the_statistic_is_ljung_box_on_the_lowess_detrended_values():
    x = _seasonal(4, n=120, period=12)
    positions = np.arange(120)
    record = seasonality_with_gaps(x, 12)
    detrended = x - lowess(x, positions, frac=19 / 120, it=2, delta=0.0, return_sorted=False)
    expected = acorr_ljungbox(detrended, lags=[12], return_df=True).iloc[0]
    assert record["statistic"] == pytest.approx(expected["lb_stat"], rel=1e-10)
    assert record["p_value"] == pytest.approx(expected["lb_pvalue"], rel=1e-8)
    phases = positions % 12
    means = np.array([detrended[phases == k].mean() for k in range(12)])
    strength = 1 - np.var(detrended - means[phases]) / np.var(detrended)
    assert record["effect_size"]["value"] == pytest.approx(strength)


def test_almost_all_missing_is_refused_with_its_numbers():
    x = np.full(240, np.nan)
    x[[3, 50, 120, 200]] = [1.0, 2.0, 3.0, 4.0]
    assert _refusal(x, 24) == {"parameter": "observed_bins", "minimum": 8, "available": 4}
    assert _refusal(np.full(240, np.nan), 24)["available"] == 0


def test_constant_observed_values_keep_todays_refusal():
    x = np.ones(240)
    x[7] = np.nan
    with pytest.raises(ValueError) as caught:
        run_test("seasonality", x, period=24)
    assert str(caught.value) == "seasonality needs complete finite and nonconstant observations."


def test_a_phase_without_two_observations_is_named():
    x = _seasonal(5)
    x[np.arange(240) % 24 == 5] = np.nan
    x[np.arange(240) % 24 == 17] = np.nan
    x[17] = 1.0
    details = _refusal(x, 24)
    assert details == {
        "parameter": "observations_per_phase",
        "minimum": 2,
        "available": 0,
        "phases": [5, 17],
        "phases_total": 2,
    }


def test_a_lag_without_eight_observed_pairs_is_named():
    x = np.sin(np.arange(17.0))
    x[8] = np.nan
    assert _refusal(x, 8) == {"parameter": "pairs_per_lag", "minimum": 8, "available": 7, "lags": [8], "lags_total": 1}


def test_two_cycles_on_the_grid_are_still_required():
    x = _scattered(_seasonal(6, n=40), 0.1, 7)
    assert _refusal(x, 24) == {"parameter": "period", "minimum": 48, "available": 40}


def test_infinity_and_other_families_keep_the_complete_grid_guard():
    x = _seasonal(8)
    x[3] = np.nan
    x[9] = np.inf
    with pytest.raises(ValueError, match="needs complete finite and nonconstant observations"):
        run_test("seasonality", x, period=24)
    x[9] = 0.0
    for family in ("autocorrelation", "ccf", "granger"):
        with pytest.raises(ValueError, match="needs complete finite and nonconstant observations"):
            run_test(family, x, response=np.arange(240.0), lag=3)


# Statistical checks on monthly data with a 12-month period over ten years. The note's thresholds are asserted. A
# check that misses its threshold with the specified method is a strict xfail that states the measured value, so a
# change in either direction is noticed.


@lru_cache
def _agreement(period=12, n=120):
    strengths, decisions = [], []
    time = np.arange(n)
    for seed in range(200):
        rng = np.random.default_rng(seed)
        amplitude = (0.5, 1.0, 2.0, 3.0)[seed % 4]
        x = amplitude * np.sin(2 * np.pi * time / period + rng.uniform(0, 2 * np.pi)) + rng.normal(size=n)
        stl = run_test("seasonality", x, period=period)[0]
        gap = seasonality_with_gaps(x, period)
        strengths.append(abs(stl["effect_size"]["value"] - gap["effect_size"]["value"]) <= 0.1)
        decisions.append((stl["p_value"] <= 0.05) == (gap["p_value"] <= 0.05))
    return float(np.mean(strengths)), float(np.mean(decisions))


@lru_cache
def _size_and_power(period=12, n=120):
    size, power = [], []
    time = np.arange(n)
    for seed in range(400):
        rng = np.random.default_rng(seed)
        noise = _scattered(rng.normal(size=n), 0.2, seed + 10_000)
        size.append(run_test("seasonality", noise, period=period)[0]["p_value"] <= 0.05)
        signal = _scattered(2 * np.sin(2 * np.pi * time / period) + rng.normal(size=n), 0.2, seed + 20_000)
        power.append(run_test("seasonality", signal, period=period)[0]["p_value"] <= 0.05)
    return float(np.mean(size)), float(np.mean(power))


def test_complete_series_agree_with_robust_stl_on_the_decision():
    assert _agreement()[1] >= 0.95


@pytest.mark.xfail(strict=True, reason="Measured 0.63: STL's subseries smoothing gives higher strengths.")
def test_complete_series_agree_with_robust_stl_on_the_strength():
    assert _agreement()[0] >= 0.95


@pytest.mark.xfail(strict=True, reason="Measured 0.11: LOWESS detrending leaves short-lag autocorrelation.")
def test_size_under_white_noise_with_scattered_gaps():
    assert 0.02 <= _size_and_power()[0] <= 0.09


def test_power_for_a_clear_seasonal_signal_with_scattered_gaps():
    assert _size_and_power()[1] >= 0.9
