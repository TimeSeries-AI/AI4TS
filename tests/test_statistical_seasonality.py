"""Seasonality as phase effects around a spline trend, on complete grids and grids with missing bins."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from math import ceil

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import signal
from scipy.interpolate import BSpline

from ai4ts.analysis import seasonality as module
from ai4ts.analysis.statistical_tests import TEST_RULES, run_test

TEST = "Seasonal-dummy F-test with a spline trend"
EFFECT = "seasonal strength (partial R² of the phase terms)"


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


def _reference(x, period):
    """The F-test built by hand from the specification, on the observed rows."""
    n = len(x)
    functions = max(4, ceil(n / (1.5 * period)))
    knots = np.r_[[0.0] * 4, np.linspace(0, n - 1, functions - 2)[1:-1], [n - 1.0] * 4]
    basis = BSpline.design_matrix(np.arange(n, dtype=float), knots, 3).toarray()
    dummies = np.eye(period)[np.arange(n) % period][:, 1:]
    rows = ~np.isnan(x)
    restricted = sm.OLS(x[rows], basis[rows]).fit()
    full = sm.OLS(x[rows], np.hstack([basis, dummies])[rows]).fit()
    f, p, q = full.compare_f_test(restricted)
    return f, p, q, 1 - full.ssr / restricted.ssr, functions, full.df_resid


def test_complete_series_evidence():
    x = _seasonal(1, n=120, period=12)
    record = run_test("seasonality", x, period=12)[0]
    details = record["details"]
    assert record["test"] == TEST and record["library"]["name"] == "statsmodels"
    assert record["hypothesis"] == "The mean does not differ across the phases of period 12 around a smooth trend."
    assert record["sample_size"] == 120
    assert record["effect_size"]["name"] == EFFECT and record["effect_size"]["unit"] == "fraction"
    assert set(details) == {
        "trend_basis_functions",
        "trend_basis_dropped",
        "trend_basis_kept",
        "numerator_df",
        "residual_df",
        "fewest_phase_observations",
        "caveats",
    }
    assert details["trend_basis_functions"] == details["trend_basis_kept"] == 7 and details["numerator_df"] == 11
    assert details["trend_basis_dropped"] == 0
    assert details["residual_df"] == 120 - 18 and details["fewest_phase_observations"] == 10
    assert details["caveats"] == module.CAVEATS
    assert [item["check"] for item in record["assumption_checks"]] == [
        "at least two cycles",
        "observations at every phase",
        "full column rank",
        "residual degrees of freedom",
        "residual lag-1 autocorrelation",
    ]
    assert record["assumption_checks"][-1]["outcome"] == "recorded"
    assert record["assumption_checks"][-1]["pairs"] == 119
    assert record["p_value"] < 1e-10


@pytest.mark.parametrize("share", [0.05, 0.2, 0.4])
def test_scattered_missing_bins_use_the_observed_rows(share):
    x = _scattered(_seasonal(2), share, 3)
    record = run_test("seasonality", x, period=24)[0]
    details = record["details"]
    missing = np.flatnonzero(np.isnan(x)).tolist()
    assert record["test"] == TEST
    assert record["sample_size"] == details["n_bins_used"] == 240 - len(missing)
    assert details["n_bins_missing"] == len(missing) and details["missing_bin_positions"] == missing
    pairs = int(np.count_nonzero(~np.isnan(x[:-1]) & ~np.isnan(x[1:])))
    assert record["assumption_checks"][-1]["pairs"] == pairs
    assert record["p_value"] < 1e-10


@pytest.mark.parametrize("missing", [slice(100, 140), slice(0, 30), slice(210, 240)], ids=["block", "start", "end"])
def test_block_and_edge_gaps(missing):
    x = _seasonal(4)
    x[missing] = np.nan
    record = run_test("seasonality", x, period=24)[0]
    assert record["details"]["missing_bin_positions"] == list(range(240))[missing]
    assert record["p_value"] < 1e-10


@pytest.mark.parametrize("period", [4, 12, 24])
@pytest.mark.parametrize("edge", ["leading", "trailing"])
def test_three_missing_cycles_at_an_edge_drop_the_unsupported_trend_functions(period, edge):
    # On ten cycles, three missing cycles at one edge cover the first or last trend function entirely.
    n = 10 * period
    x = _seasonal(11, n=n, period=period)
    if edge == "leading":
        x[: 3 * period] = np.nan
    else:
        x[-3 * period :] = np.nan
    record = run_test("seasonality", x, period=period)[0]
    details = record["details"]
    functions = max(4, ceil(n / (1.5 * period)))
    assert details["trend_basis_functions"] == functions
    assert details["trend_basis_dropped"] >= 1
    assert details["trend_basis_kept"] == functions - details["trend_basis_dropped"]
    supported = module.trend_basis(n, period)[~np.isnan(x)].any(axis=0)
    assert details["trend_basis_kept"] == int(supported.sum())
    assert details["residual_df"] == 7 * period - details["trend_basis_kept"] - (period - 1)
    assert record["p_value"] < 1e-6


def test_an_outage_longer_than_a_knot_interval_is_tested_on_the_supported_trend():
    x = np.sin(2 * np.pi * np.arange(240) / 12) + np.random.default_rng(1).normal(size=240)
    # 14 functions on 240 bins put the interior knots about 24 bins apart; this outage covers four intervals.
    x[60:156] = np.nan
    record = run_test("seasonality", x, period=12)[0]
    details = record["details"]
    assert details["trend_basis_functions"] == 14 and details["trend_basis_dropped"] == 1
    assert details["trend_basis_kept"] == 13
    assert record["p_value"] < 1e-6


@pytest.mark.parametrize("share", [0.0, 0.2])
def test_the_statistic_is_the_nested_f_test_of_the_specification(share):
    x = _scattered(_seasonal(5, n=168, period=24, amplitude=0.3), share, 6)
    x += 0.01 * np.arange(168)
    record = run_test("seasonality", x, period=24)[0]
    f, p, q, strength, functions, df = _reference(x, 24)
    assert record["statistic"] == pytest.approx(f, rel=1e-9)
    assert record["p_value"] == pytest.approx(p, rel=1e-6, abs=1e-300)
    assert record["effect_size"]["value"] == pytest.approx(strength, rel=1e-9)
    assert record["details"]["numerator_df"] == q == 23
    assert record["details"]["trend_basis_functions"] == functions == 5
    assert record["details"]["residual_df"] == df


def test_the_trend_basis_depends_on_the_grid_and_not_on_the_missing_bins():
    basis = module.trend_basis(120, 12)
    assert basis.shape == (120, 7)
    assert np.allclose(basis.sum(axis=1), 1)
    assert basis[0, 0] == basis[-1, -1] == 1
    assert module.trend_basis(20, 12).shape == (20, 4)


def test_strongly_autocorrelated_residuals_add_a_caveat_with_their_value():
    noise = np.random.default_rng(0).normal(size=340)
    x = signal.lfilter([1], [1, -0.8], noise)[100:]
    record = run_test("seasonality", x, period=24)[0]
    lag_one = record["assumption_checks"][-1]
    assert lag_one["outcome"] == "recorded" and lag_one["value"] >= module.STRONG_AUTOCORRELATION
    warning = (
        f"The residuals are strongly autocorrelated (lag-1 r = {lag_one['value']:.2f}); under such dependence the "
        "test rejects somewhat more often than its stated level."
    )
    assert record["details"]["caveats"] == [*module.CAVEATS, warning]


def test_strong_autocorrelation_with_scattered_gaps_still_adds_the_caveat():
    # Lag 1 is the mean product over observed adjacent pairs, so 30% missing bins do not shrink it.
    noise = np.random.default_rng(0).normal(size=340)
    x = _scattered(signal.lfilter([1], [1, -0.8], noise)[100:], 0.3, 1)
    record = run_test("seasonality", x, period=24)[0]
    lag_one = record["assumption_checks"][-1]["value"]
    assert lag_one >= module.STRONG_AUTOCORRELATION
    assert record["details"]["caveats"][-1].startswith(
        f"The residuals are strongly autocorrelated (lag-1 r = {lag_one:.2f})"
    )


def test_values_that_are_exactly_a_spline_trend_leave_nothing_to_test():
    x = module.trend_basis(96, 12) @ np.random.default_rng(0).normal(size=6)
    x[[5, 40, 41, 70]] = np.nan
    record = run_test("seasonality", x, period=12)[0]
    assert record["statistic"] is None and record["p_value"] is None
    assert record["effect_size"]["value"] == 0
    assert record["assumption_checks"][-1]["value"] is None
    assert record["details"]["caveats"] == [*module.CAVEATS, module.NO_VARIATION]
    assert module.NO_VARIATION == "No variation around the trend; nothing to test."


def test_white_noise_residuals_add_no_caveat():
    record = run_test("seasonality", np.random.default_rng(1).normal(size=240), period=24)[0]
    assert record["assumption_checks"][-1]["value"] < module.STRONG_AUTOCORRELATION
    assert record["details"]["caveats"] == module.CAVEATS


def test_no_adjacent_observed_pairs_leave_the_value_null_and_add_no_caveat():
    x = np.sin(2 * np.pi * np.arange(140) / 7) + np.random.default_rng(2).normal(size=140)
    x[1::2] = np.nan
    record = run_test("seasonality", x, period=7)[0]
    assert record["assumption_checks"][-1] == {
        "check": "residual lag-1 autocorrelation",
        "outcome": "recorded",
        "value": None,
        "pairs": 0,
    }
    assert record["details"]["caveats"] == module.CAVEATS


def test_the_rule_states_one_method():
    rule = TEST_RULES["seasonality"]
    assert "B-spline" in rule and "phase dummies" in rule
    assert "gap" not in rule.lower() and "Ljung" not in rule and "STL" not in rule
    assert "no observed bin are dropped" in rule and "no variation around the trend" in rule
    assert "observed adjacent pairs" in rule


def test_almost_all_missing_is_refused_with_its_numbers():
    x = np.full(240, np.nan)
    x[[3, 50, 120, 200]] = [1.0, 2.0, 3.0, 4.0]
    assert _refusal(x, 24) == {"parameter": "observed_bins", "minimum": 8, "available": 4}


def test_constant_values_are_refused_with_their_count_and_value():
    for x, observed in ((np.ones(240), 240), (np.r_[np.ones(200), [np.nan] * 40], 200)):
        with pytest.raises(ValueError) as caught:
            run_test("seasonality", x, period=24)
        assert str(caught.value) == (
            f"seasonality needs nonconstant observed values; all {observed} observed bins equal 1."
        )


def test_two_cycles_on_the_grid_are_required():
    x = _scattered(_seasonal(6, n=40), 0.1, 7)
    assert _refusal(x, 24) == {"parameter": "period", "minimum": 48, "available": 40}


def test_a_phase_without_two_observations_is_named():
    x = _seasonal(7)
    x[np.arange(240) % 24 == 5] = np.nan
    x[np.arange(240) % 24 == 17] = np.nan
    x[17] = 1.0
    assert _refusal(x, 24) == {
        "parameter": "observations_per_phase",
        "minimum": 2,
        "available": 0,
        "phases": [5, 17],
        "phases_total": 2,
    }


def test_trend_functions_that_cannot_be_separated_are_refused(monkeypatch):
    # Dropping unsupported functions leaves a full-rank basis on every gap tried; this guard is kept for the rest.
    original = module.trend_basis
    monkeypatch.setattr(module, "trend_basis", lambda n, period: np.hstack([original(n, period)] * 2))
    assert _refusal(_seasonal(8, n=120, period=12), 12) == {
        "parameter": "trend_basis_rank",
        "minimum": 14,
        "available": 7,
    }


def test_phase_terms_that_the_trend_absorbs_are_refused(monkeypatch):
    # The design rank check guards against phase columns that the trend basis spans on the observed rows.
    monkeypatch.setattr(module, "phase_dummies", lambda n, period: module.trend_basis(n, period)[:, : period - 1])
    assert _refusal(_seasonal(8, n=120, period=4), 4) == {"parameter": "design_rank", "minimum": 23, "available": 20}


def test_too_few_residual_degrees_of_freedom_are_refused():
    x = np.random.default_rng(3).normal(size=16)
    assert _refusal(x, 8) == {"parameter": "residual_df", "minimum": 10, "available": 5}


def test_infinity_is_refused_with_its_count_and_positions():
    x = _seasonal(9)
    x[3] = np.nan
    x[[9, 30, 31, 40, 50, 60]] = [np.inf, -np.inf, np.inf, np.inf, np.inf, np.inf]
    with pytest.raises(ValueError) as caught:
        run_test("seasonality", x, period=24)
    assert (
        str(caught.value)
        == "seasonality needs finite values; 6 bins are infinite, at positions 9, 30, 31, 40, 50 and 1 more."
    )


# Size and power with 20% scattered gaps, seeded, a few seconds. Refused series are not counted.


@lru_cache
def _rejections(period, n, amplitude, series):
    rejected = []
    time = np.arange(n)
    for seed in range(series):
        rng = np.random.default_rng([period, n, seed])
        x = amplitude * np.sin(2 * np.pi * time / period) + rng.normal(size=n)
        try:
            record = run_test("seasonality", _scattered(x, 0.2, seed), period=period)[0]
        except ValueError as error:
            # With seven cycles, a phase occasionally keeps fewer than two observations; that series is refused.
            assert error.reason == "STATISTICAL_SUPPORT_TOO_SHORT"
            continue
        rejected.append(record["p_value"] <= 0.05)
    assert len(rejected) >= 0.95 * series
    return float(np.mean(rejected))


@pytest.mark.parametrize(("period", "n"), [(12, 120), (24, 168)])
def test_size_under_white_noise_with_scattered_gaps(period, n):
    assert 0.02 <= _rejections(period, n, 0.0, 300) <= 0.09


@pytest.mark.parametrize(("period", "n"), [(12, 120), (24, 168)])
def test_power_at_one_noise_sd_with_scattered_gaps(period, n):
    assert _rejections(period, n, 1.0, 100) >= 0.9
