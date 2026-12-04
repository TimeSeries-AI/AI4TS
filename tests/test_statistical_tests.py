import json

import numpy as np
import pytest
from scipy import signal, stats

from ai4ts import __version__
from ai4ts.analysis.statistical_tests import adjust_confirmatory, run_test


def ar1(seed, n, coefficient):
    return signal.lfilter([1], [1, -coefficient], np.random.default_rng(seed).normal(size=n + 100))[100:]


def test_mann_kendall_ar1_trend_and_interval():
    time = np.arange(600)
    record = run_test("trend", 0.05 * time + ar1(17, len(time), 0.65), alpha=0.05)[0]
    assert record["details"]["variance_factor"] > 1
    assert record["p_value"] < 0.05
    assert record["effect_size"]["confidence_interval"][0] < 0.05 < record["effect_size"]["confidence_interval"][1]


def test_autocorrelation_inflates_false_positives_and_tau_agrees_with_scipy():
    raw, corrected = [], []
    for seed in range(80):
        x = ar1(seed, 600, 0.75)
        result = run_test("trend", x, alpha=0.05)[0]
        assert result["details"]["tau_b"] == pytest.approx(stats.kendalltau(np.arange(len(x)), x).statistic)
        raw.append(result["details"]["uncorrected_p_value"] < 0.05)
        corrected.append(result["p_value"] < 0.05)
    assert sum(raw) >= 15
    assert sum(corrected) <= 8


def test_mk_hand_check_with_ties():
    result = run_test("trend", [3, 1, 1, 4, 5], alpha=0.05)[0]
    assert result["details"]["score"] == 5
    assert result["details"]["iid_variance"] == pytest.approx(47 / 3)
    assert result["details"]["tau_b"] == pytest.approx(stats.kendalltau(range(5), [3, 1, 1, 4, 5]).statistic)


def test_complete_trend_keeps_baseline_json_bytes():
    # Complete-grid evidence captured at 41b79a8, with the installed version and normal tails.
    z = 4 / np.sqrt(47 / 3)
    p = 2 * stats.norm.sf(z)
    baseline = {
        "hypothesis": "There is no monotonic trend.",
        "test": "Mann–Kendall (Hamed–Rao)",
        "statistic": z,
        "p_value": p,
        "adjusted_p_value": None,
        "effect_size": {
            "name": "Sen slope",
            "value": 0.75,
            "unit": "per step",
            "confidence_interval": [-2.0, 3.0],
            "confidence_level": 0.95,
        },
        "assumption_checks": [
            {
                "check": "serial dependence in detrended ranks",
                "outcome": "checked",
                "searched_lags": [1],
                "significant_lags": [],
                "acf": [0.0],
                "threshold": stats.norm.isf(0.025) / np.sqrt(5),
            }
        ],
        "sample_size": 5,
        "library": {"name": "AI4TS", "version": __version__},
        "details": {
            "score": 5,
            "tau_b": 5 / np.sqrt(90),
            "iid_variance": 47 / 3,
            "variance_factor": 1.0,
            "uncorrected_p_value": p,
            "caveats": [
                (
                    "The normal and rank interval approximations depend on the adequacy "
                    "of the serial dependence correction."
                )
            ],
        },
    }
    result = run_test("trend", [3, 1, 1, 4, 5])
    # The FFT-based ACF of these ranks is 0 only up to platform rounding (e.g. -7.4e-18 on Linux x86).
    assert result[0]["assumption_checks"][0]["acf"] == pytest.approx([0.0], abs=1e-12)
    result[0]["assumption_checks"][0]["acf"] = [0.0]
    assert json.dumps(result).encode() == json.dumps([baseline]).encode()


def test_gappy_trend_hand_check_uses_original_bin_distances():
    x = [np.nan, 3, 1, np.nan, 1, 4, 5, np.nan]
    record = run_test("trend", x, min_bins=5, step_unit="bin")[0]
    assert record["sample_size"] == 5
    assert record["details"]["score"] == 5
    assert record["details"]["iid_variance"] == pytest.approx(47 / 3)
    # The two central slopes are (5 - 3) / 5 and (5 - 4) / 1.
    assert record["effect_size"]["value"] == pytest.approx(0.7)
    assert record["effect_size"]["unit"] == "per bin"
    assert record["details"]["n_bins_used"] == 5
    assert record["details"]["n_bins_missing"] == 3
    assert record["details"]["missing_bin_positions"] == [0, 3, 7]
    assert record["assumption_checks"][0]["outcome"] == "unavailable"
    assert record["details"]["variance_factor"] == 1


def test_gappy_trend_corrects_supported_lags_without_compressing_time():
    positions = np.arange(80)
    x = 0.05 * positions + ar1(17, len(positions), 0.9)
    x[1::2] = np.nan
    record = run_test("trend", x, min_bins=36)[0]
    serial = record["assumption_checks"][0]
    assert serial["pair_counts"][:4] == [0, 39, 0, 38]
    assert serial["acf"][0] is None
    ranked = stats.rankdata(x[::2] - record["effect_size"]["value"] * positions[::2])
    assert serial["acf"][1] == pytest.approx(np.corrcoef(ranked[:-1], ranked[1:])[0, 1])
    assert 2 in serial["significant_lags"]
    assert record["details"]["variance_factor"] > 1


def test_gappy_trend_coverage_defaults_and_declared_count():
    x = np.arange(48, dtype=float)
    x[1] = np.nan
    assert run_test("trend", x)[0]["sample_size"] == 47
    x[:13] = np.nan
    with pytest.raises(ValueError, match="at least 36 observed bins"):
        run_test("trend", x)
    assert run_test("trend", x, min_bins=35)[0]["sample_size"] == 35
    with pytest.raises(ValueError, match="at least 10 observed bins"):
        run_test("trend", [np.nan, *range(9)])
    with pytest.raises(ValueError, match="min_bins"):
        run_test("trend", x, min_bins=True)


def test_other_families_still_require_complete_observations():
    x = np.arange(48, dtype=float)
    x[1] = np.nan
    for family in ("stationarity", "seasonality", "autocorrelation", "ccf", "granger"):
        with pytest.raises(ValueError) as exc:
            run_test(family, x, response=np.arange(len(x)))
        assert str(exc.value) == f"{family} needs complete finite and nonconstant observations."


def test_trend_rejects_infinity_as_data_error():
    with pytest.raises(ValueError, match="needs complete finite and nonconstant observations"):
        run_test("trend", [np.inf, *range(12)])


def test_seasonal_trend_hand_check_complete_with_dependent_seasons():
    record = run_test("trend", [1, 10, 3, 14, 5, 18], method="seasonal_trend", period=2)[0]
    details = record["details"]
    assert details["season_scores"] == [3, 3]
    assert details["score"] == 6
    # Both seasons have variance 11/3 and identical ranks, so their covariance is also 11/3.
    assert details["variance"] == pytest.approx(44 / 3)
    z = 5 / np.sqrt(44 / 3)
    assert record["statistic"] == pytest.approx(z)
    assert record["p_value"] == pytest.approx(2 * stats.norm.sf(z))
    assert record["effect_size"]["value"] == 1.5


def test_seasonal_trend_covariance_with_ties_gaps_and_a_partial_cycle():
    values = [1, 10, 1, 14, 5, np.nan, 9, 22, 13]
    record = run_test("trend", values, method="seasonal_trend", period=2, min_bins=8)[0]
    details = record["details"]
    assert details["season_scores"] == [9, 3]
    assert details["n_bins_by_season"] == [5, 3]
    assert details["n_bins_used"] == 8
    assert details["n_bins_missing"] == 1
    assert details["missing_bin_positions"] == [5]
    # The centered doubled ranks are [-3,-3,0,2,4] and [-2,0,0,2,0].
    # Their inner product is 10 and K is 2, giving covariance 4.
    assert details["variance"] == pytest.approx(47 / 3 + 11 / 3 + 2 * 4)
    assert record["effect_size"]["value"] == 2


def test_seasonal_sen_slope_preserves_cycle_spacing():
    values = [100, 2, np.nan, 6, np.nan, np.nan, np.nan, 14, np.nan, 18]
    record = run_test("trend", values, method="seasonal_trend", period=2, min_bins=5, step_unit="bin")[0]
    assert record["details"]["season_scores"] == [0, 6]
    assert record["details"]["n_bins_by_season"] == [1, 4]
    assert record["effect_size"]["value"] == 2
    assert record["effect_size"]["unit"] == "per bin"


def test_seasonal_trend_sees_negative_change_more_clearly_than_plain_mk():
    rng = np.random.default_rng(8)
    bins = np.arange(48)
    values = 4 * np.cos(2 * np.pi * bins / 12) - 0.01 * bins + rng.normal(0, 0.02, len(bins))
    plain = run_test("trend", values)[0]
    seasonal = run_test("trend", values, method="seasonal_trend", period=12)[0]
    assert seasonal["effect_size"]["value"] < 0
    assert seasonal["statistic"] < 0
    assert seasonal["p_value"] < 0.05 < plain["p_value"]


@pytest.mark.parametrize("period", [None, 1, True, 2.5, 4])
def test_seasonal_trend_requires_a_declared_period_with_two_cycles(period):
    with pytest.raises(ValueError, match="Declare a seasonal period"):
        run_test("trend", range(6), method="seasonal_trend", period=period)


def test_seasonal_trend_requires_an_observed_pair_within_a_season():
    with pytest.raises(ValueError, match="observed pair within a season"):
        run_test("trend", [*range(5), *[np.nan] * 5], method="seasonal_trend", period=5, min_bins=5)


def test_seasonal_trend_reports_undefined_inference_when_variance_is_zero():
    record = run_test("trend", [1, 2] * 3, method="seasonal_trend", period=2)[0]
    assert record["details"]["variance"] == 0
    assert record["effect_size"]["value"] == 0
    assert record["statistic"] is None
    assert record["p_value"] is None


def test_prewhitening_recovers_planted_lag():
    driver = ar1(123, 700, 0.78)
    response = np.roll(driver, 3) + 0.4 * ar1(42, 700, 0.78)
    record = run_test("ccf", driver[3:], response[3:], max_lag=7)[0]
    assert record["effect_size"]["lag"] == 3
    assert record["effect_size"]["value"] > 0.8
    assert record["assumption_checks"][1]["outcome"] == "pass"


def test_bh_retains_unavailable_planned_tests():
    adjusted = adjust_confirmatory([0.01, 0.02, None, 0.20])
    assert adjusted == pytest.approx([0.04, 0.04, None, 4 * 0.20 / 3])


def test_fixed_seasonal_and_whiteness_lags():
    x = np.sin(2 * np.pi * np.arange(120) / 12) + 0.08 * np.random.default_rng(3).normal(size=120)
    seasonal = run_test("seasonality", x, period=12)[0]
    assert 0.95 < seasonal["effect_size"]["value"] <= 1
    assert seasonal["assumption_checks"][0]["period"] == 12
    assert run_test("autocorrelation", x, lag=12)[0]["p_value"] < 0.001


def test_stationarity_pairs_and_stationary_directional_var():
    rng = np.random.default_rng(321)
    driver = rng.normal(size=600)
    response = 0.8 * np.roll(driver, 1) + rng.normal(size=600)
    pairs = run_test("stationarity", driver)
    assert [record["test"] for record in pairs] == ["ADF", "KPSS", "ADF", "KPSS"]
    assert pairs[0]["p_value"] < 0.05 < pairs[1]["p_value"]
    record = run_test("granger", driver, response, max_lag=4)[0]
    assert record["p_value"] < 0.001
    assert record["details"]["differences"] == 0
    assert "predictive precedence, not causation" in record["details"]["caveats"][0]


def test_mk_score_against_published_kendall_worked_example():
    # SciPy 1.18.1, scipy.stats.kendalltau documentation, Examples:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html
    # The published tau-b times sqrt(8*9) gives S=-4. Sort by the first rank
    # and break its ties into time order. This adds one discordant pair.
    values = [7, 4, 0, 1, 1]
    published_score = round(-0.47140452079103173 * np.sqrt(8 * 9))
    record = run_test("trend", values)[0]
    assert record["details"]["score"] == published_score - 1
    assert record["details"]["iid_variance"] == pytest.approx(47 / 3)
