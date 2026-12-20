"""Stationarity on grids with missing bins tests the longest complete span, by input class."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from ai4ts.analysis.gap_statistics import longest_complete_span
from ai4ts.analysis.statistical_tests import run_test

SPAN_CAVEAT = "Tested on the longest complete span of bins; the result describes that span."


def _noise(seed, n=200):
    return np.random.default_rng(seed).normal(size=n)


def _span_details(records, x, start, stop):
    expected = run_test("stationarity", x[start:stop])
    assert [record["test"] for record in records] == ["ADF", "KPSS", "ADF", "KPSS"]
    for record, complete in zip(records, expected):
        details = record["details"]
        assert record["statistic"] == complete["statistic"] and record["p_value"] == complete["p_value"]
        assert record["sample_size"] == complete["sample_size"]
        assert (details["span_start"], details["span_end_exclusive"]) == (start, stop)
        assert details["n_bins_used"] == stop - start
        assert details["n_bins_missing"] == int(np.isnan(x).sum())
        assert details["n_bins_outside_span"] == len(x) - (stop - start)
        assert details["caveats"][-1] == SPAN_CAVEAT
        assert (
            details["joint_interpretation_before_adjustment"]
            == (complete["details"]["joint_interpretation_before_adjustment"])
        )
    return records


@pytest.mark.parametrize("share", [0.05, 0.2, 0.4])
def test_scattered_missing_bins_use_the_longest_run(share):
    x = _noise(1, 600)
    x[np.random.default_rng(2).random(600) < share] = np.nan
    start, stop = longest_complete_span(x)
    if stop - start < 16:
        with pytest.raises(ValueError) as caught:
            run_test("stationarity", x)
        assert caught.value.details["available"] == stop - start
    else:
        _span_details(run_test("stationarity", x), x, start, stop)


def test_one_block_outage_uses_the_longer_side():
    x = _noise(3)
    x[80:95] = np.nan
    _span_details(run_test("stationarity", x), x, 95, 200)


@pytest.mark.parametrize(("missing", "span"), [(slice(0, 40), (40, 200)), (slice(150, 200), (0, 150))])
def test_gaps_at_the_start_and_at_the_end(missing, span):
    x = _noise(4)
    x[missing] = np.nan
    _span_details(run_test("stationarity", x), x, *span)


def test_a_tie_keeps_the_earliest_run():
    x = _noise(5, 41)
    x[20] = np.nan
    assert longest_complete_span(x) == (0, 20)
    _span_details(run_test("stationarity", x), x, 0, 20)


def test_a_span_shorter_than_sixteen_bins_is_refused_with_its_numbers():
    x = _noise(6, 60)
    x[::15] = np.nan
    with pytest.raises(ValueError) as caught:
        run_test("stationarity", x)
    assert caught.value.reason == "STATISTICAL_SUPPORT_TOO_SHORT"
    assert caught.value.details == {
        "parameter": "complete_span",
        "minimum": 16,
        "available": 14,
        "span_start": 1,
        "span_end_exclusive": 15,
    }
    assert "from bin 1 to bin 15 (14 bins)" in str(caught.value)


def test_almost_all_missing_is_refused():
    x = np.full(200, np.nan)
    x[[10, 11, 12]] = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError) as caught:
        run_test("stationarity", x)
    assert caught.value.details == {
        "parameter": "complete_span",
        "minimum": 16,
        "available": 3,
        "span_start": 10,
        "span_end_exclusive": 13,
    }
    with pytest.raises(ValueError) as caught:
        run_test("stationarity", np.full(200, np.nan))
    assert caught.value.details["available"] == 0


def test_constant_observed_values_keep_todays_refusal():
    x = np.ones(200)
    x[50] = np.nan
    with pytest.raises(ValueError) as caught:
        run_test("stationarity", x)
    assert str(caught.value) == "stationarity needs complete finite and nonconstant observations."


def test_infinity_keeps_the_complete_grid_guard():
    x = _noise(7)
    x[[3, 9]] = [np.nan, np.inf]
    with pytest.raises(ValueError, match="needs complete finite and nonconstant observations"):
        run_test("stationarity", x)
