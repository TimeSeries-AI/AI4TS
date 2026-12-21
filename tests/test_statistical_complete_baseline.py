"""Complete grids keep the evidence of the release before gap-aware statistics.

The fixture was captured at aad7d56. The seasonality entries were captured again when that test became an F-test of
phase effects around a spline trend, and again when it dropped unsupported trend functions and used the adjusted lag-1
autocorrelation; the stationarity and trend entries are unchanged. Library versions are masked, and floats are compared
to 10 significant digits so that platform rounding in the last bits does not count as a change. Every key, string,
integer and order must match exactly.

With AI4TS_WRITE_BASELINE set, the test rewrites the fixture and then fails, so that a rewrite is never mistaken for a
pass.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from ai4ts.analysis.statistical_tests import run_test

FIXTURE = Path(__file__).with_name("fixtures") / "statistical-complete-baseline.json"


def _ar1(seed, n, coefficient):
    return signal.lfilter([1], [1, -coefficient], np.random.default_rng(seed).normal(size=n + 100))[100:]


def _cases():
    rng = np.random.default_rng
    time = np.arange(240)
    return {
        "seasonality-sine-12": ("seasonality", np.sin(2 * np.pi * time[:120] / 12) + 0.3 * rng(1).normal(size=120), 12),
        "seasonality-noise-7": ("seasonality", rng(2).normal(size=60), 7),
        "seasonality-ar-24": ("seasonality", _ar1(3, 96, 0.6) + np.cos(2 * np.pi * time[:96] / 24), 24),
        "seasonality-short": ("seasonality", rng(4).normal(size=20), 12),
        "seasonality-constant": ("seasonality", np.ones(30), 6),
        "stationarity-noise": ("stationarity", rng(5).normal(size=200), None),
        "stationarity-walk": ("stationarity", np.cumsum(rng(6).normal(size=150)), None),
        "stationarity-trend": ("stationarity", 0.05 * time[:100] + rng(7).normal(size=100), None),
        "stationarity-short": ("stationarity", rng(8).normal(size=10), None),
        "trend-ar": ("trend", 0.02 * time[:200] + _ar1(9, 200, 0.5), None),
        "trend-noise": ("trend", rng(10).normal(size=50), None),
    }


def _normalize(value):
    if isinstance(value, float):
        return float(f"{value:.10g}")
    if isinstance(value, dict):
        return {key: ("<version>" if key == "version" else _normalize(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return value


def _outcome(family, values, period):
    try:
        return run_test(family, values, period=period)
    except ValueError as error:
        return {
            "error": type(error).__name__,
            "message": str(error),
            "reason": getattr(error, "reason", None),
            "details": getattr(error, "details", None),
        }


def test_complete_series_keep_the_released_evidence():
    actual = {name: _normalize(_outcome(*case)) for name, case in _cases().items()}
    if os.environ.get("AI4TS_WRITE_BASELINE"):
        FIXTURE.write_text(json.dumps(actual, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pytest.fail(f"AI4TS_WRITE_BASELINE is set: {FIXTURE.name} was rewritten; review the diff and rerun without it.")
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert list(actual) == list(expected)
    for name in expected:
        assert json.dumps(actual[name], ensure_ascii=False) == json.dumps(expected[name], ensure_ascii=False), name
