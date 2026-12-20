"""Seasonality as phase effects around a smooth trend, on an equally spaced grid with or without missing bins."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from math import ceil

import numpy as np

from ai4ts.refusals import refusal

from .statistical_tests import check, evidence

OBSERVED_MINIMUM = 8
PHASE_MINIMUM = 2
RESIDUAL_DF_MINIMUM = 10
SPLINE_DEGREE = 3
# At or above this lag-1 autocorrelation of the full model's residuals, the evidence warns that the size is inflated.
STRONG_AUTOCORRELATION = 0.5
# Long refusal lists name their first entries and their total, so the details stay within the registry's bound.
LISTED = 64
CAVEATS = [
    (
        "Tests a stable seasonal pattern (fixed phase means) around a smooth trend; "
        "seasonality that changes over time is partly left in the residual."
    ),
    "Phase 0 is the first bin of the grid.",
]


def trend_basis(n_grid, period):
    """The cubic B-spline trend basis on every grid position, clamped at the first and last bin.

    It has max(4, ceil(n_grid / (1.5 period))) functions, which sum to one, so the basis carries the intercept. The
    interior knots are equally spaced over the grid positions.
    """
    from scipy.interpolate import BSpline

    functions = max(SPLINE_DEGREE + 1, ceil(n_grid / (1.5 * period)))
    last = float(n_grid - 1)
    interior = np.linspace(0.0, last, functions - SPLINE_DEGREE + 1)[1:-1]
    knots = np.r_[[0.0] * (SPLINE_DEGREE + 1), interior, [last] * (SPLINE_DEGREE + 1)]
    return BSpline.design_matrix(np.arange(n_grid, dtype=float), knots, SPLINE_DEGREE).toarray()


def phase_dummies(n_grid, period):
    """PERIOD - 1 indicator columns for the phases 1..PERIOD-1, with phase 0 (the first bin) as the reference."""
    phases = np.arange(n_grid) % period
    return (phases[:, None] == np.arange(1, period)[None, :]).astype(float)


def _listed(values):
    values = [int(value) for value in values]
    return {"listed": values[:LISTED], "total": len(values)}


def seasonality(x, period):
    """Test whether the mean differs across the phases of PERIOD around a cubic B-spline trend.

    Both models are fitted by OLS on the observed bins at their grid positions: the trend basis alone (restricted)
    and the trend basis plus phase dummies (full). The statistic is the nested F-test.
    """
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import acf

    n = len(x)
    observed = ~np.isnan(x)
    positions = np.flatnonzero(observed)
    n_observed = len(positions)
    if n_observed < OBSERVED_MINIMUM:
        raise refusal(
            ValueError(f"seasonality needs at least {OBSERVED_MINIMUM} observed bins; found {n_observed}."),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "observed_bins", "minimum": OBSERVED_MINIMUM, "available": n_observed},
        )
    values = x[positions]
    if np.ptp(values) == 0:
        raise ValueError("seasonality needs complete finite and nonconstant observations.")
    counts = np.bincount(positions % period, minlength=period)
    thin = _listed(np.flatnonzero(counts < PHASE_MINIMUM))
    if thin["total"]:
        raise refusal(
            ValueError(
                f"seasonality needs at least {PHASE_MINIMUM} observations at every phase of period "
                f"{period}; {thin['total']} phase(s) have fewer, starting with {thin['listed'][:8]}."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "parameter": "observations_per_phase",
                "minimum": PHASE_MINIMUM,
                "available": int(counts.min()),
                "phases": thin["listed"],
                "phases_total": thin["total"],
            },
        )
    basis = trend_basis(n, period)[positions]
    design = np.hstack([basis, phase_dummies(n, period)[positions]])
    functions = basis.shape[1]
    trend_rank = int(np.linalg.matrix_rank(basis))
    if trend_rank < functions:
        raise refusal(
            ValueError(
                f"seasonality needs observations under every trend basis function; the {functions} functions have "
                f"rank {trend_rank} on the observed bins, so a gap leaves part of the trend without support."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "trend_basis_rank", "minimum": functions, "available": trend_rank},
        )
    columns = design.shape[1]
    full_rank = int(np.linalg.matrix_rank(design))
    if full_rank < columns:
        raise refusal(
            ValueError(
                f"seasonality needs the trend basis and the {period - 1} phase terms to be separable on the observed "
                f"bins; the {columns} columns have rank {full_rank}."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "design_rank", "minimum": columns, "available": full_rank},
        )
    residual_df = n_observed - full_rank
    if residual_df < RESIDUAL_DF_MINIMUM:
        raise refusal(
            ValueError(
                f"seasonality needs at least {RESIDUAL_DF_MINIMUM} residual degrees of freedom; {n_observed} observed "
                f"bins and {full_rank} model terms leave {residual_df}."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "residual_df", "minimum": RESIDUAL_DF_MINIMUM, "available": residual_df},
        )

    restricted = sm.OLS(values, basis).fit()
    full = sm.OLS(values, design).fit()
    numerator_df = full_rank - trend_rank
    total = float(np.sum((values - values.mean()) ** 2))
    statistic = p_value = None
    strength = 0.0
    # With no variation around the trend there is nothing to test, as on a constant detrended series.
    if restricted.ssr > np.finfo(float).eps * n_observed * total:
        statistic, p_value, _ = full.compare_f_test(restricted)
        strength = max(0.0, 1 - full.ssr / restricted.ssr)
    residuals = np.full(n, np.nan)
    residuals[positions] = full.resid
    pairs = int(np.count_nonzero(observed[:-1] & observed[1:]))
    lag_one = float(acf(residuals, nlags=1, missing="conservative", fft=False)[1]) if pairs else None
    if lag_one is not None and not np.isfinite(lag_one):
        lag_one = None
    caveats = list(CAVEATS)
    if lag_one is not None and lag_one >= STRONG_AUTOCORRELATION:
        caveats.append(
            f"The residuals are strongly autocorrelated (lag-1 r = {lag_one:.2f}); under such dependence the test "
            "rejects somewhat more often than its stated level."
        )
    gaps = (
        {
            "n_bins_used": int(n_observed),
            "n_bins_missing": int(n - n_observed),
            "missing_bin_positions": np.flatnonzero(~observed).tolist(),
        }
        if n_observed < n
        else {}
    )
    return evidence(
        f"The mean does not differ across the phases of period {period} around a smooth trend.",
        "Seasonal-dummy F-test with a spline trend",
        n_observed,
        "statsmodels",
        statistic,
        p_value,
        effect={
            "name": "seasonal strength (partial R² of the phase terms)",
            "value": float(strength),
            "unit": "fraction",
            "confidence_interval": None,
        },
        checks=[
            check("at least two cycles", "pass", period=period, cycles=n / period),
            check("observations at every phase", "pass", minimum=PHASE_MINIMUM, fewest=int(counts.min())),
            check("full column rank", "pass", columns=columns, rank=full_rank),
            check("residual degrees of freedom", "pass", minimum=RESIDUAL_DF_MINIMUM, available=residual_df),
            check("residual lag-1 autocorrelation", "recorded", value=lag_one, pairs=pairs),
        ],
        trend_basis_functions=int(functions),
        numerator_df=int(numerator_df),
        residual_df=int(residual_df),
        fewest_phase_observations=int(counts.min()),
        **gaps,
        caveats=caveats,
    )
