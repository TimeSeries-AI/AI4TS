"""Seasonality and stationarity on an equally spaced grid with missing bins."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ai4ts.refusals import refusal

from .statistical_tests import check, evidence

STATIONARITY_SPAN_MINIMUM = 16
SEASONALITY_OBSERVED_MINIMUM = 8
SEASONALITY_PHASE_MINIMUM = 2
SEASONALITY_PAIR_MINIMUM = 8
LOWESS_ITERATIONS = 2
# Long refusal lists name their first entries and their total, so the details stay within the registry's bound.
LISTED = 64
SPAN_CAVEAT = "Tested on the longest complete span of bins; the result describes that span."
SEASONALITY_CAVEAT = (
    "With missing bins, the decomposition uses LOWESS and cycle-subseries means, which approximate robust STL; "
    "the autocorrelations use observed pairs."
)


def _nonconstant(values, family):
    if np.ptp(values) == 0:
        raise ValueError(f"{family} needs complete finite and nonconstant observations.")


def longest_complete_span(x):
    """The start and exclusive end of the longest run of observed bins; a tie keeps the earliest run."""
    best = (0, 0)
    start = None
    for position, missing in enumerate([*np.isnan(x), True]):
        if not missing and start is None:
            start = position
        elif missing and start is not None:
            if position - start > best[1] - best[0]:
                best = (start, position)
            start = None
    return best


def stationarity_span(x):
    """The longest complete span of X, refused when it is shorter than the stationarity minimum."""
    start, stop = longest_complete_span(x)
    if stop - start < STATIONARITY_SPAN_MINIMUM:
        raise refusal(
            ValueError(
                f"stationarity needs a complete span of at least {STATIONARITY_SPAN_MINIMUM} bins; "
                f"the longest runs from bin {start} to bin {stop} ({stop - start} bins)."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "parameter": "complete_span",
                "minimum": STATIONARITY_SPAN_MINIMUM,
                "available": int(stop - start),
                "span_start": int(start),
                "span_end_exclusive": int(stop),
            },
        )
    span = x[start:stop]
    _nonconstant(span, "stationarity")
    return start, stop


def describe_span(records, x, start, stop):
    """Add the tested span and its caveat to each stationarity record."""
    for record in records:
        details = record["details"]
        details.update(
            span_start=int(start),
            span_end_exclusive=int(stop),
            n_bins_used=int(stop - start),
            n_bins_missing=int(np.isnan(x).sum()),
            n_bins_outside_span=int(len(x) - (stop - start)),
        )
        details["caveats"] = [*details.get("caveats", []), SPAN_CAVEAT]
    return records


def _listed(values):
    values = [int(value) for value in values]
    return {"listed": values[:LISTED], "total": len(values)}


def seasonality_with_gaps(x, period):
    """Detrend with robust LOWESS, take cycle-subseries means, and test the detrended values with Ljung–Box.

    The autocorrelations come from observed pairs on the original grid. Degrees of freedom are PERIOD, as on the
    robust STL path.
    """
    from scipy import stats
    from statsmodels.nonparametric.smoothers_lowess import lowess
    from statsmodels.tsa.stattools import acf

    n = len(x)
    observed = ~np.isnan(x)
    positions = np.flatnonzero(observed)
    n_observed = len(positions)
    if n_observed < SEASONALITY_OBSERVED_MINIMUM:
        raise refusal(
            ValueError(f"seasonality needs at least {SEASONALITY_OBSERVED_MINIMUM} observed bins; found {n_observed}."),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "observed_bins", "minimum": SEASONALITY_OBSERVED_MINIMUM, "available": n_observed},
        )
    values = x[positions]
    _nonconstant(values, "seasonality")
    phases = positions % period
    counts = np.bincount(phases, minlength=period)
    thin = _listed(np.flatnonzero(counts < SEASONALITY_PHASE_MINIMUM))
    if thin["total"]:
        raise refusal(
            ValueError(
                f"seasonality needs at least {SEASONALITY_PHASE_MINIMUM} observations at every phase of period "
                f"{period}; {thin['total']} phase(s) have fewer, starting with {thin['listed'][:8]}."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "parameter": "observations_per_phase",
                "minimum": SEASONALITY_PHASE_MINIMUM,
                "available": int(counts.min()),
                "phases": thin["listed"],
                "phases_total": thin["total"],
            },
        )
    lags = np.arange(1, period + 1)
    pairs = np.array([np.count_nonzero(observed[:-lag] & observed[lag:]) for lag in lags])
    sparse = _listed(lags[pairs < SEASONALITY_PAIR_MINIMUM])
    if sparse["total"]:
        raise refusal(
            ValueError(
                f"seasonality needs at least {SEASONALITY_PAIR_MINIMUM} observed pairs at every lag through "
                f"{period}; {sparse['total']} lag(s) have fewer, starting with {sparse['listed'][:8]}."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "parameter": "pairs_per_lag",
                "minimum": SEASONALITY_PAIR_MINIMUM,
                "available": int(pairs.min()),
                "lags": sparse["listed"],
                "lags_total": sparse["total"],
            },
        )

    fraction = min(1.0, (1.5 * period + 1) / n)
    trend = lowess(values, positions, frac=fraction, it=LOWESS_ITERATIONS, delta=0.0, return_sorted=False)
    if not np.all(np.isfinite(trend)):
        raise ValueError("The LOWESS trend is undefined at some observed bins. Declare a coarser aggregation.")
    detrended = values - trend
    seasonal = np.bincount(phases, weights=detrended, minlength=period) / counts
    remainder = detrended - seasonal[phases]
    variance = float(np.var(detrended))
    strength = max(0.0, 1 - float(np.var(remainder)) / variance) if variance else 0.0
    statistic = p_value = None
    if variance:
        grid = np.full(n, np.nan)
        grid[positions] = detrended
        rho = acf(grid, nlags=period, missing="conservative", fft=False)[1:]
        statistic = float(n_observed * (n_observed + 2) * np.sum(rho**2 / (n_observed - lags)))
        p_value = float(stats.chi2.sf(statistic, period))
    return evidence(
        f"There is no serial dependence through lag {period} after gap-aware seasonal detrending.",
        "Gap-aware seasonal decomposition and Ljung–Box",
        n_observed,
        "statsmodels",
        statistic,
        p_value,
        effect={
            "name": "seasonal strength (gap-aware decomposition)",
            "value": strength,
            "unit": "fraction",
            "confidence_interval": None,
        },
        checks=[
            check("at least two cycles", "pass", period=period, cycles=n / period),
            check(
                "observations at every phase",
                "pass",
                minimum=SEASONALITY_PHASE_MINIMUM,
                fewest=int(counts.min()),
            ),
            check(
                "observed pairs at every lag",
                "pass",
                minimum=SEASONALITY_PAIR_MINIMUM,
                fewest=int(pairs.min()),
            ),
        ],
        n_bins_used=int(n_observed),
        n_bins_missing=int(n - n_observed),
        missing_bin_positions=np.flatnonzero(~observed).tolist(),
        pairs_per_lag=pairs.tolist(),
        lowess_fraction=fraction,
        lowess_iterations=LOWESS_ITERATIONS,
        caveats=[
            "Ljung–Box is an omnibus serial dependence test. The seasonal strength is descriptive.",
            SEASONALITY_CAVEAT,
        ],
    )
