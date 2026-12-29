"""Prespecified statistical tests on an equally spaced grid."""

import warnings
from importlib.metadata import version
from math import ceil

import numpy as np

from ai4ts import __version__
from ai4ts.refusals import refusal

# The rules are included in the confirmed plan, before any statistics are calculated.
TEST_RULES = {
    "stationarity": (
        "ADF (AIC, max lag min(12, n//4-1)) and KPSS (auto lags), with intercept and linear trend pairs. "
        "With gaps, test the longest run of consecutive observed bins (the earliest on a tie), "
        "which must hold at least 16 bins, and report that span. "
        "A span shorter than 100 bins adds a caveat that ADF then rejects more often than its stated level."
    ),
    "trend": (
        "Two-sided Mann–Kendall with tie and continuity corrections. Hamed–Rao weights on significant "
        "detrended rank ACF through min(20, n//4), using pointwise 95% bounds and no variance deflation. "
        "Sen slope with an approximate interval based on the same corrected variance. "
        "With gaps, use observed grid positions and estimate lag correlations only from supported observed pairs. "
        "The seasonal_trend method uses a declared period, within-season scores and slopes, "
        "and the Hirsch–Slack covariance across seasons."
    ),
    "seasonality": (
        "OLS F-test of period - 1 phase dummies (phase = grid position mod period; phase 0 is the first bin) added "
        "to a cubic B-spline trend with max(4, ceil(bins / (1.5 period))) basis functions, clamped at the first and "
        "last bin with equally spaced interior knots, both models fitted on the observed bins at their grid "
        "positions. Require at least 8 observed bins, two cycles on the grid, 2 observations at every phase, "
        "full column rank and at least 10 residual degrees of freedom. "
        "Basis functions with no observed bin are dropped before both fits. "
        "Seasonal strength is 1 - RSS(full) / RSS(trend), at least zero. "
        "With no variation around the trend, the statistic and p-value are null and a caveat says so. "
        "When the lag-1 autocorrelation of the full model's residuals, from observed adjacent pairs, is at least 0.5, "
        "a caveat warns that the test "
        "rejects somewhat more often than its stated level."
    ),
    "autocorrelation": "Ljung–Box omnibus test through the stated lag.",
    "ccf": (
        "Fit ARIMA(1,0,0) on the input and apply its AR filter to both series. Pick the largest absolute "
        "Pearson CCF over the stated symmetric lag range. Check residual dependence and use a Bonferroni "
        "correction over the lag search when the residual diagnostics pass."
    ),
    "granger": (
        "Require joint ADF/KPSS level stationarity for both series at the stated alpha. If needed, "
        "difference both series once and repeat the checks. Select bivariate VAR lag by AIC within the "
        "stated maximum, including zero. Use the directional F-test and check VAR stability and whiteness."
    ),
}
# The families that accept missing bins in run_test; the others require complete grids.
GAP_FAMILIES = ("seasonality", "stationarity")
INFINITE_LISTED = 5


def check(name, outcome, **details):
    """Build an assumption check with its outcome and supporting details."""
    return {"check": name, "outcome": outcome, **details}


def evidence(
    hypothesis,
    test,
    n,
    library,
    statistic=None,
    p_value=None,
    *,
    effect=None,
    checks=(),
    **details,
):
    """Build a JSON-ready statistical evidence record."""
    if any(value is not None and not np.isfinite(value) for value in (statistic, p_value)):
        raise ValueError("The test did not produce finite statistics.")
    library_version = __version__ if library == "AI4TS" else version(library)
    return {
        "hypothesis": hypothesis,
        "test": test,
        "statistic": None if statistic is None else float(statistic),
        "p_value": None if p_value is None else float(p_value),
        "adjusted_p_value": None,
        "effect_size": effect,
        "assumption_checks": list(checks),
        "sample_size": int(n),
        "library": {"name": library, "version": library_version},
        "details": details,
    }


def _stationarity(x, trend):
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss

    maxlag = min(12, len(x) // 4 - 1)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", InterpolationWarning)
        adf = adfuller(x, regression=trend, maxlag=maxlag, autolag="AIC")
        kp = kpss(x, regression=trend, nlags="auto")
    deterministic = "intercept" if trend == "c" else "intercept and linear trend"
    return [
        evidence(
            "The series has a unit root.",
            "ADF",
            adf[3],
            "statsmodels",
            adf[0],
            adf[1],
            checks=[
                check(
                    "lag selection",
                    "recorded",
                    rule="AIC",
                    maximum=maxlag,
                    selected=int(adf[2]),
                )
            ],
            deterministic_terms=deterministic,
        ),
        evidence(
            "The series is stationary around the stated deterministic terms.",
            "KPSS",
            len(x),
            "statsmodels",
            kp[0],
            kp[1],
            checks=[check("lag selection", "recorded", rule="automatic", selected=int(kp[2]))],
            deterministic_terms=deterministic,
            warnings=[str(item.message) for item in captured],
        ),
    ]


def stationarity_interpretation(p_values, alpha):
    """Interpret ordered level ADF/KPSS and trend ADF/KPSS p-values jointly."""
    if any(p is None for p in p_values):
        return "inconclusive"
    adf, kpss, trend_adf, trend_kpss = (p <= alpha for p in p_values)
    if adf and not kpss:
        return "both tests support level stationarity"
    if trend_adf and not trend_kpss:
        return "evidence consistent with trend stationarity"
    if not adf and kpss and not trend_adf and trend_kpss:
        return "evidence consistent with difference stationarity"
    return "inconclusive"


def _gappy_rank_acf(ranks, positions, lags):
    grid = np.full(positions[-1] + 1, np.nan)
    grid[positions] = ranks
    rho = np.full(len(lags), np.nan)
    counts = np.zeros(len(lags), dtype=int)
    for i, lag in enumerate(lags):
        left, right = grid[:-lag], grid[lag:]
        paired = ~np.isnan(left) & ~np.isnan(right)
        counts[i] = paired.sum()
        if counts[i] >= 10:
            left, right = left[paired], right[paired]
            if np.ptp(left) and np.ptp(right):
                rho[i] = np.corrcoef(left, right)[0, 1]
    return rho, counts


def _trend(x, alpha, step_unit, positions=None):
    from scipy import stats
    from statsmodels.tsa.stattools import acf

    n = len(x)
    time = np.arange(n) if positions is None else positions
    # Reuse the pairwise differences for both the sign score and Sen's slope.
    slopes = np.empty(n * (n - 1) // 2)
    offset = 0
    score = 0
    for i in range(n - 1):
        differences = x[i + 1 :] - x[i]
        score += np.count_nonzero(differences > 0) - np.count_nonzero(differences < 0)
        slopes[offset : offset + len(differences)] = differences / (time[i + 1 :] - time[i])
        offset += len(differences)
    slope = float(np.median(slopes))
    ranks = stats.rankdata(x - slope * time)
    ties = np.unique(x, return_counts=True)[1].astype(float)
    iid_variance = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    lags = np.arange(1, min(20, n // 4) + 1)
    lag_details = {}
    if positions is None:
        rho = acf(ranks, nlags=len(lags), fft=True)[1:] if np.ptp(ranks) else np.zeros(len(lags))
        threshold = stats.norm.isf(0.025) / np.sqrt(n)
        support = n - lags
        reported_threshold = float(threshold)
        reported_acf = rho.tolist()
    else:
        rho, support = _gappy_rank_acf(ranks, positions, lags)
        threshold = stats.norm.isf(0.025) / np.sqrt(np.maximum(1, support))
        reported_threshold = [float(bound) if valid else None for bound, valid in zip(threshold, np.isfinite(rho))]
        reported_acf = [float(value) if np.isfinite(value) else None for value in rho]
        lag_details = {"pair_counts": support.tolist()}
    significant = np.abs(rho) > threshold
    weights = support * (support - 1) * (support - 2)
    factor = max(
        1.0,
        float(1 + 2 * (weights[significant] @ rho[significant]) / (n * (n - 1) * (n - 2))),
    )
    variance = iid_variance * factor
    centered = score - np.sign(score)
    z = centered / np.sqrt(variance)
    width = stats.norm.isf(alpha / 2) * np.sqrt(variance)
    lo = max(0, round((len(slopes) - width) / 2) - 1)
    hi = min(len(slopes) - 1, round((len(slopes) + width) / 2))
    slopes.partition((lo, hi))
    tau = score / np.sqrt(len(slopes) * (len(slopes) - np.sum(ties * (ties - 1) / 2)))
    outcome = "adjusted" if factor > 1 else "checked"
    caveats = [
        "The normal and rank interval approximations depend on the adequacy of the serial dependence correction."
    ]
    if positions is not None:
        if np.any(np.isfinite(rho)):
            caveats.append("The Hamed–Rao adjustment uses an observed-pair approximation on the original grid.")
        else:
            outcome = "unavailable"
            caveats.append("No supported lag had a defined rank correlation. Inference uses the uncorrected variance.")
    return evidence(
        "There is no monotonic trend.",
        "Mann–Kendall (Hamed–Rao)",
        n,
        "AI4TS",
        z,
        2 * stats.norm.sf(abs(z)),
        effect={
            "name": "Sen slope",
            "value": slope,
            "unit": f"per {step_unit}",
            "confidence_interval": [float(slopes[lo]), float(slopes[hi])],
            "confidence_level": 1 - alpha,
        },
        checks=[
            check(
                "serial dependence in detrended ranks",
                outcome,
                searched_lags=lags.tolist(),
                significant_lags=lags[significant].tolist(),
                acf=reported_acf,
                threshold=reported_threshold,
                **lag_details,
            )
        ],
        score=int(score),
        tau_b=float(tau),
        iid_variance=float(iid_variance),
        variance_factor=factor,
        uncorrected_p_value=float(2 * stats.norm.sf(abs(centered) / np.sqrt(iid_variance))),
        caveats=caveats,
    )


def _parameter_details(parameter, value, check, **bounds):
    details = {"parameter": parameter, "check": check, **bounds}
    if type(value) in (int, float) and abs(value) <= 2**53 and np.isfinite(value):
        details["actual"] = value
    else:
        details["actual_type"] = type(value).__name__
    return details


def _trend_bins(x, min_bins):
    if np.isinf(x).any():
        raise ValueError("trend needs complete finite and nonconstant observations.")
    if min_bins is not None and (type(min_bins) is not int or min_bins < 5):
        raise refusal(
            ValueError("Trend min_bins must be an integer of at least 5."),
            "STATISTICAL_PARAMETER_INVALID",
            variant="recover",
            details=_parameter_details(
                "min_bins", min_bins, "type" if type(min_bins) is not int else "range", minimum=5
            ),
        )
    missing = np.isnan(x)
    n_used = len(x) - np.count_nonzero(missing)
    required = min_bins if min_bins is not None else (max(10, ceil(0.75 * len(x))) if missing.any() else 5)
    if n_used < required:
        raise refusal(
            ValueError(f"trend needs at least {required} observed bins; found {n_used}."),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "min_bins", "minimum": int(required), "available": int(n_used)},
        )
    return missing


def _seasonal_trend(x, period, step_unit):
    from scipy import stats

    seasons = np.pad(x, (0, -len(x) % period), constant_values=np.nan).reshape(-1, period)
    counts = (~np.isnan(seasons)).sum(axis=0)
    ranks = stats.rankdata(seasons, axis=0, nan_policy="omit")
    centered_ranks = np.nan_to_num(2 * ranks - (counts + 1))
    rank_totals = centered_ranks.sum(axis=1)
    # Sum the Hirsch–Slack covariance entries via squared row totals of ranks and pair signs.
    variance_numerator = rank_totals @ rank_totals
    season_scores = np.zeros(period, dtype=int)
    slopes = []
    for i in range(len(seasons) - 1):
        differences = seasons[i + 1 :] - seasons[i]
        signs = np.nan_to_num(np.sign(differences))
        season_scores += signs.sum(axis=0, dtype=int)
        pair_totals = signs.sum(axis=1)
        variance_numerator += pair_totals @ pair_totals
        distances = period * np.arange(1, len(differences) + 1)
        pair_slopes = differences / distances[:, None]
        slopes.append(pair_slopes[~np.isnan(pair_slopes)])
    slopes = np.concatenate(slopes)
    if not len(slopes):
        raise ValueError("Seasonal trend needs at least one observed pair within a season.")

    score = int(season_scores.sum())
    variance = float(variance_numerator / 3)
    z = (score - np.sign(score)) / np.sqrt(variance) if variance > 0 else None
    return evidence(
        "There is no monotonic trend within seasons.",
        "Seasonal Mann–Kendall (Hirsch–Slack)",
        counts.sum(),
        "AI4TS",
        z,
        None if z is None else 2 * stats.norm.sf(abs(z)),
        effect={"name": "Seasonal Sen slope", "value": float(np.median(slopes)), "unit": f"per {step_unit}"},
        checks=[check("Hirsch–Slack covariance", "estimated" if variance > 0 else "unavailable")],
        period=period,
        score=score,
        season_scores=season_scores.tolist(),
        variance=variance,
        n_bins_by_season=counts.tolist(),
        caveats=["The normal approximation can be inaccurate with few cycles or strong dependence across cycles."],
    )


def _ljung_box(x, lag):
    from statsmodels.stats.diagnostic import acorr_ljungbox

    row = acorr_ljungbox(x, lags=[lag], return_df=True).iloc[0]
    return float(row["lb_stat"]), float(row["lb_pvalue"])


def _ccf(x, y, max_lag, alpha, step_unit):
    from scipy.stats import pearsonr
    from statsmodels.tsa.arima.model import ARIMA

    result = ARIMA((x - x.mean()) / x.std(), order=(1, 0, 0), trend="n").fit()
    coefficient = float(result.arparams[0])
    x, y = (z[1:] - coefficient * z[:-1] for z in (x, y))
    peaks = []
    for lag in range(-max_lag, max_lag + 1):
        left, right = (x[:-lag], y[lag:]) if lag > 0 else (x[-lag:], y[:lag]) if lag < 0 else (x, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlation, p = pearsonr(left, right)
        if np.isfinite(correlation):
            peaks.append((lag, len(left), correlation, p))
    if not peaks:
        raise ValueError("The filtered series have no defined Pearson correlations.")
    lag, n, ccf, p = max(peaks, key=lambda peak: (abs(peak[2]), -abs(peak[0]), -peak[0]))
    whiteness_lag = min(12, len(x) // 4)
    whiteness = [_ljung_box(z, whiteness_lag)[1] for z in (x, y)]
    converged = bool(result.mle_retvals["converged"])
    passed = converged and all(p_value > alpha for p_value in whiteness)
    return evidence(
        "There is no cross-correlation over the stated lags.",
        "Prewhitened CCF",
        n,
        "statsmodels",
        ccf,
        min(1.0, p * (2 * max_lag + 1)) if passed else None,
        effect={
            "name": "peak Pearson CCF",
            "value": float(ccf),
            "lag": lag,
            "lag_unit": step_unit,
            "confidence_interval": None,
        },
        checks=[
            check(
                "same prewhitening filter",
                "recorded" if converged else "fail",
                order=[1, 0, 0],
                ar=coefficient,
            ),
            check(
                "residual whiteness",
                "pass" if passed else "fail",
                lag=whiteness_lag,
                p_values=whiteness,
            ),
        ],
        searched_lags=[-max_lag, max_lag],
        peak_nominal_p_value=float(p),
        caveats=[
            (
                "Positive lag means the input leads the response. The peak and its approximate p-value depend on "
                "this lag search and estimated filter. The test assumes stationary inputs."
            )
        ],
    )


def _granger(x, y, max_lag, alpha):
    from statsmodels.tsa.api import VAR

    hypothesis = "Lagged input values do not improve the bivariate VAR prediction of the response."
    pair = np.column_stack((x, y))
    checks = []
    caveats = [
        "Granger tests predictive precedence, not causation.",
        "The F-test is conditional on the AIC-selected lag.",
    ]
    for differences in (0, 1):
        outcomes = [[e["p_value"] for e in _stationarity(col, "c")] if np.ptp(col) else [None, None] for col in pair.T]
        stationary = all(a is not None and a <= alpha < k for a, k in outcomes)
        checks.append(
            check(
                "joint ADF/KPSS level stationarity",
                "pass" if stationary else "fail",
                differences=differences,
                adf_kpss_p_values=outcomes,
            )
        )
        if stationary:
            break
        if differences == 0:
            pair = np.diff(pair, axis=0)
    if not stationary:
        return evidence(
            hypothesis,
            "Granger VAR F-test",
            len(pair),
            "statsmodels",
            checks=checks,
            caveats=caveats,
        )
    model = VAR((pair - pair.mean(axis=0)) / pair.std(axis=0))
    order = int(model.select_order(maxlags=max_lag).aic)
    checks.append(check("lag selection", "recorded", rule="AIC", maximum=max_lag, selected=order))
    if order == 0:
        return evidence(
            hypothesis,
            "Granger VAR F-test",
            len(pair),
            "statsmodels",
            checks=checks,
            caveats=[*caveats, "AIC selected lag zero, leaving no directional test."],
        )
    result = model.fit(order)
    stable = result.is_stable()
    whiteness_lag = max(order + 1, min(12, len(pair) // 4))
    whiteness = float(result.test_whiteness(whiteness_lag).pvalue)
    checks.extend(
        [
            check("stable VAR", "pass" if stable else "fail"),
            check(
                "VAR residual whiteness",
                "pass" if whiteness > alpha else "fail",
                lag=whiteness_lag,
                p_value=whiteness,
            ),
        ]
    )
    test = result.test_causality(caused=1, causing=[0], kind="f")
    return evidence(
        hypothesis,
        "Granger VAR F-test",
        result.nobs,
        "statsmodels",
        test.test_statistic,
        test.pvalue if stable and whiteness > alpha else None,
        checks=checks,
        differences=differences,
        caveats=caveats,
        nominal_p_value=float(test.pvalue),
    )


def run_test(
    family,
    values,
    response=None,
    *,
    alpha=0.05,
    lag=None,
    period=None,
    max_lag=7,
    step_unit="step",
    min_bins=None,
    method=None,
):
    """Run one planned test family on a regular time grid, in input/response order."""
    if not 0 < alpha < 1:
        raise refusal(
            ValueError("Alpha must be between zero and one."),
            "STATISTICAL_PARAMETER_INVALID",
            variant="recover",
            details=_parameter_details("alpha", alpha, "range", minimum=0, maximum=1),
        )
    if method is not None and (family != "trend" or method != "seasonal_trend"):
        raise refusal(
            ValueError("The supported method selector is seasonal_trend in the trend family."),
            "STATISTICAL_PARAMETER_INVALID",
            variant="recover",
            details=_parameter_details("method", method, "range"),
        )
    minimum = {
        "trend": 5,
        "stationarity": 16,
        "seasonality": 8,
        "autocorrelation": 8,
        "ccf": 16,
        "granger": 24,
    }[family]
    x = np.asarray(values, dtype=float)
    columns = (x, np.asarray(response, dtype=float)) if family in ("ccf", "granger") else (x,)
    # Seasonality and stationarity accept a grid with missing bins; the others keep this guard.
    gaps = family in GAP_FAMILIES and x.ndim == 1 and bool(np.isnan(x).any()) and not np.isinf(x).any()
    for column in columns:
        if column.ndim != 1 or len(column) != len(x) or len(column) < minimum:
            raise ValueError(f"{family} needs aligned one-dimensional series with at least {minimum} observations.")
        if family in GAP_FAMILIES and np.isinf(column).any():
            infinite = np.flatnonzero(np.isinf(column))
            first = ", ".join(str(position) for position in infinite[:INFINITE_LISTED])
            more = f" and {len(infinite) - INFINITE_LISTED} more" if len(infinite) > INFINITE_LISTED else ""
            raise ValueError(
                f"{family} needs finite values; {len(infinite)} bins are infinite, at positions {first}{more}."
            )
        # Seasonality states its own refusal for constant values, with the observed count and the value.
        constant = family != "seasonality" and np.ptp(column) == 0
        if family != "trend" and not gaps and (not np.all(np.isfinite(column)) or constant):
            raise ValueError(f"{family} needs complete finite and nonconstant observations.")
    n = len(x)
    if family == "stationarity":
        span = x
        if gaps:
            from .gap_statistics import describe_span, stationarity_span

            start, stop = stationarity_span(x)
            span = x[start:stop]
        records = _stationarity(span, "c") + _stationarity(span, "ct")
        interpretation = stationarity_interpretation([record["p_value"] for record in records], alpha)
        for record in records:
            record["details"]["joint_interpretation_before_adjustment"] = interpretation
        if gaps:
            describe_span(records, x, start, stop)
        return records
    if family == "trend":
        missing = _trend_bins(x, min_bins)
        positions = np.flatnonzero(~missing) if missing.any() else None
        observed = x if positions is None else x[positions]
        if np.ptp(observed) == 0:
            raise ValueError("trend needs complete finite and nonconstant observations.")
        if n > 5000:
            raise refusal(
                ValueError("Exact Sen slope supports up to 5000 points. Declare a coarser aggregation."),
                "RESOURCE_LIMIT_EXCEEDED",
                variant="scope_limit",
                details={"limit": "sen_slope_points", "measured": n, "maximum": 5000, "unit": "points"},
            )
        if method == "seasonal_trend":
            if type(period) is not int or period < 2:
                raise refusal(
                    ValueError("Declare a seasonal period of at least two steps and provide at least two cycles."),
                    "STATISTICAL_PARAMETER_INVALID",
                    variant="recover",
                    details=_parameter_details(
                        "period", period, "type" if type(period) is not int else "range", minimum=2
                    ),
                )
            if period > n // 2:
                raise refusal(
                    ValueError("Declare a seasonal period of at least two steps and provide at least two cycles."),
                    "STATISTICAL_SUPPORT_TOO_SHORT",
                    variant="choice",
                    details={"parameter": "period", "minimum": 2 * period, "available": n},
                )
            record = _seasonal_trend(x, period, step_unit)
        else:
            record = _trend(observed, alpha, step_unit, positions)
        if positions is not None or method == "seasonal_trend":
            record["details"].update(
                n_bins_used=len(observed),
                n_bins_missing=n - len(observed),
                missing_bin_positions=np.flatnonzero(missing).tolist(),
            )
        return [record]
    if family == "seasonality":
        if type(period) is not int or period < 2:
            raise refusal(
                ValueError("Declare a seasonal period of at least two steps and provide at least two cycles."),
                "STATISTICAL_PARAMETER_INVALID",
                variant="recover",
                details=_parameter_details("period", period, "type" if type(period) is not int else "range", minimum=2),
            )
        if period > n // 2:
            raise refusal(
                ValueError("Declare a seasonal period of at least two steps and provide at least two cycles."),
                "STATISTICAL_SUPPORT_TOO_SHORT",
                variant="choice",
                details={"parameter": "period", "minimum": 2 * period, "available": n},
            )
        from .seasonality import seasonality

        return [seasonality(x, period)]
    if family == "autocorrelation":
        if type(lag) is not int or lag < 1:
            raise refusal(
                ValueError("Declare a Ljung–Box lag between 1 and n - 1."),
                "STATISTICAL_PARAMETER_INVALID",
                variant="recover",
                details=_parameter_details("lag", lag, "type" if type(lag) is not int else "range", minimum=1),
            )
        if lag >= n:
            raise refusal(
                ValueError("Declare a Ljung–Box lag between 1 and n - 1."),
                "STATISTICAL_SUPPORT_TOO_SHORT",
                variant="choice",
                details={"parameter": "lag", "maximum": n - 1, "available": n},
            )
        statistic, p_value = _ljung_box(x, lag)
        return [
            evidence(
                f"There is no autocorrelation through lag {lag}.",
                "Ljung–Box",
                n,
                "statsmodels",
                statistic,
                p_value,
                checks=[check("lag specified before execution", "recorded", lag=lag)],
            )
        ]
    if type(max_lag) is not int or max_lag < 1:
        raise refusal(
            ValueError("The stated maximum lag is too large for the available observations."),
            "STATISTICAL_PARAMETER_INVALID",
            variant="recover",
            details=_parameter_details("max_lag", max_lag, "type" if type(max_lag) is not int else "range", minimum=1),
        )
    if max_lag > (n - 5) // (3 if family == "granger" else 1):
        raise refusal(
            ValueError("The stated maximum lag is too large for the available observations."),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"parameter": "max_lag", "maximum": (n - 5) // (3 if family == "granger" else 1), "available": n},
        )
    if family == "ccf":
        return [_ccf(*columns, max_lag, alpha, step_unit)]
    return [_granger(*columns, max_lag, alpha)]


def adjust_confirmatory(p_values):
    """Apply BH over all planned inferential records, counting unavailable tests as one."""
    from statsmodels.stats.multitest import multipletests

    if not p_values:
        return []
    adjusted = multipletests([1.0 if p is None else p for p in p_values], method="fdr_bh")[1]
    return [None if p is None else float(q) for p, q in zip(p_values, adjusted)]
