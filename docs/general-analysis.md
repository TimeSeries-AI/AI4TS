# General analysis

`ai4ts.data_protocols.profiling.analysis_plans.create_analysis_plan` creates a
source-bound preview for `diagnostics` or `forecast-baselines`. It imports no
statistical backends, prepares no model tensors and never repairs the input.
Plans and analyses run locally, on your machine.

```python
from ai4ts.data_protocols.profiling.analysis_plans import create_analysis_plan, validate_analysis_plan

roles = {"sample_id_col": "device_id", "timestamp_col": "time",
         "feature_cols": ["temperature"], "label_col": None}
plan = create_analysis_plan("source.csv", roles=roles, methods=["acf"])
if plan["status"] == "ready":
    validate_analysis_plan(plan, "source.csv")
```

Missing declarations return `needs_clarification`; invalid or oversized inputs
return `blocked`. Candidates in source inspection are suggestions, not confirmed
roles. Unit mappings are explicit declarations; undeclared units remain unknown.
Matching declarations can be reused without asking the same questions again.

Time diagnostics preserve original rows and string identifiers, including `001`
and `NA`. Each entity has its own intervals and regularity. Duplicate/reversed
timestamps are reported, never sorted away. A missing timestamp column needs an
explicit `time_basis="observation_index"`; this does not enable physical-time
methods or irregular-time forecasting.

`expected_frequency="5min"` declares a schedule anchored at the first observed
timestamp and counts absent grid points only inside the observed first-to-last
span when every timestamp aligns. Without that declaration, irregular intervals
do not imply missing observations. No rows are inserted. Empty feature cells and
missing observation times have separate meanings and denominators.

The source intake limit is 32 MiB and 10,000,000 source cells. Analysis is limited
to eight entity/feature pairs and 4096 selected rows per entity. `rows` can name
an explicit ordered source subset; there is no automatic sampling. `scope` can
select train/val/test from an existing source-bound ingestion `scope_plan`.
Whole-source exploration is descriptive and is not isolated model-selection
evidence.

Baseline plans require ordered targets, a confirmed chronological or
entity_chronological purpose, and an explicit seasonal period when requested.
They reuse the 70/10/20 source split. At 240 rows that is 168/24/48; both val and
test forecast distances start at the training cutoff, so test starts at step25.
This is a fixed-origin protocol, distinct from model L/H rolling windows.

The content digest is not a signature. Changing source contents, roles, selected
rows, parameters or implementation identity requires a new plan. Relocating an
unchanged source is supported. The original source and model ingestion contracts
remain unchanged.

## Execute and inspect saved analyses

The optional `ai4ts.analysis` API and `ai4ts-cli analyze` commands combine
AI4TS's data protocols with explicit statistical and forecasting adapters.
They do not require a neural model or turn all inputs into model windows.

Install `ai4ts[analysis]` for statistics and plots, or `ai4ts[analysis-forecasting]`
for forecast plots. The fixed-origin forecast calculations use core NumPy.
The initial development profile targets macOS arm64/Python 3.13 with statsmodels
0.15.0. Optional packages can have stricter Python requirements than core
AI4TS. Use `capabilities` to inspect dependency availability. These examples
use a wide CSV with `device_id`, `time`, and `temperature` columns.

```sh
ai4ts-cli analyze capabilities --json
ai4ts-cli analyze plan --kind diagnostics --input source.csv \
  --sample-id device_id --timestamp time --features temperature \
  --methods acf,stl --period 12 \
  --output plans/diagnosis
ai4ts-cli analyze run --input source.csv --plan plans/diagnosis/plan.json \
  --output analyses/diagnosis
ai4ts-cli analyze inspect --analysis analyses/diagnosis --view feature --feature temperature
```

The feature view above is a manual choice. A successful `analyze run --json`
can suggest a summary inspection of the verified bundle. Check
`requires_approval` and use [`next_steps[].argv`](agent-contract.md#following-a-suggested-step)
directly, not the display `command`. A partial run offers no continuation;
do not turn its advice into an automatic retry.

The source must be a bounded UTF-8/BOM comma-separated wide CSV. Entity, time,
feature, target and unit declarations are explicit; numeric identifiers are not
automatically features. `--confirmed-plan` reuses source-matching declarations,
including known periods; it never authorizes changed input. Missing declarations
produce concrete questions. The user does not need to hand-write role JSON.
Supply `--sample-id` whenever timestamps belong to multiple devices. With
that option omitted, the CLI treats the data as one series.
Plan/run/inspect never install packages or call a provider.

All plans bind source bytes, column order, original rows, entities, roles, scope,
method parameters, limits and implementation/dependency identities. A relocated
unchanged source works; changing its contents requires a new plan. An explicit
`--rows START:STOP` selects original rows without implicit sampling. Malformed explicit row or period-range syntax exits 2;
unsupported statistical parameters or insufficient observed support exit 1
(`STATISTICAL_PARAMETER_INVALID` or `STATISTICAL_SUPPORT_TOO_SHORT` as applicable). An existing
ingestion `--scope-plan` can bind train/val/test diagnosis. Default whole-source
diagnosis is descriptive, not isolated model-selection evidence.

## Supported methods and applicability

- Profile: counts, finite observations, missing rate, missing row runs, robust
  quantiles, constant/all-empty features and separate per-entity time facts.
- ACF: regular timestamps, at least16 finite nonconstant observations,
  `missing='conservative'`, nlags=min(40,n_rows//4). Original grid retained;
  each lag has a pair count, and fewer than8 pairs gives an unsupported value.
- PACF: complete regular series, at least16 points, `method='ywm'`, the same
  bounded lag rule. No unverified confidence interval is added.
- ADF/KPSS: complete regular nonconstant series, at least32 points. ADF has
  a unit-root null and bounded AIC lag selection; KPSS has a stationarity null
  and a fixed bounded lag rule. Actual settings and backend warnings are saved.
  Non-rejection is not proof; contradictory evidence remains uncertain.
- STL: complete regular series, an explicitly declared integer period>=2 and
  at least two cycles, robust decomposition. Trend/season/residual arrays are
  saved and reconstruct the input; this is not causal attribution.
- Lomb–Scargle: actual strictly increasing times, at least32 finite nonconstant
  measurements and an explicit physical search interval. Use
  `--methods lombscargle --period-range 30min,120min`. A fixed256-point angular
  frequency grid is saved. Missing measurements are filtered with their real
  times retained, never compressed into a regular series. A spectral peak is a
  candidate in this interval; significance is not estimated.

No method silently fills, sorts, deduplicates, resamples or drops time rows.
Constant/short/all-empty data still have a profile; unsupported methods retain
their reason. Numeric timestamps require explicit upstream epoch/unit conversion.
Missing cells, missing expected time points and genuinely irregular sampling
are different: `--expected-frequency 5min` declares a grid anchored at the first
observed timestamp, counted only within that observed span. Without a schedule,
missing time-point counts remain unknown. Mixed entity frequencies stay separate.

Diagnostic limits:32MiB/10,000,000 source cells; selected groups <=4096 rows each,
<=8 entity/feature pairs, <=6 methods,256 spectral frequencies,60s computation and
publication worker. No methods means profile only. Exceeding limits requires an
explicit smaller scope; it never silently samples. Internal statistical fits
(for example STL estimation) are statistical computation, not zero computation.

## Planned trend tests on a regular grid

Use the Python API `ai4ts.analysis.run_test` with one value per planned time
bin, in order. Keep an excluded bin in its original position as `NaN`.
For example, `run_test("trend", values, min_bins=36, step_unit="month")`
applies the plan's minimum count of 36 observed bins. With gaps and no
declared count, the default is at least 10 observed bins and 75% coverage.
`min_bins` is an integer of at least 5. The complete-grid default is 5.
The grid limit is 5,000 bins and observed values must be finite and nonconstant.

Mann–Kendall sums the signs of differences between observed values. Its
tie-corrected variance uses the number of observed bins. The Sen slope is the
median of observed pairwise differences divided by their original bin
separations. The slope and approximate interval are in units per `step_unit`.

For complete grids, the Hamed–Rao procedure uses the existing detrended rank
ACF. For gappy grids, detrending uses the original bin positions. For each
lag through `min(20, n_bins_used // 4)`, estimate Pearson correlation on
detrended rank pairs at that grid lag when there are at least 10 pairs and
both rank vectors vary. With `m` observed pairs at a lag, use pointwise bounds
of ±1.96/√m and replace the Hamed–Rao lag weight with `m * (m - 1) * (m - 2)`.
The variance factor is floored at one. When every lag is unsupported, the
test reports that the serial-dependence check was unavailable and uses the
uncorrected variance. This observed-pair extension is an approximation to
the regular-grid correction. [Hamed and Rao (1998)](https://doi.org/10.1016/S0022-1694%2897%2900125-X)

Evidence for gappy grids includes `n_bins_used`, `n_bins_missing` and
zero-based `missing_bin_positions`, along with lag support in the assumption
check. The existing complete-grid Mann–Kendall evidence format is preserved.
Seasonality uses the observed bins by design, and stationarity has its own gap
path; both are described below.
Autocorrelation, cross-correlation and Granger tests require a complete grid.

### Seasonal Mann–Kendall

`analyze capabilities --json` lists the `seasonal_trend` method and its SciPy
dependency. The method belongs to the trend family because it tests for a
monotonic direction and estimates a slope. Invoke it through the planned-test
Python API with a period declared in grid bins.

```python
from ai4ts.analysis import run_test

records = run_test(
    "trend", values, method="seasonal_trend", period=12,
    min_bins=36, step_unit="month",
)
```

Provide at least two grid cycles. Bin position modulo `period` defines the
season. Missing bins and partial final cycles retain their positions, and
seasons with fewer than two observations contribute zero to the score and
variance. A series needs at least one observed pair within a season. The
seasonal Sen slope is the pooled median of within-season pairwise slopes
using their original bin separations. Its units are per `step_unit`.
[Hirsch, Slack and Smith (1982)](https://doi.org/10.1029/WR018i001p00107)

The test sums the within-season Mann–Kendall scores. Its variance includes
the tie-adjusted season variances and the Hirsch–Slack covariances across season
pairs, using aligned cycle positions. Missing comparisons contribute zero and
missing ranks contribute zero after centering on the observed season midrank.
The two-sided p-value uses a continuity-corrected normal approximation.
Few cycles or strong dependence across cycles can make the approximation
inaccurate. The slope is a point estimate, and zero test variance leaves the
statistic and p-value unavailable.
[Hirsch and Slack (1984)](https://doi.org/10.1029/WR020i006p00727)

## Planned seasonality tests

`run_test("seasonality", values, period=24)` tests whether the mean differs
across the phases of the period around a smooth trend. One method serves
complete grids and grids with missing bins (`NaN` in their positions), because
the regression uses only the observed rows:

1. The trend is a cubic B-spline basis on every grid position, built with
   `scipy.interpolate.BSpline.design_matrix`. It has
   `max(4, ceil(bins / (1.5 * period)))` functions, is clamped at the first
   and last bin and has equally spaced interior knots. The functions sum to
   one, so the basis carries the intercept, and it depends on the grid, not on
   which bins are missing. A function with no observed bin under it, as under
   a long gap at either edge or a long outage, cannot be estimated and leaves
   no trend to remove there, so it is dropped before both fits; the functions
   that remain still sum to one on the observed bins.
2. The seasonal terms are `period - 1` phase dummies, with phase
   `position mod period` and phase 0 (the first bin of the grid) as the
   reference.
3. statsmodels OLS fits the observed values twice: on the trend basis alone and
   on the trend basis plus the dummies. The statistic is the nested F-test
   (`compare_f_test`), with `period - 1` and the full model's residual degrees
   of freedom.
4. The effect size is the seasonal strength `max(0, 1 - RSS(full) /
   RSS(trend))`, the share of the variation around the trend that the phase
   means explain.

The test needs at least 8 observed bins, values that are not constant, two
cycles on the grid, two observations at every phase, full column rank of both
designs on the observed rows and at least 10 residual degrees of freedom. A
series that misses one is refused with `STATISTICAL_SUPPORT_TOO_SHORT`, naming
the requirement, the minimum and what is available; a phase refusal names the
unsupported `phases` (the first 64, with their total). The rank requirement
applies to the functions that remain after unsupported ones are dropped.
Constant observed values are refused with their count and value, and infinite
values with their count and first positions.

The evidence is named `Seasonal-dummy F-test with a spline trend`. Its details
record `trend_basis_functions` (the count the rule gives),
`trend_basis_dropped`, `trend_basis_kept`, `numerator_df`, `residual_df` and
`fewest_phase_observations`, and with missing bins `n_bins_used`,
`n_bins_missing` and `missing_bin_positions`. The lag-1 autocorrelation of the
full model's residuals is a recorded check: the mean product of observed
adjacent pairs over the variance of the observed residuals, so missing bins do
not pull it toward zero. Its caveats say that the test looks for a stable
seasonal pattern (fixed phase means), so seasonality whose phase or shape
drifts over the series can go undetected, and that phase 0 is the first bin of
the grid. When the values have no variation around the trend (they are
exactly a spline), the statistic, p-value and lag-1 value are null, the
strength is zero, and a caveat says "No variation around the trend; nothing to
test."

When that lag-1 autocorrelation is at least 0.5, a third caveat names it and
warns that the test rejects somewhat more often than its stated level. In
simulations with AR(1) noise at φ = 0.6 and no seasonality, the test rejected
about 0.01 to 0.08 of series at the 5% level for periods 4 and 12, and about
0.09 to 0.14 for period 52 on 260 bins; with weaker dependence it stayed
within 0.02 to 0.08. Scattered missing bins lower the share of series that get
the caveat somewhat: with 40% missing at period 12 and φ = 0.6, about 0.25 to
0.31 of series got it, against 0.46 to 0.56 on complete series.

## Planned stationarity tests with missing bins

On a grid with missing bins, `run_test("stationarity", values)` runs the same
four records (ADF and KPSS, with intercept and with linear trend) on the
longest run of consecutive observed bins. A tie keeps the earliest run. A run
shorter than 16 bins is refused with `STATISTICAL_SUPPORT_TOO_SHORT`, with the
run's `span_start`, `span_end_exclusive`, its length as `available` and the
minimum. Each record's details add `span_start` and `span_end_exclusive`
(zero-based grid positions), `n_bins_used`, `n_bins_missing` and
`n_bins_outside_span`, and the caveat "Tested on the longest complete span of
bins; the result describes that span." Standard ADF and KPSS need a contiguous
series, so the result describes that span and not the whole grid.

A span shorter than 100 bins adds a caveat to the two ADF records: ADF on a
span this short rejects a random walk more often than its stated level. In
simulation (1,000 random walks per length, level ADF at 5%), it rejected 0.145
at 16 bins, 0.121 at 24, 0.101 at 32, 0.099 at 48 and 0.063 at 96, while KPSS
stayed between 0.04 and 0.07. Spans are often short. With
missing bins scattered at random on a 240-bin grid, about 27% of series have no
complete run of 16 bins at 20% missing, 57% at 25% and 81% at 30%, so above
about 20% a series is usually refused; longer grids keep a span more often.

## Fixed-origin forecast baselines

```sh
ai4ts-cli analyze plan --kind forecast-baselines --input source.csv \
  --sample-id device_id --timestamp time --features temperature --targets temperature \
  --split-policy entity_chronological --seasonal-period 12 --output plans/baselines
ai4ts-cli analyze run --input source.csv --plan plans/baselines/plan.json \
  --output analyses/baselines
```

The example evaluates each device on its own future. `--split-policy
chronological` cuts all devices at the same times. For one series, omit
`--sample-id` and choose `chronological`. Methods are fixed
NumPy last-value and seasonal-naive. `--candidates last-value` explicitly
requests a single reference.
The seasonal period is declared, never selected from test results.

The split uses 70% training, 10% validation, and 20% test rows. A 240-row
series gives 168, 24, and 48 rows respectively. Both candidates prepare their
reference cycle from training and predict validation steps 1 through 24.
Validation raw MAE selects
per entity/target, exact ties favor last-value. Only the selected method predicts
test steps25..72 from the same training cutoff. There is no updating/refitting
on validation/test observations and no rolling-window leaderboard comparison.

Earlier training gaps can remain. Last-value requires a finite last training
value; seasonal-naive conservatively requires >=two periods of history and a
complete last period. Invalid history is not automatically filled. Missing
future truth is excluded using one common mask; no valid truth means no score.
Scores retain target units and are not averaged across different dimensions.
Per entity/target: at most two preparations and three predictions, <=128 future steps; <=8 pairs and
120s per run. Failures preserve partial evidence and never trigger retries.

## Saved evidence and followups

`timeseries-analysis-v1` bundles contain the immutable source snapshot, bound
plan, numeric arrays, results, warnings, operation ledger, real figures and
report. The completion manifest is written last. New runs and optional view
exports require new directories. Failures leave evidence; they do not repair or
overwrite old results. Existing neural-model bundles still use their own tools.

`inspect` supports summary/feature/entity/method views of saved facts and links.
It checks integrity, source rows, masks, denominators and units; fixed baselines
also have a closed-form numeric verification. It does not rerun statistical
tests, load estimators, predict, fit, replay or create new figures. It states that
scope explicitly rather than claiming fresh verification of every p-value.
Use a new plan for a new method, data interval, model or computation budget.

Python callers can use `ai4ts.analysis.diagnose`, `compare_baselines`,
`inspect_analysis` and `available_methods`; plans come from the same CLI/shared
analysis-plan API. For `run`, success exits 0, and partial results and failure
exit 1. For `plan`, ready and needs clarification exit 0, and blocked exits 1.
Invalid command lines exit 2. Read `status`, not only the exit code. A successful
inspection exits 0 and preserves the recorded analysis outcome.

With `--json`, the analysis outcome is `data.stage`: the plan's status for
`plan`, and `success`, `partial`, `failed` or `running` for `run`. Run a plan only
when the response is `ok` and its stage is `ready`. A partial run is an error
that names the methods without a result; its verified bundle is still evidence,
and `analyze inspect` reads it with an `ok` outcome and the `partial` stage. Each
row of `data.records` gives a method's entity, feature, status, unit and finite
observations, and a reason where one applies; baselines add `selected` and
their validation and test scores. Read test statistics, p-values and other
method-specific values from
`results.json`, which the inspection verified. See the
[CLI guide](cli-guide.md) for the response fields.
