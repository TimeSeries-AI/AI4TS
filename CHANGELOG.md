# Changelog

All notable changes to this project are recorded here. The format follows [Keep a
Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2] - Unreleased

### Breaking changes
- AI4TS now requires Python 3.10 or later (0.1 allowed 3.8). Upgrade Python, or stay on ai4ts 0.1 on older interpreters.
- Account settings no longer live in `~/.ai4ts/config.json`. They are read from the shared Time-Series.AI home
  (`~/.timeseries_ai/`: `config.toml`, a separate `credentials` file, and AI4TS settings under `ai4ts/`), which
  `TIMESERIES_AI_HOME` and `AI4TS_HOME` can move. The old directory is left untouched and settings pointed inside it are
  refused: run `ai4ts-cli config set api_key KEY` (and `config set base_url URL` if you changed it) or
  `ai4ts-cli login`.
- `--json` now prints one `tsa-cli/1` envelope of at most 8 KiB (`schema`, `status`, `data`, `diagnostics`, `questions`,
  `next_steps`) instead of the raw result record, including for `data profile --json` and `analyze capabilities --json`.
  Read the outcome from `status` (`ok`, `needs_input`, `error`) and branch on each diagnostic's `origin`, `category` and
  `reason`, not on message text; use `--detail-output FILE` for the full response and `--record-output FILE` (or the
  `record` entry in `data.artifacts`) for the full record the command used to print.
- Commands that always printed JSON in 0.1 (`data plan`, `data time-basis`, the `data temporal`/`reshape`/`merge` plan
  and run commands, `analyze plan`, `analyze run`, `analyze inspect`) now print a human-readable summary when stdout is
  a terminal. Piped output still carries the result record; pass `--json` for the machine envelope.
- Exit codes are unified: 0 for a ready result or an open question (`needs_input`), 1 for blocked, partial or failed
  results, and 2 only for usage errors. In 0.1, `needs_clarification`, `needs_preparation` and `partial` exited 2.
  Scripts should read `status`, not the exit code; `needs_preparation` is now the error
  `TIME_GRID_PREPARATION_REQUIRED`, whose fix names the `data temporal plan` command to run.
- `data validate` is removed. Use `ai4ts-cli data inspect FILE` for a local check; the Python validation helpers
  (`validate_csv_file` and friends) are unchanged.
- `data temporal inspect`, `data reshape inspect` and `data merge inspect` are removed. Use
  `ai4ts-cli data inspect --result DIR` (with `--seconds` for the time limit), which verifies any derived result.
- The per-kind options `--temporal-result`, `--reshape-result` and `--merge-result` are removed from `data plan`,
  `data time-basis`, `data temporal plan` and `analyze plan`. Pass the result directory once as `--result DIR`; its kind
  is read from its `result.json`.
- `data plan` spells its options with hyphens, like every other option, and the underscore spellings are refused:
  `--sample_id` is `--sample-id`, `--split_policy` is `--split-policy`, `--window_size` is `--window-size`,
  `--n_pred_steps` is `--n-pred-steps`, `--target_features` is `--target-features`, `--n_clusters` is `--n-clusters`,
  `--clustering_model` is `--clustering-model`, `--anomaly_rate` is `--anomaly-rate` and `--allow_irregular` is
  `--allow-irregular`. Keys in saved plans and results keep their underscores. A needs-input plan saved before this
  change still shows the old spellings in its questions; planning again gives the new ones.
- `data convert` no longer turns a CSV into 3D samples: `--mode samples` for CSV input, `--context-len`, `--scaler` and
  `--missing-value-strategy` are removed, and a CSV always converts to a 2D float table. Build samples with
  `ai4ts-cli data plan` followed by `pypots-cli data prepare`. A text clock column is refused as
  `TABLE_ROLE_COLUMNS_UNSUPPORTED` and other unreadable text as `ARRAY_VALUES_INVALID`; NPY and NPZ conversion is
  unchanged.
- Timestamps are no longer parsed by guessing. A non-ISO 8601 clock (day-first or month-first dates, compact digits,
  integer Unix times) is asked about with its candidate readings instead of being read silently; record the reading with
  `ai4ts-cli data compose --timestamp-column COL --timestamp-format FORMAT` or `--epoch-unit s|ms|us|ns` and plan the
  composition with `--result`. Commands that read a source clock directly accept ISO 8601 only.
- A clock without UTC offsets is no longer assumed to be UTC by `data plan` and `analyze plan`: they ask
  `TIMEZONE_UNDECLARED`. Pass `--timezone UTC` when the times are UTC; for another zone, run
  `data compose --timezone ZONE` and plan through `--result`. A clock mixing naive and offset times is refused as
  `LOCAL_TIME_INVALID`.
- Value cells are read by one recorded rule. Missing-value codes such as `-999`, thousands separators, decimal commas
  and yes/no text are asked about (`VALUE_READING_UNDECLARED`) instead of being read by dtype defaults; answer with
  `data compose --reading COLUMN RULE` (a JSON rule with `missing`, `thousands`, `decimal` or `boolean`) or
  `--readings FILE`. Standard missing spellings (`NaN`, `NA`, `NULL` and the like) stay missing without a question.
- Plans now refuse features holding infinities or numbers too large for a float (`ARRAY_VALUES_INVALID` with the column,
  count and spellings). Declare those spellings missing in `data compose`, or correct the source.
- Forecasting, imputation and anomaly-detection plans without a confirmed clock return `needs_input`
  (`CLOCK_UNDECLARED`) instead of proceeding, whatever the split policy. Name the clock with `--timestamp`, or declare
  with `--rows-are-time` that rows are in time order at a regular interval; for one series without a clock,
  `--split-policy row_order` also declares it. `chronological`, `entity` and `entity_chronological` no longer do, and a
  source with a clock that the plan was not given is asked about with that clock as the first choice instead of being
  left unused. A saved plan that relied on its split policy is refused on replay as `PLAN_CHANGED` (`time_open`): plan
  again with `--rows-are-time`, or name the clock. An undeclared 0/1 column is asked about as a possible label for
  classification and anomaly detection; declare it with `--label` or `--features`.
- `analyze plan --time-basis observation_index` is removed. Use `--rows-are-time`; the plan stores the same
  `observation_index` time basis, and saved analysis plans replay unchanged.
- A saved result's `data.csv` is no longer read as raw data. Commands that take `--result` treat it as that result (with
  a notice), and commands that read original sources (`data compose`, `data export-tsfm`, `data reshape plan`,
  `data convert`, and `prepare_for_pypots` without a plan) refuse it as `RESULT_INPUT_UNSUPPORTED`. To use the table as
  raw data, copy it to a directory without `result.json`.
- A saved plan that is not ready is refused as `PLAN_NOT_READY` (category `STATE`) where it is consumed, and a plan
  saved by an earlier version whose replay now asks a question is refused as `PLAN_CHANGED` (`reading_open` or
  `question_open`). Run the plan command again into a new output directory and answer the question.
- `TimeSeriesConverter.from_csv` is removed. Read the CSV into a DataFrame and call `from_dataframe`, or plan it with
  `ai4ts-cli data plan`. `from_dataframe` now reads a text clock as ISO 8601 instants or refuses it as
  `TIMESTAMP_UNREADABLE` instead of sorting it as text.

### Added
- Documentation: a landing page, a CLI reference generated from the command tree, a classification evaluation
  protocol page, and the forecast, imputation and anomaly protocol pages rewritten by topic.
- `data compose` composes one or more sources into a single normalised table, recording how its clock (date parts, an
  existing timestamp column, `--timestamp-format`, `--epoch-unit`, `--timezone`), entities (`--sample-id`,
  `--source-entity`, `--single-series`) and values (`--reading`, `--readings`) are read; its result is replayed on
  inspection. Python: `ai4ts.data_protocols.preparation.composition.compose_sources`.
- `data select-entities` selects a seeded, capped cohort of whole series from a source (`--input`) or a verified result
  (`--result`), keeping each series' rows, readings and lineage. Python: `select_entities`.
- `data export-tsfm` writes raw-scale forecast context and future CSVs with a source-bound manifest, with declared
  known-future covariates; an original future inherits the time zone, clock rule and value readings its history
  recorded.
- `data plan-summary --plan FILE` summarises a saved ingestion plan without reading its source.
- `data inspect --result DIR` verifies a composition, selection, temporal, reshape or merge result; `data inspect` also
  takes `--sample-id`, `--timestamp`, `--all-columns` and `--record-output`, and `FILE` is optional.
- `data profile` takes `--result`, `--sample-id`, `--timestamp` and `--record-output`; `--input` is now optional.
- `data plan` takes `--window-stride`, `--window-phase`, `--covariates` (JSON declaration of forecast covariates),
  `--timezone`, `--result` and the `--sample-id` spelling; `analyze plan` takes `--timezone` and `--result`.
- `data reshape plan` takes `--timestamp-format`, `--epoch-unit`, `--readings` and `--reading` for a long table's clock
  and value column, and each `data merge plan --sources` entry may declare `timestamp_format`, `epoch_unit` and
  `readings`.
- Every open decision is returned as a structured question with a registered `reason`, `why` it matters and, where
  possible, a ready answer (a choice's arguments or the option to supply) that keeps your earlier declarations.
- Diagnostics carry `origin`, `category` (`USAGE`, `INPUT`, `STATE`, `ENVIRONMENT`, `INTERNAL`), a registered `reason`,
  `protects`, `fix`, `fix_commands` and `requires_approval`, plus typed `details`; size limits report
  `RESOURCE_LIMIT_EXCEEDED` with the limit, the measured value and a next step.
- Every command accepts `--json` and `--detail-output FILE`; inspection, profile, time-basis, compose and
  `analyze capabilities` accept `--record-output FILE`.
- `--json` responses carry typed payloads: `data.stage` (the saved plan's or result's own status), an `artifacts` list
  with paths, sizes and SHA-256 digests, `columns` with each column's role and origin, and `next_steps` with an `argv`
  and `requires_approval`. JSON Schemas for the envelope and the payloads ship with the documentation.
- `login` (device sign-in, `--no-browser`), `logout` (revokes the account token) and `whoami` (account email and MFA
  state) manage a Time-Series.AI account. `config set api_key|base_url|account_base_url VALUE` sets any setting, and
  `TIMESERIESAI_ACCOUNT_BASE_URL` overrides the account API URL.
- `service learn --output DIR` saves the full training log; all `service` and `config` commands accept `--json`.
- `ai4ts.evaluation` adds versioned evaluation protocols for forecasting, imputation, anomaly detection and
  classification samples: positions, prediction tables, scoring, receipts that seal a single test access, and
  verification that recomputes every reported number. Anomaly results count the labelled events that a detector found
  (`events_found`).
- Paired moving-block bootstrap intervals for forecasting, imputation, anomaly detection and classification. Without a
  declared block, the block is set by a recorded rule before the test split is opened. The rule works in time, so the
  forecast stride does not change how long a block lasts. A test with fewer than 20 blocks,
  entities, independent samples or single-anomaly series gives no interval, with the reason; forecasting and imputation then
  count the blocks in which the selected method had the smaller error. Only blocks that hold data count.
- The default seasonal period of daily data is a week, not one step, so seasonal naive differs from persistence.
- Files as spreadsheet programs save them are refused with the actual cause and what to do: a spreadsheet instead of a CSV,
  columns separated by semicolons or tabs, a line that is no reading, such as a total, and a column name that the file does
  not have. Questions are worded for people who do not know time-series terms.
- `data reshape plan` and `data merge plan` return every question that is open for their sources at once, such as the
  clock's format, its time zone and how numbers are written, instead of one per run.
- Dates without a time of day are read as calendar days, each 24 hours long, without asking for a time zone. The same
  holds for `data compose --date-parts year,month,day`. Daily rows that are uneven only because the clocks change are
  refused with that reason and the remedy.
- A clock whose dates and times of day are in two columns is recognised and asked about as one. `data compose
  --time-column COLUMN` reads both, and a repeated date names the column that holds the time.
- Sample manifests keep window provenance and an embargo between evaluation roles (one window by default,
  `create_plan(..., embargo=N)` to widen it); imputation can build and verify causal queries.
- `ai4ts.analysis` adds prespecified statistical tests (`run_test`, including a seasonal trend test) with declared
  multiplicity correction (`adjust_confirmatory`).
- Library entry points for consumers: `plan_clock`, `analysis_rows` with `create_analysis_plan(snapshot=False)`,
  `result_reference`, `input_result`, `recorded_timezone`, `validate_task_state` and `read_recorded_task_state`.
- `data inspect` and `data profile` count non-finite cells per column without refusing them.
- `run_test("seasonality", ...)` tests whether the mean differs across the phases of the period around a smooth trend:
  an OLS F-test of phase dummies added to a cubic B-spline trend, fitted on the observed bins, so complete grids and
  grids with missing bins use the same test. Trend basis functions with no observed bin, as under a long gap at either
  edge, are dropped before both fits. The evidence records the trend basis size and how many functions were dropped
  and kept, the degrees of freedom, the fewest observations at any phase, the lag-1 autocorrelation of the residuals
  (from observed adjacent pairs) and, with missing bins, the bins used and missing. On a grid of at least 8 bins, a
  series without 8 observed bins, two cycles, two observations at every phase, a full-rank design or 10 residual
  degrees of freedom is refused with `STATISTICAL_SUPPORT_TOO_SHORT`, which can name the unsupported `phases`; a grid
  shorter than 8 bins keeps the plain `ValueError` of the length check. Constant observed values are refused with
  their count and value, and infinite values with their count and first positions. When the lag-1 autocorrelation of
  the residuals is at least 0.5, a caveat warns that the test then rejects somewhat more often than its stated level;
  values with no variation around the trend give a null statistic and a caveat that there is nothing to test. It replaces robust STL followed by Ljung–Box through the period,
  which tested serial dependence rather than seasonality: on simulated complete series with no seasonality, it
  rejected white noise in 9% to 23% of series and AR(1) noise with φ = 0.3 in 48% to 100%, at a nominal 5%.
- `run_test("stationarity", ...)` tests a grid with missing bins on its longest run of consecutive observed bins
  (the earliest on a tie) instead of refusing it, and records that span, the bins used and missing, and the bins
  outside the span in each record. A run shorter than 16 bins is refused with `STATISTICAL_SUPPORT_TOO_SHORT`, naming
  the run's `span_start` and `span_end_exclusive`, and a constant span is refused with its bins and value. A span
  shorter than 100 bins adds a caveat that ADF on a span this short rejects a random walk more often than its stated
  level. Complete grids are unchanged.
- `data plan --rows-are-time`, `data compose --rows-are-time` and `analyze plan --rows-are-time` declare that rows are in
  time order at a regular interval without a clock (Python: `rows_are_time=True` on `create_ingestion_plan` and
  `compose_sources`). A plan records `request.rows_are_time` and `confirmation.time` only when declared; a composition
  records it instead of a clock and hands it to every plan of its result, so a source without a clock can record its
  value readings. A clockless reading question now runs `data compose --rows-are-time`, and one asked while the source
  has an unused ISO clock runs `data compose --timestamp-column` with that clock.
- `data plan --covariate COLUMN RULE` declares one forecasting covariate as JSON, merged with `--covariates`; the plan's
  `covariate_roles` include each covariate's `kind`.
- A forecasting plan that would use text with repeated values asks `CATEGORICAL_INPUT_UNDECLARED`: a past categorical
  input, which AI4TS target-encodes on training rows, or left out.
- The column account hints, without changing a role: boolean text read as true and false (any task's label question
  now asks in the same run), 0/1 flags with empty cells, categorical text (`evidence.categorical`) and cumulative
  counters or trends (`evidence.non_decreasing`). `REDUCERS_UNDECLARED` names counters in `details.counters` and says
  that `last` keeps a counter's level and `sum` adds its levels. A counter's hint names `data temporal plan
  --increments`.
- `data temporal plan --increments COLUMNS` adds each counter's increments beside its level as `NAME@increment`, in
  `normalize`, `regularize` and `aggregate`. A reading below half of the one before it is a reset, which
  `--counter-resets restart|missing` reads; a reset without it asks `COUNTER_RESET_UNDECLARED`. The plan's preview and
  the result count each counter's resets, corrections and missing increments, every increment cell records its rows
  and reason in the lineage, and `data inspect --result` recomputes it. Python: `create_temporal_plan(...,
  increments=..., counter_resets=...)`.
- `data compose` reads ordinary exports of one source that differ from file to file, each by a recorded option (Python:
  the same names on `compose_sources`, with `rename` as a mapping):
  - `--rename OLD NEW` reads a column that a file spells differently, and inputs may order the same columns differently.
    A mismatch names the columns; its advice was to pass identical headers without editing the files.
  - `--sample-id-reading number|text` says whether `0049`, `49` and `49.0` are one series. Without it, such identifiers
    are asked about (`ENTITY_SPELLING_UNDECLARED`); they became separate series without a notice.
  - `--repeated-hour in-order` tells apart the two passes of an hour that the clock repeats, and reports how many rows it
    had to assume. The passes are followed from one file to the next. Without it, such an hour is asked about
    (`REPEATED_HOUR_UNDECLARED`); it was refused.
  - `--frequency 1h` adds a row with empty cells for each time that a series skips, on sources beyond the 100,000 rows
    of a temporal plan.
- `data plan --split-policy chronological` divides several series at the same two times, so none trains on a period in
  which another is tested; it was refused. `entity_chronological` divides each series over its own time, where such periods
  can overlap. Series that share their clock get the same rows from both. A forecasting plan asks about series without a
  complete training window (`UNTRAINED_SERIES_UNDECLARED`): `--untrained-series test-only|leave-out` answers.
  With `test-only`, nothing is fitted or selected on the earlier rows of these series.
  The cutoffs, and the series that a role goes without, are in the preview and in `data.shared_split`. Python:
  `create_ingestion_plan(..., untrained_series=...)`.
- Classification and clustering manifests take `start_times`, the real start of each window. With it, all timelines are cut at
  the same two times, and interval blocks follow the clock. The plan records `cutoffs`, `timelines_without_windows` and, for a
  supplied split, `period_overlap`: the timelines that are fitted or validated while another is tested. Timelines may differ in
  their sampling step. Readings that are not regular need `end_times` too, the time of each window's last row. Manifests without
  `start_times` give the same plans as before.
- `evaluation.anomaly_bootstrap.period_overlap` names the entities of an anomaly manifest that are trained or validated while
  another is tested. All entities share one threshold and one selected detector. They are chosen on validation scores, which
  depend on what each detector was trained on.
- Anomaly manifests take a `time_grid` in every mode. With one anomaly per series, the earlier series then choose the detector
  and the later ones test it. It was refused there, and without it the series are still assigned at random.
- `data compose --duplicate-policy keep-first|keep-last` keeps one whole row of each repeated time of a declared series,
  with the meaning it has on `data temporal plan` and `data reshape plan`, and records the others under `discarded`. A
  source with repeated times and a value or clock reading to declare could not be prepared before. The question
  `ENTITY_UNDECLARED`, and `ENTITY_AMBIGUOUS` when few times repeat, offer both policies. Python: `compose_sources(..., duplicate_policy=...)`.
- `PLAN_OPTIONS_INVALID` (usage) refuses incompatible plan options, such as `--rows-are-time` with `--timestamp`, a
  covariate declared twice, covariates outside forecasting or a duration without a clock, which were reasonless errors.

### Changed
- Mixed boolean spellings on one side of the vocabulary (`Yes`, `TRUE`, `y` against `no`, `FALSE`, `n`) are one
  candidate reading listing every spelling. Boolean text in the account now has the `default` origin.
- A declared anomaly label written as text has its reading asked, since events are read as 1 or 0.
- A text column in `data plan --features` is refused with `ARRAY_VALUES_INVALID`, `check: numeric`, naming the column,
  in every task but forecasting with repeated values, and as a forecast target; it used to fail with a raw parse error.
- The `CLOCK_UNDECLARED` choice that rows are in time order sets `--rows-are-time` instead of `--split-policy row_order`.
- Modules moved into subpackages (`contracts`, `profiling`, `metadata`, `temporal`, `tabular`, `preparation`). The flat
  `ai4ts.data_protocols.<module>` paths still import but emit a `DeprecationWarning` naming the new path; the names
  exported from `ai4ts.data_protocols` are unchanged.
- `data inspect FILE` reports a column account: each column's role and its origin (`declared`, `structural` or
  `default`), candidate clock and value readings with the ranges they give, and the questions still open. A record index
  is excluded only when consecutive row numbers and an index-like name agree.
- Plans that are not ready store their open questions and structured diagnostics in the plan file; ready plans gain no
  keys, so saved ready plans keep validating.
- Supplied task states, scalers and window registries are validated before use, and contradictory or misindexed
  registries are refused (`DECLARATION_INVALID`) instead of silently dropping or moving values.
- Service, account and settings JSON output publishes only local facts: no session IDs, keys, URLs, emails or remote
  text. `login --json` shows the verification code only on your terminal and is refused without one. HTTP 415 from the
  service is reported as `SERVICE_MEDIA_UNSUPPORTED`.
- Human output prints each error together with its own fix.
- `tomlkit` is a new required dependency.

### Fixed
- `data profile` no longer lists a measurement or a counter whose values hardly repeat as a possible series identifier.
  A cumulative counter now shows its counter hint instead.
- Composing and checking a table of several series that share their times is about ten times faster: each distinct time is
  read once. A composition of a million rows took as long to check as the check may take.
- A CSV whose first column has no name, as pandas writes an index, is read by `data compose` and `data plan` as
  `Unnamed: 0`, the name the other commands already used, instead of being refused.
- The refusal of series too short for one forecast window and its horizon names every such series (up to 20), and offers to
  leave them out or forecast them apart.
- A stopped check of a saved result no longer advises an output directory and a time limit that a check does not have.
- `data temporal plan` and `data reshape plan` no longer ask which column separates the series when `--duplicate-policy`
  already settles the repeated times of a single series.
- `--window-phase aligned` places the windows of all series on one grid of times. A series that starts later counted the
  stride from its own first record, so forecast origins of different series did not meet, and block bootstrap intervals
  were refused as `DEPENDENCE_GRID_INVALID`. That refusal now names the command that puts such clocks on one grid.
- A numeric feature with some words, such as `sensor off`, is refused in every `data plan` task with those words and the
  reading that declares them missing; imputation and anomaly detection advised leaving the measurement out.
- A text column among the features of `data temporal plan` or `analyze plan` is called text and to be left out, instead of
  an unreadable cell to repair, and a feature that a temporal result does not hold is named.
- The refusal of a declared `--block` with fewer than 20 complete blocks no longer advises a shorter block without its
  cost.
- CLI refusals identify missing columns, invalid training classes, cluster counts and anomaly rates, and point option errors to command help.
- An anomaly, classification or clustering source that is not the expected JSON manifest, or whose arrays or labels do
  not match it, is refused as `DECLARATION_INVALID` with the format to write. Before, a CSV gave a bare JSON decoding
  error, a missing field gave only its name, and a CSV named as an array gave NumPy's advice to unpickle it. Anomaly
  roles that do not match the mode move from `COLUMN_ROLES_INVALID` to this reason.
- `prepare_for_pypots` no longer fails with `ModuleNotFoundError` when `benchpots` is not installed; its artificial
  masks are unchanged and it no longer touches the global NumPy random state.
- Malformed CSV input (for example NUL bytes) raises `ValueError` on Python 3.10, as on later versions.
- Offset-free timestamps next to offset timestamps are read as UTC on pandas 2, so regular data is no longer rejected as
  irregular.
- Hour-only and basic ISO offsets (`2024-01-01T01Z`, `+0800`) and a date and time separated by spaces are read as
  offset-aware; an aware clock with several offsets is ordered by its UTC instants.
- Cadence inference keeps the native time resolution, so daily dates outside 1677 to 2262 work.
- A plan refused for an irregular clock says which kind it is: rows absent from a regular step, with the step and their
  number, a calendar step such as a month, or uneven times. Each has its own advice; before, all had the same. Months are
  recognised in local time, by their first or last days, and with some months absent.
- An unknown time zone name, a time in an hour that the declared zone skips, and a `--record-output` file that exists are
  refused with that reason.
- A forecasting plan whose training rows hold no observed target value is blocked.
- Numeric-looking entity identifiers are read as text throughout evaluation, so their plans no longer fail with
  `EVALUATION_POSITIONS_MISMATCH`.
- Forecast backtests with confirmed units are no longer refused as a task state and units mismatch.
- A failed temporal, reshape or merge worker reports its exit code and last error line instead of a JSON decode error.
- `analyze plan --scope-plan` with a file that is not an ingestion plan is refused as `PLAN_KIND_MISMATCH` instead of a
  bare error.
- Saved records, bundles and receipts with missing or wrongly typed fields are refused as `ANALYSIS_RECORD_INVALID`
  naming the field, instead of failing with an internal error.
