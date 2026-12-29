# Forecasting evaluation

The forecast protocol decides how a forecast is scored, so that two methods are compared on the same footing and
anyone can recompute the result later.

## What the protocol fixes

`ai4ts.evaluation.FORECAST_PROTOCOL_VERSION` names the protocol. The current version is 1.

The protocol fixes:

- the positions where forecasts are scored, and their truth;
- the units of scoring, which are the original target units;
- the metrics and how they are aggregated;
- the rule that picks a method on validation data;
- the paired bootstrap that puts an interval on a comparison;
- the receipts and the test access ledger that let a run be verified.

Selection uses the validation role only. The test role is opened once, and the ledger records each opening.

## Inputs and preparation

The protocol starts from a ready AI4TS forecasting plan and the source CSV that the plan was made from.

- `evaluation.positions.build_positions(source, plan, role)` checks the plan against the source and returns the
  positions for role `val` or `test`. Any other role is refused.
- The positions carry the ordered keys (`frame`), the truth array (`truth`), the mask of observed truth (`mask`) and a
  SHA-256 digest of the keys with their truth (`sha256`).
- Building positions does not train a model or fit a scaler.
- A window mapping that differs from the plan is refused as `EVALUATION_POSITIONS_MISMATCH`. A held-out window without
  its full horizon, or a role with no observed truth at all, is refused as `FORECAST_WINDOWS_MISSING`.

Forecasts are scored in original target units. If a model predicts in scaled units, convert its output first with
`evaluation.scoring.raw_forecasts(values, prepared)`. It applies the inverse of the target transform recorded in the
prepared data.

## Windows and positions

A **position** is one target value at one horizon step after one forecast origin. The **forecast origin** is the last
row of a window's input. The plan's window size, horizon, stride and phase decide the windows.

- **Key:** each position has a unique `(entity, origin_row, horizon, target)` key. Duplicate keys are refused.
- **Rows:** `origin_row` and `target_row` are zero-based row numbers in the source CSV.
- **Horizon:** `horizon` starts at 1.
- **Targets:** targets follow the plan's order.
- **Order:** the canonical order is registry window, then horizon, then target.
- **Unscored positions:** a position whose truth is blank is not scored. Every other position is **scorable**.

Bind predictions to the positions in one of two ways:

- `evaluation.tables.prediction_table(positions, values)` takes a raw-unit array shaped `(windows, horizons, targets)`
  in canonical order.
- `evaluation.tables.prediction_table_from_rows(positions, rows)` takes a DataFrame with the four key columns and a
  `prediction` column, and an optional `fallback` column. Rows may arrive in any order, for example from separate
  per-entity forecasts. Each key must appear exactly once.

Predictions must be finite at every scorable position. A table can also carry a **fallback code** for each position,
which records where the prediction came from:

| Code | Source of the prediction |
| --- | --- |
| 0 | The method itself |
| 1 (`FALLBACK_REFERENCE`) | A reference forecast |
| 2 (`FALLBACK_ENTITY_MEAN`) | The entity's training mean |
| 3 (`FALLBACK_GLOBAL_MEAN`) | The global training mean |

## Scoring and metrics

The protocol scores absolute errors in original units.

- **Micro average:** the mean over all scored positions pooled together.
- **Macro average:** the mean of the per-entity scores, so each entity with at least one scored position counts
  equally.

`evaluation.scoring.score(table, positions, rmse=False, persistence=None, training_means=False)` returns:

- `metrics`, with `macro_mae`, `micro_mae`, `per_entity` and `per_horizon`. Each group reports `mae` and
  `scored_positions`. A group with no scored position reports a null `mae`.
- With `rmse=True`, also `macro_rmse`, `micro_rmse` and an `rmse` per group.
- With a `persistence` table, `skill` for each aggregate: 1 minus the method's error divided by the persistence error.
  Skill is null when the persistence error is zero.
- With fallback codes, `fallback_count` and `scored_fallback_count`. With `training_means=True`, also the counts that
  used the entity mean and the global mean (`entity_mean_count`, `cold_start_count` and their scored versions).

`evaluation.scoring.forecast_selection_winner(rows, metric, tie_margin=0)` picks the method on validation scores. The
metric is one of `FORECAST_SELECTION_METRICS`: `macro_mae`, `micro_mae`, `macro_rmse` or `micro_rmse`. Every method
within `tie_margin` of the best score counts as tied. Among tied methods, the one with the fewest parameters wins, then
the one with the lower score. A run that records no selection metric uses `macro_mae`.

`evaluation.scoring.test_report` scores every method on the test role with RMSE. It also reports:

- `negative_forecast_share`, the share of negative forecasts for targets that were never negative in training;
- for each baseline, the selected method's `skill`, its `macro_mae_difference` (selected minus baseline) and the
  bootstrap interval.

## Intervals

The protocol puts a **paired moving-block bootstrap** interval on the difference between the selected method and each
baseline. *Paired* means both methods are resampled with the same draws. A *block* is a run of consecutive forecast
origins, which keeps nearby, dependent errors together.

### The timeline

`evaluation.positions.forecast_bootstrap_grid` places the test forecast origins on one shared timeline.

- With a timestamp column, each origin takes its timestamp. On a regular clock, one step is the plan's interval times
  the window stride, and gaps keep their place. Without a regular clock, each distinct origin time is one step.
- Without a timestamp column, the run must hold one entity. Row k of one entity is not the same moment as row k of
  another, so several entities are refused as `DEPENDENCE_GRID_INVALID`.

### The block length

- **Declared block:** a positive number of origins, or a duration such as `7d` on a regular clock. A duration is
  converted to origins and rounded up (`evaluation.scoring.block_steps`). Anything else is refused as
  `BOOTSTRAP_BLOCK_INVALID`.
- **Default block** (`evaluation.scoring.forecast_block`): the larger of the horizon and the cube root of the test span,
  both in time steps, rounded up to whole seasons if at least 20 blocks still fit. The origins that cover this time make
  the block, so the stride does not change how long a block lasts. The run records the inputs of this rule as
  `block_rule`, in steps.
- Without a timestamp column, a default block needs rows confirmed in time order by a `chronological`, `row_order` or
  `entity_chronological` split. Otherwise it is refused as `BOOTSTRAP_BLOCK_REQUIRED`.
- **Fewer than 20 complete blocks** in the test span give no interval. The settings then hold `"scheme": null` and the
  `reason`, which names a finer stride when that alone would leave enough. Each comparison counts, in place of the
  interval, the `blocks` with scored targets and the `blocks_won`, those in which the selected method had the smaller
  mean error. The last block keeps the rest of the test span.
- **Empty blocks do not count.** When fewer than 20 blocks hold scored targets, for example because a sensor was off for
  most of the test, the comparison also gives `blocks` and `blocks_won` in place of the interval.

### Each replicate

1. Draw block starts uniformly with replacement until the blocks cover the test span. The last block is cut to fit.
2. For each entity, sum the error differences (selected minus baseline) and the scored positions in the drawn blocks.
3. Divide to get each entity's mean difference, then average over the entities that have positions in the draw.

The interval is the 2.5th and 97.5th percentiles of the replicates (`interval_95`), with the number of usable replicates
(`valid_replicates`). A negative difference favours the selected method. The draws use the run's seed. Runs recorded
before shared time blocks keep their original per-entity draw when they are verified.

## Verification

`evaluation.verification.verify_score` recomputes one saved score from its prediction table and truth.

`evaluation.verification.verify_run(output)` checks a whole run directory without model checkpoints. Hold the run lock
while it runs. It:

1. authenticates the manifest, the source and the plan by their SHA-256 digests;
2. checks the digest of every recorded artifact;
3. rebuilds the validation positions and recomputes every baseline, candidate and trial score, the best trial, the
   winner and the selection status;
4. if a confirmatory test exists, rebuilds the test positions and recomputes the test report, including the bootstrap
   settings and intervals.

Any difference stops verification with a refusal that names the field. An optional `reference_tables` factory also
recomputes the baseline forecasts.

### The test access ledger

The ledger in `manifest.json` records every opening of the test role.

1. `evaluation.receipts.begin_test` records the attempt as started before held-out targets are opened.
2. The caller builds the test positions and scores the frozen selection.
3. `evaluation.receipts.complete_test` seals the test artifacts by their digests. `fail_test` records a failed attempt.

Hold the run lock from `begin_test` to `complete_test`. An attempt runs in one of three modes:

- `first`: the first opening of the test role.
- `retry`: allowed only after an earlier attempt failed before producing metrics.
- `exploratory`: allowed only after the test was used, and only with a reason. It writes to `.test-attempts/<number>/`
  and never replaces the confirmatory result.

A second confirmatory attempt is refused as `TEST_ALREADY_USED`.

## Files the protocol writes

`evaluation.tables.write_tables(path, positions, {method: table})` writes a prediction table as UTF-8 CSV. It returns a
**table receipt** with the protocol `version`, the digest of the positions with truth (`positions_sha256`) and the
digest of the whole file (`table_sha256`). `evaluation.tables.read_tables(path, positions, methods, receipt=receipt)`
checks the receipt, the keys and the truth before it returns the tables.

The prediction table has these columns, in this order:

| Column | Content |
| --- | --- |
| `entity` | Entity identifier |
| `origin_row` | Zero-based source row of the forecast origin |
| `target_row` | Zero-based source row of the target |
| `origin_time` | Origin timestamp, blank without a timestamp column |
| `target_time` | Target timestamp, blank without a timestamp column |
| `horizon` | Horizon step, from 1 |
| `target` | Target column name |
| `horizon_seconds` | Seconds from origin to target, present only with a timestamp column |
| `truth` | Observed value in original units, blank when unscored |
| `<method>` | One column of raw-unit predictions per method |
| `<method>__fallback` | Optional fallback codes for that method |

A backtest run directory holds these files:

| File | Content |
| --- | --- |
| `manifest.json` | The ledger, the digest of every artifact and the table receipts under `forecast_protocol` |
| `run.json`, `plan.json` | The run settings and the bound plan |
| `selection.json` | Validation scores, the selection rule and the selected method |
| `val_registry.json`, `val_forecasts.csv` | The validation windows and prediction table |
| `candidates/<method>/result.json` | Each trained candidate's validation result |
| `test_registry.json`, `test_forecasts.csv`, `test.json` | The sealed test windows, prediction table and report |

The program that runs the backtest writes these files. It uses `write_tables` for the prediction tables and
`evaluation.receipts.write_manifest` for the manifest.
