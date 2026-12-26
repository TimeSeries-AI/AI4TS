# Imputation evaluation

The imputation protocol hides observed values, asks each method to fill them in, and scores the filled values against
the hidden truth.

## What the protocol fixes

`ai4ts.evaluation.IMPUTATION_PROTOCOL_VERSION` names the protocol. The current version is 1.

The protocol fixes:

- which observed values are hidden, from a recorded seed, pattern and rate;
- the scaler that standardizes errors, fitted on training rows only;
- the metrics, in original units and standardized;
- the paired bootstrap that puts an interval on a comparison;
- the receipts that let a run be verified.

A **holdout cell** is one observed value of one feature at one source row that the protocol hides and later scores.

## Inputs and preparation

The protocol starts from a ready AI4TS imputation plan and the source CSV that the plan was made from.

- `evaluation.imputation.prepare_training(source, plan)` returns the training windows without any hidden values, and a
  standard-v1 scaler fitted only to real training rows. Padding never enters the fit.
- `evaluation.imputation.build_positions(source, plan, role)` returns two things for role `val` or `test`: the
  positions, and the role's windows in original units with the holdout cells set to missing. Any other role is refused.
- Give candidates only those masked windows. Never pass the position truth to candidate inference.

## Masking

`build_positions` takes the rate and seed from the plan unless you pass `rate` and `seed`. The rate must lie strictly
between 0 and 1, and the seed must be an unsigned 32-bit integer. Only observed cells inside the role's rows can be
hidden. Natural gaps and padding are never hidden and never scored.

- **Points** (`pattern="points"`, the default) hide single cells. The draw matches standard-v1: each role derives its
  own seed from the plan seed, and each observed cell is hidden with probability equal to the rate.
- **Blocks** (`pattern="blocks"` with a positive `block_length`) hide runs of one feature over consecutive observed
  rows of one entity. Runs are chosen before windows are cut, so a block can cross a window boundary. The number of
  blocks is the observed cell count times the rate, divided by the block length and rounded, with at least one. Blocks
  are tried in a seeded random order and skipped where they would overlap an earlier block. Gaps that break a series
  into short runs can leave room for fewer blocks, so the realized rate can fall below the target.

A role in which nothing can be hidden is refused. The positions record the settings (`role`, `rate`, `pattern`,
`block_length`, `seed`) and the counts of `observed`, `held_out`, `natural_missing` and `padding` cells. Natural gaps
and padding are counted separately.

### Causal context

By default the context is `retrospective`: a method may read the whole window around a holdout cell. With
`context="causal"`, each target may use only readings at or before its row, minus an optional `delay` in rows.

- `evaluation.imputation.build_causal_queries` builds one query window per target row. The query ends at the target
  row, hides every holdout cell, and hides readings within `delay` rows of its end.
- `evaluation.imputation.check_causal_queries` checks those three conditions. A query that holds a hidden reading is
  refused as `HELDOUT_READING_UNSAFE`.
- Both contexts use version 1. The table and receipt record `context` and `delay`.

## Scoring and metrics

Bind predictions to the positions before scoring:

- `positions.from_windows(values)` takes predictions shaped like the role's windows and picks the holdout cells.
- `positions.from_queries(predictions)` takes causal query predictions and picks each target from the last step of
  its query.
- `evaluation.tables.prediction_table(positions, values)` binds those values. `prediction_table_from_rows` aligns a
  DataFrame keyed by `entity`, `time_row` and `feature` in any row order. Each key must appear exactly once, and every
  prediction must be finite.

`evaluation.imputation.score(table, positions, scaler)` returns:

- `per_feature`: MAE and RMSE in original units, with the number of scored cells.
- `pooled_standardized_mae`: each absolute error is divided by its feature's training standard deviation from the
  scaler, and every holdout cell counts equally.
- `per_entity`: standardized MAE and RMSE for each entity, with counts.
- `entity_aggregation`: the **macro** average gives each entity with scored cells equal weight. The **micro** average
  pools all cells.

## Intervals

The protocol puts a **paired moving-block bootstrap** interval on the difference between the selected method and every
other evaluated method. *Paired* means both methods are resampled with the same draws. A *block* is a run of
consecutive observations on the test timeline, which keeps nearby, dependent errors together.

`evaluation.imputation_bootstrap.plan_bootstrap` fixes the settings from the plan's ordering columns, without reading
measurements.

- **Timeline:** with a timestamp column, test rows sit on a time grid. On a regular clock, gaps keep their place.
  Without a timestamp column, the run must hold one entity, and several entities are refused as
  `DEPENDENCE_GRID_INVALID`.
- **Declared block:** a positive number of observations, or a duration such as `7d` on a regular clock, rounded up to
  whole observations. Anything else is refused as `BOOTSTRAP_BLOCK_INVALID`.
- **Default block:** the larger of the window size and the cube root of the test span, rounded up. A model reads whole
  windows, so errors inside one window share their context. The run records the inputs of this rule as `block_rule`.
- Without a timestamp column, a default block needs rows confirmed in time order by a time-ordered split. Otherwise it
  is refused as `BOOTSTRAP_BLOCK_REQUIRED`.
- **Fewer than 20 complete blocks** in the test span give no interval. The settings then hold `"scheme": null` and the
  `reason`. Each comparison counts, in place of the interval, the `blocks` with scored cells and the `blocks_won`, those
  in which the selected method had the smaller mean error. The last block keeps the rest of the test span. A column with
  scored cells in fewer than 20 blocks is reported in the same way.
- The default is 1,000 replicates. The draws use the run's seed.

`evaluation.imputation_bootstrap.paired_intervals` compares standardized absolute errors at the shared holdout cells.
Each replicate draws blocks of the timeline and computes mean differences (selected minus other) with the weights of the
scores: `macro_mae` averages the entities that have cells in the draw, `micro_mae` pools all cells as `pooled_standardized_mae`
does, and `per_feature` holds one difference for each feature. So the interval that judges a selection is the one with
the weights of its metric. A selection by RMSE has no interval of its own. Each interval is the 2.5th and 97.5th percentiles of the replicates (`interval_95`),
with the number of usable replicates (`valid_replicates`). A negative difference favours the selected method.

## Verification

`evaluation.imputation.verify_run(output)` checks a run directory without models. It:

1. authenticates the manifest, the source and the plan by their SHA-256 digests, and checks every artifact digest;
2. refits the training scaler and compares its digest;
3. regenerates the validation and test positions from the recorded holdout settings, and compares the settings and
   counts;
4. reads each prediction table against its receipt and recomputes every score;
5. for causal runs, rebuilds and checks the queries;
6. recomputes the bootstrap settings and intervals for the test role.

Test access uses the same ledger as the [forecast protocol](forecast-evaluation.md#the-test-access-ledger): the
ledger records the attempt before the test role is prepared, and a repeat needs an explicit retry or exploratory mode.

## Files the protocol writes

`evaluation.tables.write_tables(path, positions, {method: table})` writes a prediction table as UTF-8 CSV. Stored
tables use canonical window order, and the returned receipt binds the exact bytes. The receipt holds the table version,
the digest of the positions with their settings and truth (`positions_sha256`), and the digest of the file
(`table_sha256`).

The prediction table has these columns:

| Column | Content |
| --- | --- |
| `entity` | Entity identifier |
| `time_row` | Zero-based row in the source CSV |
| `feature` | Feature column name |
| `truth` | Hidden observed value in original units |
| `<method>` | One column of predictions in original units per method |

A backtest run directory holds these files:

| File | Content |
| --- | --- |
| `manifest.json` | The ledger, the digest of every artifact and the table receipts under `imputation_protocol` |
| `run.json`, `plan.json` | The run settings, including the holdout and bootstrap settings, and the bound plan |
| `selection.json` | Holdout settings, counts, the scaler digest, validation scores and the selected method |
| `val_imputations.csv` | The validation prediction table |
| `test_imputations.csv`, `test.json` | The sealed test prediction table and report |

The program that runs the backtest writes these files. It uses `write_tables` for the prediction tables.
