# Anomaly detection evaluation

The anomaly protocol scores the continuous anomaly scores of each method against binary labels.

## What the protocol fixes

`ai4ts.evaluation.ANOMALY_PROTOCOL_VERSION` names the protocol. The current version is 2.

The protocol fixes:

- which arrays each role reads, bound by their SHA-256 digests;
- how entities are assigned to validation and test;
- the threshold rule, chosen on validation and frozen for test;
- the point, event and single-anomaly metrics;
- the paired bootstrap that puts an interval on a comparison;
- the receipts that let a run be verified.

A higher score means stronger evidence of an anomaly.

## Inputs and preparation

The source is a JSON manifest with `mode` and `entities` fields. Each entity maps role names to NumPy array
references.

- **Reference:** each reference has a `path` (absolute, or relative to the manifest), a `rows` count and the lowercase
  hexadecimal `sha256` of the array file. The protocol checks the digest and the row count before it uses an array.
- **Observations:** real numeric arrays shaped `[row, feature]`. Training and evaluation arrays must have the same
  features. Give a feature the same position in every entity, because entities may share one detector. Infinite values are refused. A value may be missing, but every feature needs at least one training value,
  and every evaluation row needs at least one observed feature.
- **Truth:** one binary label (0 or 1) per row.

For example, a pump with point labels needs this manifest. Add one entry under `entities` for each further pump.

```json
{
  "mode": "point",
  "entities": {
    "pump-1": {
      "train": {"path": "pump-1-train.npy", "rows": 5000, "sha256": "..."},
      "val": {"path": "pump-1-val.npy", "rows": 1000, "sha256": "..."},
      "val_truth": {"path": "pump-1-val-truth.npy", "rows": 1000, "sha256": "..."},
      "test": {"path": "pump-1-test.npy", "rows": 1000, "sha256": "..."},
      "test_truth": {"path": "pump-1-test-truth.npy", "rows": 1000, "sha256": "..."}
    }
  }
}
```

A source that does not follow this format is refused as `DECLARATION_INVALID`, and the fix states the format.

Each mode needs its own roles:

| Mode | Required roles | Optional roles |
| --- | --- | --- |
| `point` | `train`, `val`, `val_truth`, `test`, `test_truth` | `train_truth`, `time_grid` |
| `single` | `train`, `test`, `test_truth` | `time_grid` |
| `unlabelled` | `train`, `val` | `time_grid` |

- **`point`:** the labelled tail of each entity is split in time order, and the producer supplies the role files in
  source order. Validation and test use the same training segment.
- **`single`:** each series trains on its own `train` array, and its `test_truth` holds exactly one contiguous anomaly.
  The protocol needs at least two series. A seeded permutation of the sorted entity names assigns the first half to
  validation and the rest to test. With a `time_grid`, the series whose `test` part starts earlier go to validation, and
  the permutation decides between equal times only.
- **`unlabelled`:** there is no test role and no accuracy. The protocol ranks scores instead.

A `time_grid` holds the real times of an entity's rows, in the order of its `train`, `val` and `test` roles. Give it for
every entity or for none, either as `timestamps` or as `start` with `cadence_seconds`. The timestamps must strictly
increase. They need not be regular.

One threshold and one detector are chosen on the validation scores of all entities, and a neural detector may be trained
on all of them as well. So in point mode, cut all entities at the same times: no entity may be trained or validated in
the period in which another is tested.
`evaluation.anomaly_bootstrap.period_overlap(entities, plan)` names the entities for which this fails. In single mode
these are the validation series with any row in the period of a tested series' `test` part. It returns None without
`time_grid`, because the times are then unknown.

`evaluation.anomaly.build_plan(source, seed=2024, seasonal_period=None, quantile=None, anomaly_rate=None)` freezes the
source digest, the role assignments, the threshold rule and the optional seasonal period in observation steps (at least
2). A threshold `quantile` between 0 and 1 needs point labels. An expected `anomaly_rate` in (0, 1] needs unlabelled
data.

`evaluation.anomaly.build_positions(source, plan, role)` replays the plan from the source and refuses a plan that
differs as `PLAN_CHANGED`. It loads only the requested role, and returns the positions and the candidate inputs
separately, so truth never reaches a candidate.

## Rows and keys

Each scored row has the key `(entity, time_row)`. `time_row` is zero-based and counts across the training rows and the
later roles of that entity. In point mode, test rows follow the validation rows. Score rows may arrive in any order and
are put in canonical order before scoring.

## Scoring and metrics

`evaluation.anomaly.score(table, positions, threshold=None)` scores point or single-anomaly labels. Unlabelled data has
no accuracy.

### Point labels

Point scoring pools all entities of the role.

- **Threshold:** on validation, the threshold is the score with the highest point F1. When several thresholds tie, the
  highest one wins. If the plan sets a quantile, the threshold is that quantile of the validation scores instead. Test
  scoring needs the frozen validation threshold, and is refused as `VALIDATION_THRESHOLD_MISSING` without it.
- **Flags:** a row whose score is at or above the threshold is flagged. The same threshold drives every F-score on test.
- **Events:** a contiguous run of true labels is one **event**. An event counts as detected when any of its rows is
  flagged. A contiguous run of flags that touches no event counts as one false alarm. Events and false alarms stop at
  entity and role boundaries.
- **PR-AUC:** the area under the precision-recall curve over all thresholds, by trapezoidal integration from recall 0
  at precision 1. PR-AUC is null when there are no positives.

Version 2 reports `threshold`, `point_pr_auc`, `point_f1`, `points`, `positive_points`, `events` and
`composite_f1`. The **composite F1** (Garg et al., 2021) is the event-level headline. It is the harmonic mean of point
precision and event recall, and it is zero when both are zero. A long alarm pays a precision penalty for every normal
row it flags. The earlier event metrics appear as `legacy_event_f1` and `legacy_event_pr_auc`.

Version 1 plans and sealed receipts still verify with their original table version and the metric keys `event_f1` and
`event_pr_auc`.

The PyPOTS anomaly backtest selects the method with the highest validation point PR-AUC, and breaks ties by point F1.
For single anomalies it selects on top-1 accuracy. It selects no method for unlabelled data.

### Single anomaly

Each series contributes one hit or miss. The protocol takes the earliest maximum score in the series. It counts a hit
when that row lies strictly between the anomaly start minus the tolerance and the anomaly end plus the tolerance. The
tolerance is the larger of 100 and the anomaly's length, ends included. This is the UCR archive rule. The result
reports `top1_accuracy`, the `hits` per series and the number of `series`.

### Unlabelled ranking

`evaluation.anomaly.rank_csv` ranks each entity's scores from highest to lowest. Ties keep source order, so the
earliest row ranks first. With an expected rate, the first `ceil(rate × rows)` rows of each entity are flagged.

## Intervals

The protocol puts a **paired bootstrap** interval on the difference between the selected method and each comparator.
*Paired* means both methods are resampled with the same draws. The comparators are the fit-free methods when the run
has any, and otherwise every other evaluated method. `evaluation.anomaly_bootstrap.plan_bootstrap` fixes the settings
without reading test labels. The default is 1,000 replicates, and the draws use the plan's seed.

### Point labels

Point-label intervals need a declared dependence structure. Declare exactly one of:

- **A common time grid:** a `time_grid` for every entity. Blocks then run over shared time.
- **Independent entities:** `independent_entities=True`. Each entity is then resampled in its own blocks.

Declaring both is refused as `DEPENDENCE_GRID_INVALID`. Declaring neither produces no interval. The run records that
the time grid and entity independence were not declared.

- **Declared block:** a positive number of observations, or a duration on a regular clock. It must be at least the
  longest labelled event before test, or it is refused as `BOOTSTRAP_BLOCK_INVALID`.
- **Default block:** the larger of that longest pretest event and the cube root of the test span, rounded up. An event
  that a block splits would break the dependence the event carries. The run records the inputs of this rule as
  `block_rule`.
- The longest pretest event comes from `val_truth`, and from `train_truth` too when it is given.
- Fewer than 20 complete blocks in the test span produce no interval, and the run records the reason.

Each replicate rescores the drawn rows at the frozen validation thresholds. The interval covers every reported F1 and
PR-AUC metric. The report also records `longest_test_event`.

### Single anomaly

Single-anomaly intervals resample whole test series with replacement and compare top-1 hit rates. Fewer than 20 test
series produce no interval, and the run records the reason. A block or an
independence declaration does not apply here and is refused as `BOOTSTRAP_OPTIONS_INVALID`.

Unlabelled data has no interval.

Each interval is the 2.5th and 97.5th percentiles of the replicates (`interval_95`), with the number of usable
replicates (`valid_replicates`). A positive difference favours the selected method.

## Verification

`evaluation.anomaly.verify_run(output)` checks a run directory without models. It:

1. authenticates the manifest, the source and the plan by their SHA-256 digests, and checks every artifact digest;
2. replays the plan and rebuilds the positions for each role;
3. reads each score table against its receipt;
4. recomputes every validation score and threshold, then every test score at the frozen thresholds;
5. recomputes the bootstrap settings and intervals for the test role;
6. for unlabelled data, rebuilds the ranking and compares its digest.

Test access uses the same ledger as the [forecast protocol](forecast-evaluation.md#the-test-access-ledger).

## Files the protocol writes

The score table is UTF-8 CSV with these columns:

| Column | Content |
| --- | --- |
| `entity` | Entity name |
| `time_row` | Zero-based row across training and later roles |
| `truth` | Binary label, blank for unlabelled data |
| `<method>` | One column of numeric anomaly scores per method |

The ranking file has the columns `entity`, `time_row`, `score`, `rank`, `flagged` (only with an expected rate) and
`method`.

A backtest run directory holds these files:

| File | Content |
| --- | --- |
| `manifest.json` | The ledger, the digest of every artifact and the table receipts under `anomaly_protocol` |
| `run.json`, `plan.json` | The run settings, including the bootstrap settings, and the bound plan |
| `selection.json` | The plan, validation metrics and thresholds, and the selected method |
| `val_anomaly_scores.csv` | The validation score table |
| `ranks.csv` | The ranking, for unlabelled data |
| `test_anomaly_scores.csv`, `test.json` | The sealed test score table and report |

The program that runs the backtest writes these files. It uses `evaluation.tables.write_tables` for the score tables
and `evaluation.anomaly.rank_csv` for the ranking.
