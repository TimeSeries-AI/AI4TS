# Classification evaluation

Use only `values`, `labels`, `sample_ids`, `entities`, `split`, `timelines`, `starts`, `start_times` and `end_times` in
the sample manifest. Unknown fields are refused.

The classification protocol scores predicted classes for fixed-shape samples against their labels.

## What the protocol fixes

`ai4ts.evaluation.CLASSIFICATION_PROTOCOL_VERSION` names the protocol. The current version is 1. The functions live in
`ai4ts.evaluation.samples`, which classification shares with clustering.

The protocol fixes:

- which samples go to training, validation and test, from a recorded seed;
- the class codes, taken from the training labels;
- the metrics;
- the paired bootstrap and the dependence structure it needs;
- the receipts that let a run be verified.

A **sample** is one window of measurements shaped `(time, feature)` with one label.

## Inputs and preparation

The source is a JSON manifest with these fields, each with one entry per sample:

| Field | Content |
| --- | --- |
| `values` | Required. Path of an NPY file, relative to the manifest, shaped `(sample, time, feature)` |
| `labels` | Required for classification. All integers, or all nonempty strings |
| `sample_ids` | Optional unique, nonempty string IDs. The default is the sample's position, `"0"`, `"1"` and so on |
| `entities` | Optional entity of each sample, such as the sensor or building it came from |
| `split` | Optional supplied split, holding `train` and `test` only |
| `timelines`, `starts` | Optional **window provenance**: each window's source timeline and start, in sampling steps |
| `start_times` | Optional real start of each window with provenance, as ISO 8601 text |
| `end_times` | Optional time of each window's last row, for readings that are not regular. It needs `start_times` |

The values file holds a nonempty array of real numbers. Give `timelines` and `starts` together or not at all.

**Real times.** A split needs to know when each window ends:

- With `start_times` alone, each timeline must be regular: its start times advance evenly with its `starts`. Timelines
  may differ in their sampling step.
- With `end_times`, readings may come at any time. Both columns must follow the order of `starts`, and windows overlap
  in time exactly where they overlap in position.

Anything else is refused as `DEPENDENCE_GRID_INVALID`. The times place windows in roles and in interval blocks. A model
still sees rows only: add the time since the last reading as a feature when the gaps carry meaning.

Measurements may use NaN for missing values. Infinite values are refused when a role is loaded.
A source that does not follow this format is refused as `DECLARATION_INVALID`, and the fix states the format.

`evaluation.samples.create_plan(source, "classification", seed=2024, validation_fraction=0.2, test_fraction=0.2,
embargo=None)` binds the source and its values file by their SHA-256 digests and assigns every sample to one role.
Both fractions must lie strictly between 0 and 1, or the plan is refused as `SPLIT_DECLARATION_INVALID`. The validation
fraction applies to the samples left after the test role is drawn.

- **Classes:** the plan's `classes` are the sorted training labels. A label's **class code** is its position in that
  list.
- Training must hold at least two classes and every class that appears in validation.
- A test label that training never saw is refused as `TRAINING_CLASS_MISSING` when the test positions are built.

`evaluation.samples.validate_source(source, plan)` replays the plan and refuses a source or split that differs.
`evaluation.samples.load_split(source, plan, role)` loads only one role's measurements. It returns labels for training
and validation, and never for test.

## Forming the roles

**With `start_times` and no entities**, all timelines are cut at the same two times. One model learns from every
timeline, so none may be fitted or validated in a period in which another is tested.

1. The test period starts at the latest start time from which windows make up at least the test fraction of all
   windows.
2. Of the windows before it, the validation period is found in the same way.
3. An earlier window is purged when its end lies closer than the embargo to the start of the next period. The embargo
   counts rows, so it lasts as long as that many rows of the window itself take on average. Windows of one row take the
   average step of their timeline.

The plan records the times as `cutoffs`, and under `timelines_without_windows` the timelines that a role goes without,
such as one that starts after the training period. A supplied `split` stays as it is, and only validation is cut.
`period_overlap` then names the timelines that are fitted or validated while another is tested.

**With window provenance alone**, the tool cannot place timelines in time relative to each other, so each is split
chronologically on its own. Timelines that start or end apart can then overlap across roles:

1. The latest windows go to test. Their count is the test fraction of the timeline's windows, rounded up.
2. Of the rest, the latest go to validation in the same way.
3. An earlier window is **purged** (dropped) when its end lies closer than the embargo to the first start of the next
   role. The plan records the purged samples.

The **embargo** is a gap in sampling steps that separates serially correlated observations across roles. It defaults
to the window length, and a smaller value is refused as `SPLIT_ISOLATION_INVALID`. With a supplied split, train and
test windows on one timeline must not overlap, and training windows must come before test windows. Each role must keep
at least one window after purging, or the plan is refused as `SPLIT_SUPPORT_TOO_SHORT`.

**Otherwise**, the split keeps each entity whole. Without `entities`, each sample is its own entity.

- Test is drawn by entity, unless a `split` is supplied. A supplied split with an entity in both roles is refused as
  `SPLIT_ISOLATION_INVALID`.
- Validation is drawn by entity from the remaining samples, stratified by label. When every entity has one label, the
  plan stratifies entities (`stratified_entity`). When an entity holds several labels, it takes the first fold of a
  stratified group k-fold (`stratified_group_fold`).
- With window provenance and entities, each timeline must belong to one entity.

## Positions and predictions

`evaluation.samples.build_positions(source, plan, role)` returns the role's sample IDs in plan order, their class codes
as truth, and a SHA-256 digest of both.

- `evaluation.samples.prediction_table(positions, predictions, probabilities=None)` binds one class code per sample in
  position order.
- Every prediction must be a class code of the plan.
- **Probabilities** are optional: one row per sample, one column per class in code order. Each value lies between 0 and
  1, and each row sums to 1.

## Scoring and metrics

`evaluation.samples.score(table, positions)` returns:

- `accuracy`: the share of samples whose predicted class is the true class.
- `macro_f1`: the F1 score of each training class, averaged with equal weight per class. A class with no true and no
  predicted samples scores 0.
- `confusion_matrix`: counts with true classes as rows and predicted classes as columns, both in code order.
- `pr_auc`: only for two classes, when probabilities are given and the role holds both classes. It is the average
  precision of the probability of class code 1.

## Intervals

The protocol puts a **paired bootstrap** interval on the accuracy and macro-F1 differences between the selected method
and each baseline. *Paired* means both methods are resampled with the same draws. When the run marks no baselines, every
other evaluated method is compared.

Samples from one entity or one stretch of a timeline are not independent. So an interval needs a declared dependence
structure, and without one the protocol produces no interval.
`evaluation.classification_bootstrap.plan_bootstrap(source, plan, independent_samples=False, replicates=None,
block=None)` resolves it from the source:

| Source declares | Resampling unit | Result |
| --- | --- | --- |
| `entities` | Whole entities, drawn with replacement | `entity_cluster_bootstrap` |
| `timelines` and `starts`, no `entities` | Blocks of window start positions | `shared_time_blocks` |
| Neither, with `independent_samples=True` | Single samples, drawn with replacement | `independent_sample_bootstrap` |
| Neither, without that declaration | None | No interval |

- `independent_samples` must be a boolean. With window provenance it is refused as `BOOTSTRAP_OPTIONS_INVALID`.
  Otherwise, when the source declares entities, it is refused as `SAMPLE_DEPENDENCE_MISSING`.
- Fewer than 20 entities or independent samples in the test produce no interval: a few units show too little of how
  different others can be. The run records the reason, and the declared scheme as `declared`.
- Entity and sample draws use `block` 1. Any other block is refused as `BOOTSTRAP_BLOCK_INVALID`.
- **Time blocks:** each test window sits on a grid at its `starts` value, or at its real start when the source gives
  `start_times`, counted from the earliest test start. Without `start_times`, blocks hold the same moment on every
  timeline only if the timelines start together. The block length is in sampling steps and defaults to the window length.
  With `start_times`, a step is the sampling step of the slowest timeline. With `end_times`, one window length of steps
  lasts as long as a typical window of the slowest timeline, or as the typical time between its windows if that is
  longer.
- Fewer than 20 complete blocks that hold test windows produce no interval, and the run records the reason.
- The default is 1,000 replicates. The draws use the plan's seed.

When no interval is produced, the settings record `"scheme": null` and a `reason`.

`evaluation.classification_bootstrap.paired_intervals` sums the confusion matrices of the drawn units for each method.
It recomputes accuracy and macro-F1 from those sums and takes the difference (selected minus baseline). Each interval
is the 2.5th and 97.5th percentiles of the replicates (`interval_95`), with the number of usable replicates
(`valid_replicates`). A positive difference favours the selected method.

## Verification

`evaluation.samples.verify_run(output, task="classification")` checks a run directory without running any candidate. It:

1. authenticates the manifest, the source and the plan by their SHA-256 digests, and checks every artifact digest;
2. refuses a run of another task as `PLAN_KIND_MISMATCH`;
3. replays the split from the source;
4. checks the sample count of each role, and that test scored the same methods as validation;
5. reads each prediction table against its receipt and recomputes every score;
6. recomputes the bootstrap settings and intervals for the test role.

Test access uses the same ledger as the [forecast protocol](forecast-evaluation.md#the-test-access-ledger).

## Files the protocol writes

`evaluation.samples.write_tables(path, positions, {method: table})` writes a prediction table as UTF-8 CSV and returns
its receipt. The receipt holds the protocol version, the digest of the positions (`positions_sha256`) and the digest
of the file (`table_sha256`). `evaluation.samples.read_tables(path, positions, methods, receipt)` checks the receipt,
the sample IDs and the truth before it returns the tables. Method names cannot contain `__`.

| Column | Content |
| --- | --- |
| `sample` | Sample ID |
| `truth` | Class code, JSON-encoded |
| `<method>` | Predicted class code per method |
| `<method>__p<i>` | Optional probability of class code `i` |

A backtest run directory holds these files:

| File | Content |
| --- | --- |
| `manifest.json` | The ledger, the digest of every artifact and the table receipts under `classification_protocol` |
| `run.json`, `plan.json` | The run settings, including the bootstrap settings, and the bound sample plan |
| `selection.json` | Validation scores and the selected method |
| `val_predictions.csv` | The validation prediction table |
| `test_predictions.csv`, `test.json` | The sealed test prediction table and report |

The program that runs the backtest writes these files. It uses `write_tables` for the prediction tables.
