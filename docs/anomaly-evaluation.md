# Anomaly evaluation

The source manifest is a JSON object with `mode` and `entities`
fields. Each entity maps to role-specific NumPy array references. A reference
has `path` (absolute or relative to the manifest), `rows` and the lowercase
`sha256` of the array file. Observation arrays are real numeric and shaped
`[row, feature]`. Truth arrays contain one binary label per row. The protocol
verifies each array before use and permits missing features when every scoring
row has at least one observation.

- `point` requires `train`, `val`, `val_truth`, `test`, and `test_truth`.
  The producer splits the labelled tail chronologically within each entity
  and supplies these role files in source order. Validation and test each use
  the same training segment.
- `single` requires `train`, `test`, and `test_truth`. The seeded permutation
  of sorted entities assigns the first half to validation and the rest to
  test. Each series trains independently and must have exactly one contiguous
  anomaly in its tail.
- `unlabelled` requires `train` and `val`. There is no held-out access or accuracy.
  An optional expected rate flags the first ceil(rate × rows) scores per
  entity. With no rate, report ranks. Ties resolve to the earliest row.

`build_plan` freezes the source digest, evaluation roles, threshold rule and
optional seasonal period in observations. `build_positions` opens only the
requested role and returns truth separately from candidate input. The shared
table format uses `entity,time_row,truth` and one numeric column per candidate.
The canonical row index is zero-based across training and subsequent roles.
Keyed input can be shuffled before canonicalization. Higher scores indicate
greater anomaly evidence.

Point-labelled scoring pools entities. Point and event PR-AUC use trapezoidal
integration. A contiguous truth run counts as detected when any point is
flagged. A contiguous alarm run that touches no truth counts as a false alarm.
Both definitions stop at entity and role boundaries. Point F1 selects the
highest threshold among validation ties unless the plan sets a quantile of
validation scores. The same threshold drives all F-scores on test.
Scores at the threshold are flagged. PR-AUC is undefined with zero positives.

Protocol version 2 uses the composite F-score (Garg et al., 2021) as the event
headline. It is the harmonic mean of point precision and event recall, with
zero reported when the sum is zero. A long alarm incurs a precision penalty
for normal points it flags. The prior overlap metrics appear in the detail
fields `legacy_event_f1` and `legacy_event_pr_auc`. Selection still uses
validation point PR-AUC with point F1 as the tiebreaker. Version-1 plans and
sealed receipts verify with their original table version and metric keys.

Single-anomaly scoring takes the earliest maximum score in each series. The
UCR archive rule counts a hit strictly between the anomaly start minus
max(100, inclusive anomaly length) and the end plus the same tolerance.
