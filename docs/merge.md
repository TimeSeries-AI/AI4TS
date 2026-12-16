# Exact multi-source time-series ingestion

Join wide CSV sources by exact timestamps and, when present, common entity IDs.
The example below assumes `temperature.csv` has columns `time,temperature` and
`pressure.csv` has columns `time,pressure`. Both files use timestamps with
UTC offsets and describe the same single series.

## Plan, run, and inspect

Save the following as `sources.json` alongside the CSVs and run the commands
from that directory.

```json
{
  "sources": [
    {
      "source_id": "temperature",
      "path": "temperature.csv",
      "roles": {
        "sample_id_col": null,
        "timestamp_col": "time",
        "feature_cols": ["temperature"],
        "label_col": null
      },
      "retain_columns": [],
      "drop_columns": []
    },
    {
      "source_id": "pressure",
      "path": "pressure.csv",
      "roles": {
        "sample_id_col": null,
        "timestamp_col": "time",
        "feature_cols": ["pressure"],
        "label_col": null
      },
      "retain_columns": [],
      "drop_columns": []
    }
  ]
}
```

```sh
ai4ts-cli data merge plan --sources sources.json --join left \
  --primary temperature --single-series --output merge-plan
ai4ts-cli data merge run --plan merge-plan/plan.json --output merged
ai4ts-cli data inspect --result merged
```

These are manual steps. With `--json`, a successful `data merge run` can
offer a read-only inspection of its verified output. Check `requires_approval`
and use [`next_steps[].argv`](agent-contract.md#following-a-suggested-step)
directly, not the display `command`. The inspection does not choose a new join.

For `data inspect --result`, an absent or unsupported `result.json` is
`DECLARATION_INVALID` (`INPUT`, exit 1). One that cannot be decoded is
`RESULT_RECEIPT_INVALID` (`STATE`, exit 1), and an unreadable file is
`FILE_INACCESSIBLE` (`ENVIRONMENT`, exit 1).

Read `merge-plan/preview.md` and proceed once the plan is ready. This left join
keeps timestamps from the temperature source. The completed result includes
`merged/data.csv` and match and lineage records.

## API and join rules

`create_merge_plan(sources, join, primary=None, entity_meaning=None, single_series=False)` plans two to four wide CSV sources. `validate_merge_plan(plan)` rechecks all inputs/parents; `run_merge(plan, new_directory, timeout=60)` produces once, and `inspect_merge_result(directory, timeout=30)` independently checks saved snapshots and actual values. No model, estimator or scaler is constructed/fitted.

Each source declares `source_id`, `path`, `roles`, optional `timezone`/`feature_units`, optional readings (see below), and explicit ordered `retain_columns`/`drop_columns` lists (empty lists are meaningful). Roles contain ordered `feature_cols` plus entity, physical timestamp and optional label roles. IDs retain literal strings. All identified inputs need a confirmed common `entity_meaning`; all no-entity inputs require `single_series=True`. Mixed inputs cannot be broadcast. Source IDs are an ASCII letter followed by at most 63 ASCII letters/digits/underscores/hyphens. Source/result paths reject symlinks.

`join="left"` retains primary keys; `join="outer"` retains the union. Primary defaults to the first source. Entity order follows primary first appearance then auxiliary new appearances; each entity is ordered by physical time. Feature order follows source declaration and selected variable order. Structural columns use primary names. Exact matching uses entity/UTC nanoseconds: equivalent offsets match, subsecond differences stay distinct. No nearest/as-of matching, rounding, resampling, interpolation, ID normalization or clock correction. Duplicate keys and feature/role/projection conflicts block before production. Naive clocks need timezone; mixed/invalid/ambiguous clocks fail.

Primary metadata/label must explicitly be retained or dropped; auxiliary metadata must explicitly be dropped. Confirmed auxiliary labels are unsupported. Outer-only keys have unknown primary metadata/labels. Units retain per-source evidence and the existing `unknown` sentinel, without conversion or inference.

## Source readings

Each source is read by its own declarations. A source whose clock is not ISO 8601, such as
`2024/01/02 00:00:00` or Unix seconds, declares one `timestamp_format` (a strftime format) or
one `epoch_unit` (`s`, `ms`, `us` or `ns`). A source whose feature columns need a reading, such
as repeated codes like `-999`, thousands separators, a decimal comma or yes/no labels, declares
`readings`, which maps each such feature to its reading in the form described in the
[CLI guide](cli-guide.md#read-values-by-a-declared-rule):

```json
{
  "source_id": "temperature",
  "path": "temperature.csv",
  "roles": {"sample_id_col": null, "timestamp_col": "time", "feature_cols": ["temperature"], "label_col": null},
  "timestamp_format": "%Y/%m/%d %H:%M:%S",
  "timezone": "Europe/Berlin",
  "readings": {"temperature": {"missing": ["-999"]}},
  "retain_columns": [],
  "drop_columns": []
}
```

Without these declarations, `merge plan` asks instead of guessing. The question names the
column and the source, its target is `--sources`, and each choice is the JSON to add to that
source's entry. A naive clock asks for that source's `timezone` the same way. The plan keeps
the declarations, and `run` and `inspect` apply them again. A malformed clock reading is
`DECLARATION_INVALID`; a malformed value reading, or one for a column that is not a feature of
its source, is `VALUE_READING_INVALID`. These refusals, and a cell or timestamp that does not
fit its declared reading, name the source and the column (its clock column for a clock
reading; a `readings` value that is not an object names no column), and their fix is an edit
of its entry. So does `LOCAL_TIME_INVALID` (`source_entry`), for a source that mixes naive
and offset-aware timestamps or whose local times do not exist, or repeat, in its declared
`timezone`.

Once the plan is ready, `data.columns` in the plan response lists each source's columns, in
its header order, with its `source`; a column listed in `retain_columns` has the role
`retained`, and a retained label keeps `label_col`. A plan that asks, or is refused, has
no `columns`. Run it only when the response's `status` is `ok` and `data.stage` is
`ready`.

A source that is a verified result keeps the readings its result recorded. Declaring
`timestamp_format`, `epoch_unit` or `readings` for it is refused as `DECLARATION_INVALID`;
to read it otherwise, prepare a new result from its original source.

## Inputs and limits

Inputs are raw wide sources or have one verified `reshape_result`/`temporal_result` (the latter may have a reshape parent). No merge in an input chain; duplicate/cyclic directories and unsupported parent shapes fail. At most four branches/eight pre-merge results plus this merge and one downstream temporal result are supported. Explicit derived parents stay available and are inspected under the same owned worker deadline, without grandchildren. Raw originals may disappear after snapshots are saved.

Each direct CSV is limited to 256 MiB. Combined inputs are limited to 512 MiB and 10 million cells.
Output is limited to 100,000 rows, 1 million measurement cells, 10 million total cells, 32 MiB,
and 1 million contribution references. Keys, projections, conservative output bytes, and parent
contributions are checked before allocation. Oversized declarations or sparse unions fail with
guidance for reducing scope.

## Outputs and downstream use

New bundles contain `sources/<source_id>/source.csv`, `plan.json`, `data.csv`, `feature-semantics.json`, `lineage.jsonl`, `row-disposition.json`, `match-summary.json`, report/execution/worker/supervisor facts, then `result.json` last. Cell lineage preserves source/row/original time and verified parent-cell evidence. Unmatched-source, original-missing, parent grid-added/absent-measurement and zero remain distinct. Key matches and finite feature support have separate denominators. Independent inspection rebuilds keys, values, missingness, metadata, units and dispositions from snapshots/parents without a producer; rehashing a changed output does not prove correctness.

Outputs are unsplit; `preserve_split=True` rejects unsupported evaluation migration. Ingestion, analysis, time preview and temporal planning accept a unique `merge_result`, mutually exclusive with top-level reshape/temporal references. After merge→temporal, pass only the final `temporal_result`; it retains/verifies its merge parent. Model preparation needs a separately confirmed final-table evaluation design and generic time-representation choice. Irregular unions or aligned clocks/features do not certify IID, old-model compatibility, real-time availability or no future leakage.
