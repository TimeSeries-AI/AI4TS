# CLI guide

Install AI4TS and check the available commands.

```sh
python -m pip install ai4ts
ai4ts-cli version
ai4ts-cli --help
```

To use the CLI from a source checkout, run `python -m pip install .` from the
repository root.

To run the full test suite from the repository root, install the analysis extra
for the statistical reference tests.

```sh
python -m pip install '.[analysis]' pytest jsonschema hypothesis==6.168.5
python -m pytest tests -q
```

Use `data` for source inspection and preparation, `analyze` for local
statistics and forecast baselines, and `service` for the hosted Time-Series.AI
service, which is coming soon.
Each command accepts `--help` and `--json`. Explicit JSON output uses the
[tsa-cli/1 contract](agent-contract.md) and is bounded at 8 KiB. The envelope
has `status`, `diagnostics` and `next_steps`. Command stages, preview fields
and artifact references are under `data`. Invalid explicit options exit 2; invalid supplied documents,
recorded-state conflicts, and environment errors exit 1. A duplicated inline
`--reading` is `USAGE`; a conflict between a supplied `--readings` document
and an inline option reports `VALUE_READING_INVALID` (`INPUT`). The examples below
show manual choices, not a sequence for agents to run automatically.

For [automated follow-up](agent-contract.md#following-a-suggested-step),
verify the full response first. On `ok`, use `next_steps[].argv`; on `error`,
use only the outer diagnostic's `fix_commands[].argv`, if present. Check
`requires_approval` on each step and on the enclosing fix. Ask first if either
applicable flag is true, missing or invalid. Pass the argument list directly
without a shell. Never split `command`, notes or saved text. On `needs_input`,
answer one current question instead. Read the new response after each action.

For `data profile`, `data time-basis` and `data convert`,
generation 1 responses have no stage. Follow the envelope outcome. A compact
response has empty data. Verify and read its full detail before acting.

`data compose`, `data temporal run`, `data reshape run`, `data merge run` and
`data inspect --result` report a result. Its `data.stage` is the result record's
own status, present only when this invocation verified that record: `success`
for a result it published or verified, and `failed` for a run whose failure
record matches what the run wrote. A result is usable only when `status` is
`ok` and `data.stage` is `success`. A `needs_input` response with a stage
describes a result already written whose columns still ask; answer the question
by composing again into a new directory. `data.derived_result` names the result
directory (`path`), the SHA-256 of its `result.json` (`result_sha256`) and of its
`data.csv` (`derived_sha256`), and for a reshape its source (`source_sha256`);
pass the directory as `--result` when a command accepts that parent.
A successful temporal, reshape or merge run can suggest `data inspect` for
its own verified directory. Composition does not offer this continuation.
A run also reports
`plan_sha256` (the plan's content digest), `split_status` and, for temporal and
reshape runs, `output_missing` (missing feature cells after the operation).
The files are in `data.artifacts` by role: `result`, `data` and `report`,
`written` by the producing command and `read` by an inspection. A failed run
lists its `worker_log`, `supervisor`, `failure` and `incomplete_result` files as
`left` and unusable; none of them is a result. A worker stopped at its
`--seconds` limit is `WORKER_TIME_LIMIT_EXCEEDED`, and nothing is retried. A
saved record whose fields do not have the types its writer records is refused
with `ANALYSIS_RECORD_INVALID`, naming the field, even when its digests match.
`data inspect` of a raw CSV and `data export-tsfm` have no stage.

The four `analyze` commands are generation 1 too. `analyze capabilities` lists
each method once in `data.methods`, a list in catalogue order whose rows name
their `method`. `analyze plan` reports the plan it wrote: `data.stage` is the
saved plan's status (`ready`, `needs_clarification` or `blocked`), with
`plan_sha256` (the plan's content digest), `kind`, `semantic_version`, and the
`budget` once computed. Run a plan only when `status` is `ok` and `data.stage`
is `ready`: a ready plan whose columns still ask is `needs_input`. `analyze run`
and `analyze inspect` report the bundle by its saved outcome, `success` or
`partial`, in `data.stage`, with `data.analysis` (the directory), `kind`, the
`verification` facts, `production_supported` (always false) and one row per
method in `records`. Method-specific values (statistics, p-values, forecasts)
stay in the bundle's `results.json` and `report.md`. A partial run is an error,
`ANALYSIS_METHODS_MISSING` naming the methods that produced no result, but its
verified files are usable evidence: read them with `analyze inspect`, whose
outcome is `ok` for a verified partial bundle. A run whose worker failed is an
error whose `data.stage` is `failed`, or `running` when even the failure record
could not be written; its files are `left` and unusable, and nothing is retried.
An inspection may ask about the saved source's columns (`needs_input`) while the
stage stays the saved outcome; an occupied `--output` keeps the stage too. A
supplied confirmed plan, plan or bundle whose fields are malformed is refused
with `ANALYSIS_RECORD_INVALID` naming the field, even when its digests match.

For profile and time-basis, find the saved record in the `data.artifacts`
list by `role` equal to `record`. Check `exists`, `bytes` and `sha256`.
A blocked preview can be inspected even when `usable` is false. Each path
has a `base` and a `path` string. Resolve `cwd` against the invocation's working
directory and use `absolute` as given. Commands without the generation marker
can still return an artifact map with absolute path strings.

Use `--record-output FILE` to choose the saved record path. Without
this option, they use a new file in the system temporary directory. Other
commands link to their existing artifacts. Inspection commands and
`analyze capabilities` also accept `--record-output` for a full view.
Every command accepts `--detail-output FILE`, which writes the full JSON
response to that new file whatever its size.

For source changes, command registration and option handling live in `ai4ts/cli/`.
The analysis and data protocol libraries own plan validation and artifact
publication. File-format dispatch and derived source discovery live in
`ai4ts/file_conversion.py` and `ai4ts/derived_sources.py`.

## Inspect a source

The examples below use `source.csv` with columns `time,temperature`, one
regularly sampled series, and ISO timestamps with UTC offsets. Keep missing
measurements empty. Use inspection to confirm the roles before preparing data.

```sh
ai4ts-cli data inspect source.csv
ai4ts-cli data profile --input source.csv --json
ai4ts-cli data time-basis --input source.csv --timestamp time --features temperature
```

`inspect` reports columns, inferred types, and missing cells. `profile` adds
sample lengths, per-feature missing rates, and sampling summaries.
`task_type_source` indicates whether the task was supplied or inferred.

When they describe a source, profile, time-basis, inspection, composition and
the planning commands (`data plan`, `data temporal plan`, `data reshape plan`,
`data merge plan` and `data plan-summary`), `analyze plan` and
`analyze inspect` list every column in `data.columns` in CSV header order,
including exclusions. Errors, blocked plans and questions asked before the
source is read have no `columns`; a merge plan lists them once it is ready. Each
row gives the literal `column`, zero-based `position`, `role`, `origin`,
`reason` and supporting `evidence`. A merge plan lists each source's columns in
its own header order, and each row names its `source`. Check
`entity_candidate` and `timestamp_candidate` before assigning roles. Read
the original CSV or verified `data.csv` for literal values. The saved account
samples at most three rows and clips cells to 256 UTF-8 bytes.
Inspecting a raw CSV adds each column's `missing_cells` (cells read as missing),
all from one read of the whole table. Inspection and composition keep their whole
account, for display only, under `data.unstable.column_account`. Ingestion planning
stores the whole account next to the signed plan in `column-account.json`
(role `evidence` in `data.artifacts`), so `data plan-summary` can display it
without reopening the CSV. Temporal, reshape and merge plans save no account;
their full account is display only, under `data.unstable`. Never act on
anything under `data.unstable`.

If repeated timestamps leave entity boundaries unresolved, the response's
`tsa-cli/1` status is `needs_input`. Each open decision is one question with a
`reason` (for example `ENTITY_AMBIGUOUS`), the candidates in `details`, and an
`answer` that runs the same command again into a fresh output: a choice adds
its `args`, such as `--sample-id store`, or runs its own `argv`, such as
`data compose --single-series`; a supply answer appends a value the user gives.
A response holds every question that is open at that point, so settle them with
the user first, then record one answer per run and read the new response. For long
tables, use `data reshape plan` to declare the entity, variable and reading columns.
Saved plans that are not ready keep these questions without commands, and
`data plan-summary` shows them under `data.recorded` with status `ok`. A plan
command's `data.stage` is the saved plan's own status: `ready`,
`needs_clarification`, `needs_preparation` (`data plan` only) or `blocked`. A
plan is `usable` in `data.artifacts` unless it is blocked. Run a plan only when
the response's `status` is `ok` and `data.stage` is `ready`: a ready plan can
still ask about its columns (`needs_input`), or be refused because its source
changed after planning (`SOURCE_CHANGED`). `data plan-summary` only observes a
saved plan: its `data.recorded` entries are the plan's own, for display, and are
never answered or run. Only a newly written, ready `data plan` with a final
`ok` can suggest this inspection. The inspection does not authorize execution.

Use `data inspect FILE --json` for a local CSV inspection. Read the response
status and questions as well as diagnostics: inspection can report a choice
that needs input, and does not certify service acceptance.
For multiple entities, pass their identifier with `--sample-id` to `time-basis`. See
[time representation](time-basis.md) and [feature units](feature-units.md) for
explicit time and unit declarations.

For `data profile --json`, find each selected numeric feature by its exact
name in `data.columns`. Its `profile` holds `feature_type`, `missing_rate` and
`value_domain`. When features were analyzed, `data.dataset_stats` gives
aggregate lengths and missingness, `data.schema_mapping` gives role order
and `data.timestamp_info` includes any sampling warning. A column-only
success can omit those objects. The `ai4ts-data-profile-v1` record
has the complete feature maps and `sample_lengths`. The flags use only finite
observations. `nonnegative` means every observed value is at least zero,
`integer_valued` means every observed value is exactly integral, and `constant`
means all observed values are equal. `one_signed` means the feature has no mix
of strictly positive and strictly negative observations. Zero is compatible
with either sign.

`leading_missing` reports `{length, entity, n_entities}`: the largest number of
consecutive missing rows before an entity's first finite observation (the full
row count if the entity has none), the first entity ID with that length, and
how many entities start with a missing row. Both summaries stay the same size
regardless of the entity count. `longest_gap`
reports `{length, entity}` for the longest missing run bounded by finite
observations in the same entity. Positive ties use the first entity ID in
lexicographic order. A feature with observations and no internal gap has
`length: 0` and `entity: null`. Without `SAMPLE_ID`, the source is one entity
with `entity: null`. Counts use rows in stable `TIMESTAMP` order when every
timestamp parses and is present, and CSV row order otherwise. Empty cells,
NaN, and infinities count as missing for these two fields. For a feature with
no finite observations, all six facts are `null` and `reason` is
`"no_finite_observations"`.

These facts describe the input as observed and can inform downstream prediction
checks. Profiling leaves source values intact.

For numeric format conversion, use `data convert measurements.csv -o
measurements.npy`. A CSV converts as a 2D float table in its row and column
order, read like every other source: plain numbers, with the standard missing
spellings as NaN. A column whose reading is open, such as a `-999` code, a
thousands separator or yes/no text, is refused with the column named, and so
is a clock written as text. Integer columns convert as the numbers written,
even in an epoch or date range. Such a source is planned with `data plan`
and prepared with `pypots-cli data prepare`, which also make 3D samples.
NPY-to-CSV uses the stored dimensions by default, and `--mode` checks them.
Extracting from NPZ requires an explicit `--key`. With `--json`, check
`data.format` and `data.shape` (the array dimensions before CSV conversion).
Read the written file from the usable `data.artifacts` item with role `data`.
Its path includes any appended NPY suffix. The converter does not hash it.

## Transform data when needed

Choose a transformation based on the input and the required output.

| Input or goal | Command | Guide |
| --- | --- | --- |
| One measurement per row | `data reshape` | [Long-to-wide ingestion](long-format-ingestion.md) |
| Separate date parts | `data compose` | [Date-part columns](#compose-a-timestamp-from-date-parts) |
| Timestamps that are not ISO 8601, or Unix time | `data compose`; `data reshape plan` for a long table | [Non-ISO timestamps](#read-non-iso-timestamps-by-a-declared-rule) |
| A normalized clock, fixed grid, or time buckets | `data temporal` | [Temporal preprocessing](temporal-preprocessing.md) |
| Two to four wide sources with matching timestamps | `data merge` | [Exact-time merge](merge.md) |

For reshape, merge, and temporal normalization or resampling, use `plan` to
check the transformation, `run` to create a result directory,
and `inspect` to verify the saved output. Keep the result directory alongside
its `data.csv` so downstream plans can verify provenance.

### Saved plan and result compatibility

Saved results record absolute source paths, so anyone verifying them needs the sources at those same paths.

Temporal preparation, reshape, merge, and local analysis plans record a semantic
version. Their run commands require the current version for that transform or
analysis family. When it differs, rerun the corresponding `ai4ts-cli data
temporal plan`, `ai4ts-cli data reshape plan`, `ai4ts-cli data merge plan`, or
`ai4ts-cli analyze plan` command with the confirmed declarations.

Inspecting a result verifies its recorded source, file hashes, and lineage
using its known semantic version. Plans and results record a `producer` with
the AI4TS version, the code SHA-256, and pandas and NumPy versions. Plan and
result summaries expose these values for diagnosis. Changes to them do not
prevent execution of a current-version plan or verification of its result.

Results written before semantic versions can be inspected when their saved
evidence verifies. Inspection includes a legacy notice and the available
recorded producer information. Legacy plans can run only when their recorded
code digest matches the current code. For legacy analysis plans, the digest
comes from the recorded map of analysis source file hashes. If the code
differs, create a new plan with the command above. Date-part composition
continues to use its existing verification contract.

### Compose a timestamp from date parts

For a wide source containing local calendar fields, declare the column names
in year, month, day, hour, minute, second order. Minute and second default to
zero when omitted. Use an empty fifth position if supplying second without
minute. Set the source's IANA timezone. An explicit unknown or malformed
`--timezone` key is `USAGE` (exit 2).

1. Compose once. Repeat `--input` for sensor files with the same ordered
   columns, and name a new column for the source of each row with
   `--source-entity`, to keep all sensors in one result. Without an hour column,
   `--date-parts year,month,day` gives calendar days and needs no time zone. When one column holds the date and
   another the time of day, name them with `--timestamp-column` and `--time-column`. `--timestamp-format` then describes
   both with a space between them, such as `'%d.%m.%Y %H:%M'`.
2. Inspect the result, then pass only `--result` as the source for
   `data time-basis` and `data plan`, or for `data temporal plan` to place it
   on a time grid. If the recorded timestamps already meet the required
   frequency, omit candidate grid and time selection options.

```sh
ai4ts-cli data compose --input sensor-a.csv --input sensor-b.csv \
  --date-parts year,month,day,hour --timezone Europe/Berlin --source-entity sensor --output clock
ai4ts-cli data inspect --result clock
ai4ts-cli data time-basis --result clock \
  --sample-id sensor --features temperature,pressure --json
ai4ts-cli data plan --result clock --task forecasting \
  --sample-id sensor --features temperature,pressure --split-policy chronological \
  --window-size 24h --n-pred-steps 6h --target-features temperature --output forecast-plan --json
```

The forecasting plan needs every split of each sensor to hold at least one
24-hour window and its 6-hour horizon (30 hourly rows); a shorter split is
refused as `SPLIT_SUPPORT_TOO_SHORT`.

These are separate manual invocations. If the Python composition result
includes a `command`, it describes the original operation, not a replay or a
suggested inspection.

For `data inspect --result`, an absent or unsupported `result.json` is
`DECLARATION_INVALID` (`INPUT`, exit 1). One that cannot be decoded is
`RESULT_RECEIPT_INVALID` (`STATE`, exit 1), and an unreadable file is
`FILE_INACCESSIBLE` (`ENVIRONMENT`, exit 1).

Composition copies each record's field values in input order and appends a UTC
`timestamp` column. One time preview and one plan cover both sensors.
Use `--output-timestamp` on the compose command to choose another output column name.
With several input files, use `--sample-id` to confirm an existing entity
column, `--source-entity NAME` to add a column numbered in input order for
separate series, or `--single-series` for segments of one timeline. If the
result returns `needs_input`, the copied observations and row map are available
for inspection. Recompose into a new directory with the confirmed option.

A time that repeats within one series is refused. When the user has decided which
observation counts, add `--duplicate-policy keep-first` or `keep-last` together with
one of those three options. One whole row of each time stays: the first or the last in
the order of the `--input` options and then of the rows. Values of two rows are never
combined. `result.json` lists every other row under `discarded`, counted from 0 across
the inputs, and the response counts them as `unselected_duplicates`. The policy has the
same meaning on `data temporal plan` and `data reshape plan`; declare it on
`data compose` when the source also needs a declared clock or value reading, because
those two commands read recorded values only.

Four more options read what exports of one source often differ in. Each is recorded in
`result.json` and replayed on inspection.

- **Column names.** The inputs need the same columns, in any order. When a later file
  spells one differently, `--rename OLD NEW` reads it as `NEW`, the name that every other
  option then uses. A first column without a name, as pandas writes an index, is read as
  `Unnamed: 0`.
- **Identifiers.** Values of `--sample-id` stay text. When some are the same number in
  different spellings, such as `0049`, `49` and `49.0`, the command asks
  (`ENTITY_SPELLING_UNDECLARED`). `--sample-id-reading number` reads them as one series,
  written `49`; `--sample-id-reading text` keeps one series for each spelling.
- **The repeated hour.** When clocks go back, a local time without an offset occurs twice,
  and the command asks (`REPEATED_HOUR_UNDECLARED`). If the rows of each series are in time
  order, also from one `--input` to the next, `--repeated-hour in-order` tells the two passes
  apart: the second starts where the clock of that series goes back. The response counts the rows of each pass
  in `repeated_hour_rows`. Its `assumed_first` counts rows of series whose clock never goes
  back in that hour, because readings are missing; they are read as the first pass, and may
  belong to the second. Rows that are not in time order in that hour are refused.
- **Absent rows.** `--frequency 1h` adds a row for each time that a series skips between two
  of its rows, with its time and identifier and otherwise empty cells, and counts them in
  `grid_added_rows`. The rows of each series must be in time order across the inputs, and a
  whole number of steps apart. This takes sources up to the composition limits, while
  `data temporal plan --mode regularize`, which also sorts rows and records the origin of
  every cell, writes at most 100,000 rows.

The last two need a declared series: `--sample-id`, `--source-entity` or `--single-series`.

```sh
ai4ts-cli data compose --input spring.csv --input autumn.csv --timestamp-column clock \
  --timezone Europe/Berlin --sample-id sensor --sample-id-reading number \
  --rename "Flow (m3/h)" flow --repeated-hour in-order --frequency 1h --output clock
```

### Read values by a declared rule

Numbers are not always written as plain numbers. A numeric code such as `-999`
that repeats far outside a column's other values, a short text code such as `-`,
thousands separators (`1,234`), a decimal comma (`20,5`) or booleans written as
text (`yes`/`no`) are asked about rather than read by a dtype default. In
generation 1 responses (profile, time-basis, the planning, result and
analysis commands), read the live `questions` and their choices on `needs_input`. For
example, `1,234` can mean one thousand two hundred thirty-four or 1.234. The
question names both; a question that `data plan-summary` shows under
`data.recorded` was asked when the plan was saved, and is answered by planning
again. For the full map, open the saved record by role `record` in
`data.artifacts`, or an ingestion plan's column record by role `evidence`. Its
`column_account.value_rules` lists compatible readings, missing counts and
value ranges. Temporal and reshape plans show the map, and merge plans each
source's map, under `data.unstable` for display only; inspection and composition
responses show it under `data.unstable.column_account`.

Record the readings once, in a JSON file that maps each column to its reading, and
pass it to `data compose`:

```json
{"load": {"thousands": ".", "decimal": ",", "missing": ["-"]}, "holiday": {"boolean": {"true": ["yes"], "false": ["no"]}}}
```

```sh
ai4ts-cli data compose --input sales.csv --timestamp-column clock --readings readings.json --output composed
```

Or give one column's reading on the command line with the repeatable two-value option
`--reading COLUMN RULE`, where `RULE` is the same JSON object. A column named twice, in
either option, is refused before any source is read. A reading question's choices carry
this option, so answering one runs `data compose` again into a fresh output:

```sh
ai4ts-cli data compose --input sales.csv --timestamp-column clock --reading load '{"missing": ["-"]}' --output composed-2
```

The result stores the readings and replays them on `data inspect --result`. A cell
that fits neither its column's reading nor a declared missing value is refused.

A long table declares the reading of its value column on `data reshape plan`, with the
same `--reading` and `--readings` options. A merge source declares `readings` in its
`--sources` entry. See [long-to-wide ingestion](long-format-ingestion.md) and
[exact-time merge](merge.md). Each field of a reading is checked:
- `missing` is a list of codes; an empty list, `{"missing": []}`, declares that the column
  has no codes, so its `-999` cells are real values;
- `thousands` and `decimal` are single separator characters. A thousands separator may be a
  space or a non-breaking space, as in `1 234`; a decimal separator may not;
- `boolean` maps `true` and `false` to distinct lists of labels.

Without a reading, a cell is a plain number or one of the standard missing spellings (empty,
`NA`, `NaN`, `NULL` and the others pandas reads as missing). Other spellings, such as `NAN` or
`1_000`, are asked about or refused, never read by a library's wider grammar.

`inf`, `-inf`, `Infinity` and numbers too large for a float, such as `1e309`, are numbers by
convention and are never asked about. In generation 1 responses (profile, time-basis, the
planning, result and analysis commands), read positive counts in `data.columns[].non_finite` by literal column name
when the response has `columns`. A blocked response, such as a `data time-basis` refused for a
non-finite feature, has no `columns`: read its diagnostic and the saved record. The saved record
and an ingestion plan's column record always keep the `column_account.non_finite` map. Compose knows no roles, so a class label spelled
`inf` is kept. `data plan` and `analyze plan` refuse a feature that holds any
(`ARRAY_VALUES_INVALID`, `check: finite`, with the column, the count and the spellings), because no
model or metric reads them. Cells are found by their read value, after the column's declared reading.
When they mark missing observations, compose the source with those spellings declared missing, as in
`--reading load '{"missing": ["inf", "-inf"]}'`, and plan the composition; otherwise correct the
source with approval. `details.spellings` lists at most eight spellings of up to 64 characters; when
`spellings_total` is larger, find the rest in the source. A merge source declares them in the
`readings` of its `--sources` entry.

A verified result (`--result`) was read once, when it was made: its measurement cells are
plain numbers or empty. Commands that verify it do not ask again how to read a column its
producer read; a composition hands on the readings it recorded. A receipt beside a CSV is
not verification: the Python `inspect_csv` of such a CSV still asks. An unchanged plan made
by an earlier version that never asked about a column its reader now asks about is refused
as `PLAN_CHANGED` with `check: reading`, naming the column: plan again and answer the
question. An unchanged plan whose replay now asks another question, such as whether two
composed sources are segments of one series, is refused with `check: question`, naming the
question's reason: plan again and answer it. When the plan or a file it binds changed
instead, the refusal is `check: replay`: restore them. The Python `create_ingestion_plan`
asks the same questions as `data plan`, so a ready plan it made earlier while reading a code
such as `-999` as a number, or while treating undeclared sources as one series, is refused
this way.
Each column in the account also states the `origin` of its role: `declared`,
`structural` (from evidence such as consecutive row numbers or a 0/1 flag) or
`default` (from the dtype alone). A default is a candidate, not a decision.
What a plan declares is not asked about. Once `--features` is declared, a 0/1 column is not
asked about as a possible label, whether it is a feature or left out. A declared column, such
as an entity whose ids are 0 and 1, is never asked about as a label, nor offered as an entity
candidate. Once `--timestamp` or an explicit `--split-policy` is declared, no
other column is asked about as the clock: not several clocks, date parts, the format of an
unused clock column, or layouts and entities inferred from its repeated timestamps. The
declared clock's own reading is still asked about.

### Flags, categorical text and counters

Some columns show structure that does not decide their role. The account names what it sees, as a default
reason with one evidence key, and asks only where the answer changes the analysis:

- **Flags.** A column whose present cells are exactly `0` and `1`, with or without empty cells, or text that
  reads as true and false (`yes`/`no`, `TRUE`/`FALSE`, `y`/`n`, `t`/`f`, `on`/`off`, also mixed spellings on
  one side, such as `Yes`, `TRUE` and `y` against `no`, `FALSE` and `n`), is a flag. Text needs its reading
  declared first (`VALUE_READING_UNDECLARED`). In anomaly detection and classification, with neither the label
  nor the features declared, `LABEL_ROLE_AMBIGUOUS` asks in the same run whether the flag is the label or an
  input. A declared anomaly label written as text is read as events, `1` or `0`, so its reading is asked too.
  Words outside the vocabulary, such as `open`/`closed`, have no polarity to read: declare
  `--reading door '{"boolean": {"true": ["open"], "false": ["closed"]}}'` if they are a flag.
- **Categorical text.** Text with between 2 and 50 values that each recur, on average, at least five times
  carries `evidence.categorical` (`levels`, and `mean_run`, the mean run of one value in row order). It is an
  input only in forecasting, as a declared categorical covariate, which AI4TS target-encodes on training rows.
  A forecasting plan that would use it asks `CATEGORICAL_INPUT_UNDECLARED`: `past_input` declares it with
  `--covariate direction '{"role": "past", "kind": "categorical"}'`, and `leave_out` declares the inputs
  without it. A known-future or static covariate needs evidence, so declare it yourself. In other tasks a text
  column in `--features` is refused with `ARRAY_VALUES_INVALID`, `check: numeric`, naming the column, and so is
  a text forecast target.
- **Counters.** A numeric column that, in time order inside each entity, never decreases except at rare resets
  to its floor and a few small corrections carries `evidence.non_decreasing` (`resets`, `corrections`, and
  `order`: `time` for a clock, `rows` when rows stand in for time) and the reason "Never decreases except at
  resets: a cumulative counter or a trend. If it accumulates, data temporal plan --increments adds its increments."
  A noise-free trend looks the same, so nothing is asked. Equal rises
  (an index, an hour counter) are not hinted. When a temporal or grid aggregation asks `REDUCERS_UNDECLARED`,
  its `details.counters` names the counters among the features, and the question says that `last` keeps a
  counter's level and `sum` adds its levels. `data temporal plan --increments COLUMNS` adds a counter's increments
  beside its level, and `--counter-resets restart|missing` says how a reset is read (see
  [temporal preprocessing](temporal-preprocessing.md)).

`data plan --covariate COLUMN RULE` declares one covariate on the command line, with the same JSON object as a
`--covariates` file entry; it is repeatable and merges with `--covariates`. A column declared in both is refused
with `PLAN_OPTIONS_INVALID`. The plan's `covariate_roles` list each covariate's `role` and `kind`.

### Rows that stand in for time

Without a clock, nothing in the data shows that rows are in time order at a regular interval, so the temporal
tasks (forecasting, imputation, anomaly detection) ask `CLOCK_UNDECLARED`, whatever the split policy. Name the clock
with `--timestamp COLUMN` on `data plan` (first read it with `data compose --timestamp-column COLUMN` if it is not
written as ISO 8601), or declare `--rows-are-time` there. Only
`--split-policy row_order` on a source without a clock also declares it, for one series. A source with a clock
that the plan was not given asks `CLOCK_UNDECLARED` too, with that clock as the first choice (`--timestamp`) and
`--rows-are-time` as the second, so a plan never leaves a clock unused without saying so. Positions then stand in for time in the
split, the windows and the bootstrap, and gaps, irregular sampling and calendar effects cannot be detected.
`--rows-are-time` with `--timestamp`, or with a time basis or grid option, is refused with
`PLAN_OPTIONS_INVALID`. A ready plan records `request.rows_are_time: true` and `confirmation.time`, only when
declared, and its summary shows `rows_are_time: true`. Durations such as `24h` for `--window-size` need a clock:
without one they are refused with `PLAN_OPTIONS_INVALID`, `check: duration`.

A source without a clock records its value readings with `data compose --rows-are-time` instead of
`--timestamp-column` or `--date-parts`. The result records `rows_are_time: true` and no timestamp column, and
every plan of it through `--result` inherits the declaration; naming `--timestamp` against it is refused with
`PLAN_OVERRIDE_MISMATCH`. A reading question asked by a plan without a clock offers that command; a plan that
was not given `--timestamp` while the source has one ISO clock offers `data compose --timestamp-column` with
that clock.

A saved plan made without a clock under `chronological`, `entity` or `entity_chronological`, before this
declaration was required, now asks `CLOCK_UNDECLARED` on replay and is refused with `PLAN_CHANGED`, variant
`time_open`: plan again with `--rows-are-time`, or name the clock.

`analyze plan --rows-are-time` declares the same for an analysis without a clock; the plan stores it as the
`observation_index` time basis. It replaces `analyze plan --time-basis observation_index`, which is removed.

### Read non-ISO timestamps by a declared rule

AI4TS never guesses how to read a timestamp. A guess can swap day and month
within one column (`03/04/2026` and `13/04/2026` read as March and April), and
can read Unix seconds as nanoseconds after 1970. In generation 1 responses
(profile, time-basis, the planning, result and analysis commands), read the current `questions`
and their choices on `needs_input`. The saved record (role `record` in
`data.artifacts`), or an ingestion plan's column record (role `evidence`), keeps
`column_account.timestamp_rules`, with every compatible reading of a non-ISO
column and its time range. Temporal and reshape plans show the map, and merge
plans each source's map, under `data.unstable` for display only; inspection and
composition responses show it under `data.unstable.column_account`. Record the choice once with `data compose`:

```sh
ai4ts-cli data compose --input sales.csv --timestamp-column clock \
  --timestamp-format '%Y/%m/%d %H:%M:%S' --timezone Europe/Berlin --output clock
ai4ts-cli data compose --input meter.csv --timestamp-column clock \
  --epoch-unit s --output clock
```

The result stores the rule and replays it on inspection. Its data carry ISO
8601 UTC timestamps, so every later command reads them without a rule. A value
that does not fit the declared rule is refused. `data reshape plan` takes the
same `--timestamp-format` and `--epoch-unit` for a long table, and a merge source
declares `timestamp_format` or `epoch_unit` in its `--sources` entry. Other
commands that read a source timestamp column directly accept only ISO 8601 and
name the compose command otherwise.

Invalid calendar values, missing declared parts, and local times that the clock
skips fail, and an hour that the clock repeats needs `--repeated-hour`. The result records each input's SHA-256, output start position,
and row count. Subtract the output start from a derived row position to get that
file's zero-based record position. Keep the original files at their recorded
paths for independent verification. `--result clock` uses
`clock/data.csv` as the input and binds its lineage.

CSV inspection, time preview, ingestion planning, and per-file transform intake
accept up to 256 MiB and 10 million source cells. If a source exceeds either
limit, export a subset of its columns or process smaller per-entity CSV files.
`--features` selects model inputs after CSV intake. Composition also checks the
combined input bytes and the output bytes and cells. Reshape, merge, and other
temporal modes have separate output and declaration budgets.
Splitting sensors into entity groups to fit a limit gives up pooled training
across those groups. Split only if separate models per group are intended.

### Select an entity cohort

Use `data select-entities` to select complete entities from a wide time-series
table before preparing an ingestion plan. Provide either an original file
(`--input`) or a verified full result (`--result`), not both:

```sh
ai4ts-cli data select-entities --input series.csv --sample-id meter --timestamp time \
  --max-entities 64 --seed 2024 --output cohort --json
```

The seed and versioned hash ranking select text IDs without replacement. Each
selected entity keeps all its rows in their original order. Numeric-looking
IDs and NA-like text are not converted or collapsed. The operation does not
interpret unresolved measurements. A verified input result keeps its recorded
readings and lineage; do not select from an already selected cohort.

When `selected` is false, the parent already fits within the cap, and no
child is written. Otherwise the new directory contains the selected CSV and
its receipt. Inspect it and hand it over as `--result cohort` to `data plan`
to keep the verified binding. The original full parent must remain available
for verification. A cohort bounds evaluation; it does not authorize forecasts
for any excluded entities.

## Prepare a model input plan

The standalone `data plan` records roles, splits, and windows for model data
preparation. For this example, use a single series with enough observations
for training, validation, and test windows of eight records.

```sh
ai4ts-cli data plan --input source.csv --task imputation \
  --timestamp time --features temperature --split-policy chronological \
  --window-size 8 --output intake
```

Read `intake/preview.md` and use `intake/plan.json` once the plan is ready.

Every later reader of a plan reads its clock as UTC. A timestamp without an
offset is naive, so `data plan` and `analyze plan` ask about a naive clock
(`TIMEZONE_UNDECLARED`) before planning it. Declare `--timezone UTC` when the
timestamps are UTC. Local times in another zone are composed first, with
`data compose --timezone ZONE`, and the composition is planned with `--result`;
any other zone given here without a time-grid option is `TIMEZONE_INVALID`
(exit 2).

**Dates without a time of day** need no time zone. When no time in the column has one, `data compose`, `data plan`,
`analyze plan` and `data temporal plan` read the column as calendar days, each 24 hours long, and record that reading
(`calendar_days` in a composition, `confirmation.time` in a plan). Leave out `--timezone` for such a column: in a zone
that changes its clocks, some days would last 23 or 25 hours. `data merge plan` still asks, because the other source
can hold times of day.

A clock mixing naive
and offset timestamps is refused as `LOCAL_TIME_INVALID`. A plan made by an
earlier version of a naive clock is refused as `PLAN_CHANGED` with
`check: reading`: plan again and answer the question.
For multiple devices, declare `--sample-id` and choose a split that matches
the evaluation goal. For transformed data, pass the result directory
with `--result`; its kind is read from its `result.json`. When both `--result`
and `--input` are supplied, the input must point to that result's `data.csv`.

A saved result's `data.csv` keeps its lineage and units wherever it is given:
- `data plan`, `data time-basis`, `data profile`, `data inspect`, `analyze plan`
  and `data temporal plan` hand a result's `data.csv` given as `--input` (or as
  `FILE`) over exactly as `--result`, and report the resolved directory in a
  notice. In generation 1 JSON this is an info diagnostic.
  A verified parent appears as `data.derived_result` when available.
  `data inspect` then verifies and reports the result, as with
  `--result`; in both forms, `--sample-id` and `--timestamp` refine its column
  account.
- A result whose `data.csv` changed after it was written is
  `ARTIFACT_DIGEST_MISMATCH` (`STATE`, exit 1) in both forms, before the file is
  parsed.
- `data merge plan` declares a reshape or temporal run result given by path in
  `--sources` as that source's parent, with a notice. A composition or a merge
  result cannot be a merge parent and is refused.
- `data compose`, `data reshape plan` and `data convert` read original sources
  only, and refuse a result's data with `RESULT_INPUT_UNSUPPORTED` (`INPUT`,
  exit 1). So does array preparation without an ingestion plan.
- `data export-tsfm` reads a saved result given as `--input` or `--future` by
  its `data.csv`: it verifies the result and reads the values as the result
  recorded them, with a notice.
- A `result.json` beside `data.csv` that cannot be decoded is
  `RESULT_RECEIPT_INVALID` (`STATE`, exit 1): restore or regenerate the result.

A renamed copy of a result's data beside its `result.json` is refused as well;
a file the receipt records, such as a result's original `source.csv`, and a link
stay ordinary files.
To read a result's data as raw data, copy it to a directory without
`result.json`. Use `data inspect --result DIR --json` to check a saved result
with its receipt and recorded readings.
The [PyPOTS bridge](pypots-bridge.md) explains how to pass the plan to PyPOTS.
See [task data and exports](task-data-and-exports.md) for state, masks, and
task-specific outputs.

`data time-basis --json` shows entity and row counts, observed steps and
candidate-grid support. Compare `data.source.rows` with grid output size,
then match `data.finite_support` and the grid's `features` list by `column`.
An early question can precede measurement. A later question or refused grid
can retain measured support. The `timeseries-time-preview-v1` record preserves
complete source columns and role candidates, entity row and timestamp arrays,
duplicate and reversed row indices, any inherited split, and all feature
coverage records. A retry shown in a saved preview is not executable.
See [time representation](time-basis.md) for the live no-grid recovery and
the distinction between a saved decision and a preparation fix.

`data plan --json` includes per-role window counts and the plan digest.
To see those facts for an existing plan, run
`ai4ts-cli data plan-summary --plan PLAN.json --json`. It checks the plan's
recorded digest using the saved contents, without reopening the source CSV.
If an adjacent `column-account.json` exists, the command reads it as a
recorded plan document. Malformed JSON, a non-object document or a missing
`column_account` field gives `ANALYSIS_RECORD_INVALID` (`STATE`, exit 1);
restore the matching original document. A mismatching plan digest gives
`RESULT_BINDING_MISMATCH` (`STATE`, exit 1). An OS read failure gives
`FILE_INACCESSIBLE` (`ENVIRONMENT`, exit 1). A recorded analysis, plan or
verification document is distinct from a supplied declaration whose tool
authorship has not been established.

To reuse a confirmed time choice, save the complete `time_selection` object
from `plan.json` (role `plan` in `data.artifacts`) as its own JSON file and pass
it to `--time-selection`. The copy in a response's `data.unstable` is display
only.
To confirm a new choice, use `--time-basis` and `--time-confirmation` directly.

Forecast plans accept `--window-stride K`, a positive number of observations
between starts. The default is 1. With `--window-phase split` (the default),
each entity's first window in each split starts at that split's first record.
With `--window-phase aligned`, every split of every entity uses one grid of
starts, anchored to the earliest time in the source. An entity that starts later
joins that grid instead of counting from its own first record. Use `aligned` for
daily or fixed-time forecasting comparisons. For example, on an hourly grid,
stride 24 keeps the train, validation, and test forecast origins of all entities
at the same hour on a fixed-offset clock. Each window's history and complete horizon must fit in its
split. The `full` role uses the same spacing on the complete source and adds
one window ending at each entity's latest observation for live prediction.
That terminal window has no observed future targets.

For several entities, `--split-policy chronological` cuts all of them at the
same two times: the ones that leave the last 20% of the rows for testing and the
10% before them for validation. No entity then trains on a period in which
another is tested, which matters because one model learns from all of them. With
`entity_chronological` each entity is cut over its own time, so these periods
can overlap when entities start or end at different times. If all entities share
their clock, both policies give the same rows. A chronological split of several
entities needs a timestamp column. Imputation and anomaly detection plans take it
as well.

An entity that ends early has no windows in the later roles. An entity that
starts late may have no training window at all; a forecasting plan then asks
`UNTRAINED_SERIES_UNDECLARED`. Answer with `--untrained-series test-only` to
test the model on entities it never trained on, or `--untrained-series leave-out`
to remove them from every role, including `full`. With `test-only`, the rows of
these entities before the test period stay out of the scaler, the category codes
and validation; the plan lists them as `history_only`, and only the final
forecasts read them. The preview and
`data.shared_split` report the cutoffs and the entities that each role goes
without. Imputation and anomaly detection plans ask nothing: an entity needs only
one row in a role, and an imputation fills the gaps of every entity.

The forecast budget is 50 million input and target cells per role. The full
role bounds the other roles. If a plan exceeds the budget, its error gives the
smallest stride that fits or asks you to shorten the history or reduce input
features. The preview's array estimate excludes transient preparation and
model memory. Other tasks keep their 10 million window-cell budget.

## Export inputs for a forecasting foundation model

Use `data export-tsfm` to write raw-scale context and future CSVs and a
source-bound manifest. Declare known-future covariates with evidence and
provide their values for exactly the forecast horizon. Numeric and categorical
static covariates must be constant within each entity wherever observed.
Use absolute ISO 8601 timestamps. A clock or a numeric column whose reading
is open, such as a `-999` code or day-first dates, is asked about with the
column named, and with `--future` as its source when the future table holds
it; record its reading with `data compose` on that table and export the
composition's `data.csv` in its place. An original future table first inherits
the readings the history recorded, as the live forecast future does, so only
what stays open is asked. A saved result keeps the entity it
recorded when `--sample-id` is omitted. The forecast grid accepts fixed and calendar
offsets such as `1h`, `MS`, and `W-MON`. Omit `--sample-id` to generate
an entity ID for a single series. Generated grids use the 10 million cell limit.
See the declaration format, grid rules, and command example in [covariate roles](covariate-roles.md).
With `--json`, `data.artifacts` lists the two tables (role `data`, `part`
`context` or `future`) and the manifest (role `result`), and the other fields
repeat the manifest's: keys, ordered features and targets, `covariate_roles`
(one row per covariate, with its evidence when resolved), the horizon, grid and
source digests. A question about the input has no data at all, and no file of an
earlier export is reported.

## Run a local analysis

`analyze plan` records the analysis scope, method, and parameters. Use it for
diagnostics or fixed-origin forecast baselines. Install `ai4ts[analysis]` for
the diagnostic and plotting dependencies.

```sh
ai4ts-cli analyze capabilities --json
ai4ts-cli analyze plan --kind diagnostics --input source.csv \
  --timestamp time --features temperature --output diagnosis-plan
ai4ts-cli analyze run --input source.csv --plan diagnosis-plan/plan.json \
  --output diagnosis
ai4ts-cli analyze inspect --analysis diagnosis
```

For multiple devices, add `--sample-id` to the plan command to keep their
time series separate. See [general analysis](general-analysis.md)
for method assumptions and interpreting saved results.

## Sign in to Time-Series.AI

```sh
ai4ts-cli login
ai4ts-cli whoami
ai4ts-cli whoami --json
ai4ts-cli logout
```

Open the verification URL printed by `login` and approve the displayed code
in the dashboard. Use `login --no-browser` to open the URL yourself or on
another device. Press Ctrl+C to cancel sign-in (exit code 130).

`whoami` shows the account email and whether multi-factor authentication is
enabled. `logout` revokes the saved account token at the API that issued it and removes
it from this machine. If that server cannot be reached, the token is still
removed locally; revoke it from the dashboard's API tokens page.

With `--json`, these commands have no stage and publish only local facts. `login`
reports `signed_in`; it shows the verification code only on the user's own
terminal, never in the JSON or the captured streams, and without a terminal it
is refused before any sign-in starts: sign in without `--json` first. `whoami`
reports `mfa_enabled` only; the email never enters the response or its detail
file. `logout` reports `signed_out` (the local removal) and `revocation`:
`not_attempted` (no valid saved token), `acknowledged` (the server revoked it),
`unauthorized` (the server no longer accepted it) or `unconfirmed` (no
confirmation, with a warning to revoke it on the dashboard). A malformed saved
token is removed with a warning. An error has empty data.

The account API defaults to `https://api.time-series.ai`. Set an alternative
with `ai4ts-cli config set account_base_url URL` or the higher-priority
`TIMESERIESAI_ACCOUNT_BASE_URL` environment variable. The CLI accepts HTTPS
and permits HTTP for `localhost` and `127.0.0.1`. Run `login` again when
switching to a different account API URL. The account token shares the
`credentials` file with the model API key under separate settings.

## Call the remote service

The hosted service is coming soon. `service` will reach its API through
`ai4ts.client.TimeSeriesAI`. Files supplied to these commands are sent to the selected service.

```sh
ai4ts-cli config set api_key KEY
ai4ts-cli config set base_url URL
ai4ts-cli config show
```

`config set-key KEY` and `config set-url URL` are also supported. Shared account
settings live under `~/.timeseries_ai` or `TIMESERIESAI_HOME`. The `base_url`
setting goes in `config.toml` and `api_key` goes in the separate TOML
`credentials` file with permissions `0600` on POSIX. The AI4TS-specific home
defaults to the `ai4ts` subdirectory and can be set with `AI4TS_HOME`. The
`show` command reports the effective paths and masks the key.

The CLI and Python client use `TIMESERIESAI_API_KEY` and
`TIMESERIESAI_BASE_URL` before the stored values. Explicit arguments to
`TimeSeriesAI` take precedence, and the default URL is
`https://dash.time-series.ai`. AI4TS leaves the retired `~/.ai4ts` path untouched
and refuses settings directed inside it. A human invocation reports the retirement
once when it can create a private marker under
`${XDG_STATE_HOME:-~/.local/state}/ai4ts/retired-home-notified`. Machine output
never emits or consumes the notice.

```sh
ai4ts-cli service learn train.csv
# Set SESSION_ID to the ID printed by learn.
ai4ts-cli service --session-id "$SESSION_ID" forecast --steps 24
ai4ts-cli service --session-id "$SESSION_ID" impute incomplete.csv
ai4ts-cli service --session-id "$SESSION_ID" persist --alias experiment
ai4ts-cli service restore "$SESSION_ID"
```

Pass the ID printed by `learn` or `restore` as `--session-id` before the
task name. `impute`, `forecast`, `classify`, `detect`, `cluster`, and `clean`
use the specified session's data when the optional CSV is omitted. Missing
sessions, HTTP failures, and missing task results return a nonzero exit code.
HTTP 415 is reported as `SERVICE_MEDIA_UNSUPPORTED`. For an actual file upload,
the diagnostic may suggest a local inspection; local inspection does not prove
what the server will accept. For a file-free or unknown request it gives only
request-format advice. It never retries or proposes an executable step.

With `--json`, the service commands have no stage. Each reports its `operation`.
`learn`, `persist` and `restore` add `http_status`, the status of the service's
reply: the service accepted the request, which is not proof that it finished or
saved anything (HTTP 202 means accepted). The six tasks add `result_kind`
(`object`, `array`, `table` or `scalar`), the representation received; the JSON
response carries no result values and no preview, so read results in the human
output or through the Python client. Session IDs are never in JSON output.
For manual use, supply the ID from the terminal. An agent must not scrape it
or infer a remote retry from human output. A progress log this command
created is listed in `data.artifacts` as a `worker_log`, written on success and
left on an error, with one fixed line per progress event rather than the
service's text; a log that was removed or replaced is not listed, with a warning.
Nothing is retried. Settings commands report `setting` and `saved: true` (the local
write only), and `config show` reports `home` and `ai4ts_home` paths,
`api_key_configured`, and whether each endpoint is the default
(`default_service_url`, `default_account_url`), never the key or the URLs.
`version` reports `version`. Error messages for these commands are fixed text:
they never repeat an argument, a setting, a URL or the service's reply.
