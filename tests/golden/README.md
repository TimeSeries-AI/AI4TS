# Data query responses

Each JSON file is a complete tsa-cli/1 response for the matching case in
`tests/test_query_payloads.py`. The ten outcome cases include a late grid
question and a refused grid. `profile-wide` also forces compaction at the
production 8 KiB bound.

Run each case in a fresh working directory. First use `load_child` to check
transport, including the detail file's path, size and SHA-256. Check the
reported artifact against the file at the expected path, its existence and
usability, and both identity fields when hashed. Verify source and parent
digests against their own files. Conversion outputs have no producer hash.
Check the written array against the input values.

Only then compare the full parsed document with the golden. Fixture paths
are already relative to the invocation directory. The temporary transport
locator disappears when reading the verified full response. No payload
paths, byte counts, digests or field values are masked.

The record sizes and hashes for profile-ok, profile-ask, time-grid, time-late
and time-refusal were checked against AI4TS 19ee55b with the same inputs.
Keep these as saved-byte regression checks. If an environment changes a
serialized value such as a pandas dtype, compare both versions in that
environment before updating fixtures.

# Data plan responses

The `plan-*`, `temporal-*`, `reshape-*`, `merge-*` and `summary-*` files are
complete responses for the matching cases in `tests/test_plan_payloads.py`.
Each case runs in a fresh working directory with relative paths.

Identity comes first: every listed artifact is the file at its presented path,
with its size and SHA-256, and the stage is the saved plan's own status. Only
then is the response normalized and compared. Normalization replaces the
working directory with `<cwd>`, which the envelope's suggested `plan-summary`
step contains. Temporal, reshape and merge plans record the producer's code
digest, so their plan file's size and SHA-256, and `unstable.producer`, are
masked after that check; any code change would otherwise change them. Nothing
else is masked.

# Data result responses

The `result-*` files are complete responses for the matching cases in
`tests/test_result_payloads.py`: compositions, the three preparation runs,
inspections and frame exports. Each case runs in a fresh working directory with
relative paths; inspections read copies of results made once per module.

Identity comes first: every listed artifact is the file at its presented path,
with its size and SHA-256; a derived result's digests are those of its
`result.json` and `data.csv`, and its plan digest, split status and missing
cells are its record's; the stage is present only where a record of this
invocation was verified. Only then is the response normalized and compared.
Normalization replaces the working directory with `<cwd>`. Result and failure
records, supervisor records, worker logs and reports hold the producer's code
digest, timings or environment, so their size and SHA-256, the derived
result's `result_sha256`, the plan digest, `unstable.producer`,
`unstable.semantic_version`, `unstable.worker_seconds` and a timeout's elapsed
seconds are masked after that check. Data files keep their digests.

# Analysis responses

The `analyze-*` files are complete responses for the matching cases in
`tests/test_analyze_payloads.py`: capabilities, plans, runs and inspections.
Each case runs in a fresh working directory with relative paths; runs and
inspections use copies of plans and bundles made once per module.

Identity comes first: every listed artifact is the file at its presented path,
with its size and SHA-256; a bundle's files are those its manifest binds; the
stage is the saved plan's status or the verified bundle's outcome, and each
method row is its record in `results.json`. Only then is the response
normalized and compared. Normalization replaces the working directory with
`<cwd>`. Plans, analysis records, results, ledgers, arrays, figures, reports and
worker logs hold the producer's code digest, package versions, timings or
rendering, so their size and SHA-256, the plan digest, package versions,
`unstable.producer` and a worker failure's message are masked after that check,
as is the path of an automatic detail record in a new temporary directory. The
source and its snapshot keep their digests.

# Service, account, settings and version responses

The `service-*` files are complete responses for the matching cases in
`tests/test_service_payloads.py`. Each case runs in a fresh working directory with its own shared settings home; every
request goes to an in-memory loopback fixture, so no network, account or credential is used. One private marker string
stands for every key, token, session ID, verification code, email and remote text the fixture returns, and every
transport checks that it appears in no response, captured stream or log.

Identity comes first: each listed log is the file this invocation created, at its presented path, with fixed progress
events only; the published facts equal the fixture's replies and the settings written. Only then is the response
normalized and compared. Normalization replaces the working directory with `<cwd>`, a temporary log directory with
`<temporary>`, the settings homes with `<home>` and the package version with `<package>`.
