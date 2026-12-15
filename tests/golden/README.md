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
