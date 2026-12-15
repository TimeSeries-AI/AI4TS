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
