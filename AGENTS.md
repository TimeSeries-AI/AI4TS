# AI4TS agent guide

## Project boundaries

AI4TS owns open time-series data contracts, evaluation protocols and local statistical analysis, plus access to
Time-Series.AI through `ai4ts.client.TimeSeriesAI` and the account commands.

- PyPOTS consumes AI4TS plans, positions and protocols, and owns model training, prediction and model-shaped H5
  packaging. AgenticTSA owns agent skills and orchestration. Keep AI4TS independent of PyPOTS, AgenticTSA and
  sktime: no imports from them.
- AI4TS never trains models. Forecast baselines (last value, seasonal naive) stay in NumPy.

## Package layout

| Path | Owns |
| --- | --- |
| `ai4ts/data_protocols/contracts/` | Schemas, enums, constants, validation, fingerprints, and all size limits (`limits.py`) |
| `ai4ts/data_protocols/profiling/`, `metadata/` | Dataset profiles, feature semantics, units and column roles |
| `ai4ts/data_protocols/temporal/` | Time basis, date-part composition, temporal plans, results and verification |
| `ai4ts/data_protocols/tabular/` | Conversion, reshape, merge and tensor sample helpers |
| `ai4ts/data_protocols/preparation/` | Ingestion plans and previews, splits, windows, covariates, scaling, task data, exports and the PyPOTS pipeline |
| `ai4ts/evaluation/` | Versioned evaluation protocols: positions, tables, scoring, receipts and verification for forecasting, imputation, samples and anomalies |
| `ai4ts/analysis/` | Diagnostics, prespecified statistical tests, multiplicity correction, baselines and saved analysis evidence |
| `ai4ts/cli/` | Command registration, option parsing, dispatch and output only |
| `ai4ts/client.py`, `ai4ts/home_config.py` | The Time-Series.AI service client, account settings and credentials |
| `ai4ts/file_conversion.py`, `ai4ts/derived_sources.py` | File-format dispatch and discovery of derived sources |
| `ai4ts/_deprecations.py` and the flat modules in `ai4ts/data_protocols/` | Deprecated import paths kept for released downstream versions |

New code goes in the subpackage that owns the responsibility, not in the flat compatibility modules. Use full words in
module names, and keep modules under about 400 lines unless they are cohesive.

## Public interface

- `docs/public-api.md` lists the supported imports. `tests/test_external_interface.py` pins them. Change both together,
  and treat removals and signature changes as breaking.
- Deprecated paths and the old underscore names must keep working and emit a `DeprecationWarning` that names the
  replacement. Removing them is a release decision.
- `click` is imported only under `ai4ts/cli/`; `tests/test_package_structure.py` enforces this and the CLI help
  snapshot.

## Data, evaluation and analysis contracts

- Preserve column roles, units, time semantics, source lineage and split boundaries. Keep NaN by default. Apply
  filling, resampling or other transformations only when requested. Keep 2D tables and 3D samples explicit, and
  require the caller to choose an NPZ key.
- Every plan and artifact records hashes of its inputs. A default option must reproduce the earlier plan exactly, so
  saved plans keep validating.
- Evaluation protocols select on validation and access test data once. Write receipts and keep verification able to
  recompute every reported number. Version a protocol when its scoring or artifacts change.
- Statistical tests are prespecified in a plan before they run. Report unavailable results with their reason. Apply
  the declared multiplicity correction, and never drop a hypothesis silently.
- Size limits live only in `contracts/limits.py`. Every limit error states the measured value, the limit and a
  concrete next step.

## CLI conventions

- `--json` prints one `ai4ts-cli-summary-v1` document of at most 8 KiB on stdout with `status`, `errors`, `notices`,
  `next_steps` and `artifacts`. Diagnostics go to stderr. Errors name the option or file to change.
- Update `docs/cli-guide.md` and the help snapshot for CLI changes.
- Keep remote operations in `ai4ts/client.py` and their wrappers in `ai4ts/cli/services.py`. Service errors return a
  failing exit code. Use mocks in service and account tests, and keep credentials out of logs, output and fixtures.

## Local verification

- Manage dependencies in `requirements/` and declare extras in `pyproject.toml`. Do not add a hard dependency
  without the maintainer's agreement.
- Install and test from the repository root:

  ```sh
  python -m pip install '.[analysis]' pytest 'benchpots==1'
  python -m pytest tests -q
  ```

  Run the affected tests first, then the full suite.
- Run `pre-commit run --all-files`. Use the repository's 120-column style.
- In new Python files, place this header below the module docstring:

  ```python
  # Created by Wenjie Du <wdu@time-series.ai>
  # SPDX-License-Identifier: Apache-2.0
  ```

- Write code, docs, commit messages and pull request text in English. Do not add AI or assistant attribution.
- A global gitignore may exclude `*.md`; add Markdown files with `git add -f`.
