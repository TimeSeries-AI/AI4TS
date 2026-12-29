---
title: AI4TS
description: Inspect time-series files, prepare model inputs and evaluate predictions with AI4TS.
---

AI4TS is a Python package and command-line tool for working with time series. You can inspect missing readings,
define how to interpret timestamps and split data into windows for a model. AI4TS records input hashes so you can
trace prepared data back to its source. Its evaluation protocols let you compare candidates on validation data
and verify the scores from a single test run.

You can also run local diagnostics, [statistical tests](general-analysis.md) and forecast baselines. The package
includes a client for the hosted Time-Series.AI service, which is coming soon.

## Installation

AI4TS requires Python 3.10 or later. Install the base package with pip.

```sh
python -m pip install ai4ts
```

For optional analysis dependencies, choose one of the following installs.

| Install | What it adds |
| --- | --- |
| `python -m pip install 'ai4ts[analysis]'` | Matplotlib ≥3.7, SciPy ≥1.10 and statsmodels 0.15.0 |
| `python -m pip install 'ai4ts[analysis-forecasting]'` | Matplotlib ≥3.7 for forecast baseline figures |

## Quick start

In an empty directory, create a CSV with four hourly timestamps and one missing temperature reading.
Inspect the columns, then profile the series using `time` as the timestamp.

```sh
cat > sensor.csv <<'CSV'
time,temperature
2026-01-01T00:00:00,20.1
2026-01-01T01:00:00,20.3
2026-01-01T02:00:00,
2026-01-01T03:00:00,20.6
CSV
ai4ts-cli data inspect sensor.csv
ai4ts-cli data profile --input sensor.csv --timestamp time --json
```

The inspection reports one missing cell in `temperature`. The profile returns a JSON document with the
[command status and next steps](agent-contract.md). Next, the [CLI guide](cli-guide.md) shows how to plan a task and prepare
its data.

## Documentation

### Commands, JSON output and workflows

- [CLI guide](cli-guide.md) walks through common workflows.
- [CLI reference](cli.md) lists each command and its options.
- [JSON contract](agent-contract.md) explains statuses, diagnostics and suggested commands.

### Time basis and temporal preparation

- [Time basis](time-basis.md) shows how to interpret timestamps and preview a time grid.
- [Temporal preprocessing](temporal-preprocessing.md) covers planning and applying time transformations.

### Reshape and merge

- [Long-format ingestion](long-format-ingestion.md) turns rows of readings into feature columns.
- [Merge](merge.md) combines sources at matching timestamps.

### Columns, units and covariates

- [Feature units](feature-units.md) links declared units to source columns.
- [Covariate roles](covariate-roles.md) distinguishes historical inputs from values known in advance.

### Task data and exports

- [Task data and exports](task-data-and-exports.md) covers splits, windows and context exports.
- [PyPOTS bridge](pypots-bridge.md) explains how to prepare inputs for PyPOTS.

### Evaluation protocols

- [Forecasting](forecast-evaluation.md) covers forecast origins, horizons and scoring.
- [Imputation](imputation-evaluation.md) explains which values to hide and score.
- [Anomaly detection](anomaly-evaluation.md) covers threshold selection and evaluation.
- [Classification](classification-evaluation.md) covers sample splits, metrics and paired intervals.

### Statistical analysis

- [General analysis](general-analysis.md) covers diagnostics, statistical tests and forecast baselines.

### Python integration

- [Public API](public-api.md) lists supported Python imports.
