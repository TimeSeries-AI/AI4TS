<p align="center"><a href="https://time-series.ai"><img alt="AI4TS, by Time-Series.AI. Open data and evaluation protocols for time-series analysis. A folding ribbon of small grey and black dots flows from left to right behind the words." src="https://time-series.ai/assets/banners/ai4ts.png"></a></p>

AI4TS (AI for Time Series) turns raw time-series files into verified, model-ready inputs and judges results under fixed
protocols. Agents and people use it to inspect a source, decide how time and columns should be read, prepare task data
without leaking information across splits, run prespecified statistical analyses, and evaluate candidates fairly.
Planning and transform steps write plans and results with hashes, so a result can be traced back to its source rows.

AI4TS works with:
- [PyPOTS](https://github.com/WenjieDu/PyPOTS), which trains and evaluates models on the data AI4TS prepares;
- [AgenticTSA](https://time-series.ai), which drives AI4TS and PyPOTS from agent skills;
- the [Time-Series.AI](https://time-series.ai) platform, which AI4TS reaches through its account and service commands.

## What it covers

| Area | What AI4TS provides |
| --- | --- |
| Source inspection | Column types, missing cells, per-feature profiles, roles, declared units, and a time basis preview with a candidate grid |
| Explicit transforms | Long-to-wide reshape, exact-time merges of wide sources, physical-time preparation, and timestamps composed from date-part columns or from a date and a time column. Nothing is imputed or resampled unless requested |
| Task data plans | Roles, splits and windows for forecasting, imputation, classification, clustering and anomaly detection, with strided forecast windows, covariates, and size limits that report the next step |
| Model inputs | Window preparation and scaling for PyPOTS, and raw-scale context export for time-series foundation models |
| Evaluation protocols | Versioned forecasting, imputation, sample (classification and clustering) and anomaly protocols: selection on validation, one test access, receipts and verification |
| Statistical analysis | Diagnostics, fixed-origin forecast baselines, and prespecified tests such as Mann–Kendall (including seasonal and gap-aware variants) with multiplicity correction |
| Time-Series.AI | Device sign-in, shared account settings, and a client for the hosted service (coming soon) in `ai4ts-cli service` |

## Installation

AI4TS requires Python 3.10 or later.

```sh
python -m pip install ai4ts
```

The statistical tests need an extra: `python -m pip install 'ai4ts[analysis]'`. The `analysis-forecasting` extra adds the
plotting dependency for forecast-baseline figures.

## Quick start

Put your own CSV file and its column names in place of `source.csv`, `time` and `temperature`. The plan needs enough rows for
several windows and writes its files to the new folder `intake`. It asks about what the file does not say, such as the time zone.

```sh
ai4ts-cli --help
ai4ts-cli data inspect source.csv
ai4ts-cli data profile --input source.csv --json
ai4ts-cli data time-basis --input source.csv --timestamp time --features temperature
ai4ts-cli data plan --input source.csv --task imputation \
  --timestamp time --features temperature --split-policy chronological \
  --window-size 8 --output intake
ai4ts-cli analyze capabilities --json
```

With `--json`, each command returns its status, open questions and suggested next steps. An agent that reads these answers
should follow the [JSON contract](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/agent-contract.md); the
[CLI guide](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/cli-guide.md) lists the fields by command.

## Documentation

| Topic | Guide |
| --- | --- |
| Commands, JSON output and workflows | [ai4ts-cli guide](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/cli-guide.md), [CLI reference](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/cli.md) |
| Time basis and temporal preparation | [Time basis](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/time-basis.md), [Temporal preprocessing](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/temporal-preprocessing.md) |
| Reshape and merge | [Long-format ingestion](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/long-format-ingestion.md), [Merge](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/merge.md) |
| Columns, units and covariates | [Feature units](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/feature-units.md), [Covariate roles](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/covariate-roles.md) |
| Task data and exports | [Task data and exports](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/task-data-and-exports.md), [PyPOTS bridge](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/pypots-bridge.md) |
| Evaluation protocols | [Forecasting](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/forecast-evaluation.md), [Imputation](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/imputation-evaluation.md), [Anomaly detection](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/anomaly-evaluation.md), [Classification](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/classification-evaluation.md) |
| Statistical analysis | [Diagnostics, tests and baselines](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/general-analysis.md) |
| Python integration | [Public API](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/public-api.md) |

## Account settings

Account settings live in the shared Time-Series.AI home, `~/.timeseries_ai/` by default: a root `config.toml`,
credentials in a separate file, and AI4TS settings under `ai4ts/`. Set `TIMESERIESAI_HOME` or `AI4TS_HOME` to move
them. The retired `~/.ai4ts` directory is left untouched and is no longer a settings location.

These commands are for the hosted service. Everything else works without an account.

```sh
ai4ts-cli login
ai4ts-cli whoami
ai4ts-cli config show
```

## Contributing

Bug reports, feature requests and pull requests are welcome; please use the issue and pull request templates. Before
opening a pull request, run the tests and the pre-commit hooks:

```sh
python -m pip install '.[analysis]' pytest jsonschema hypothesis==6.168.5 pre-commit
python -m pytest tests -q
pre-commit run --all-files
```

## License

AI4TS is released under the [Apache License 2.0](https://github.com/TimeSeries-AI/AI4TS/blob/main/LICENSE).
