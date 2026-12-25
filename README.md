<h3 align="center">AI4TS</h3>
<h3 align="center">AI for Time Series: open data and evaluation protocols for time-series analysis</h3>

AI4TS turns raw time-series files into verified, model-ready inputs and judges results under fixed protocols. Agents
and people use it to inspect a source, decide how time and columns should be read, prepare task data without leaking
information across splits, run prespecified statistical analyses, and evaluate candidates fairly. Planning and
transform steps write plans and results with hashes, so a result can be traced back to its source rows.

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

To install from source with the optional statistical backends:

```sh
git clone https://github.com/TimeSeries-AI/AI4TS.git
cd AI4TS
python -m pip install '.[analysis]'
```

The `analysis-forecasting` extra adds the plotting dependency for forecast-baseline figures.

## Quick start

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

With `--json`, read the envelope's `status`, `diagnostics`, `questions` and `next_steps`. If `complete` is false,
verify and read the detail file first. For [suggested steps](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/agent-contract.md#following-a-suggested-step),
check `requires_approval` and pass `argv` directly, never the display `command`.

Generation 1 covers the data queries (`data profile`, `data time-basis`,
`data convert`), which have no lifecycle stage, the data plans, whose `data.stage` is the saved
plan's status, and the data results (`data compose`, `data select-entities`, the temporal, reshape and merge runs, `data inspect` and
`data export-tsfm`), whose `data.stage` is the verified result record's status, and the four `analyze` commands,
whose `data.stage` is the saved plan's status or the verified analysis outcome; the service, account, settings and
`version` commands have no stage and publish only local facts, never credentials, session IDs or remote results.
Compact responses retain `payloads: 1` and keep at most `data.stage`. Data and analyze responses that describe a
source's columns list them in order in `data.columns`; the files a command writes or reads are listed in
`data.artifacts`.
See the [CLI guide](https://github.com/TimeSeries-AI/AI4TS/blob/main/docs/cli-guide.md) for fields by command.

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
credentials in a separate file, and AI4TS settings under `ai4ts/`. Set `TIMESERIES_AI_HOME` or `AI4TS_HOME` to move
them. The retired `~/.ai4ts` directory is left untouched and is no longer a settings location.

```sh
ai4ts-cli login
ai4ts-cli whoami
ai4ts-cli config show
```

## Contributing

Bug reports, feature requests and pull requests are welcome; please use the issue and pull request templates. Before
opening a pull request, run the tests and the pre-commit hooks:

```sh
python -m pip install '.[analysis]' pytest jsonschema hypothesis==6.173.2 pre-commit
python -m pytest tests -q
pre-commit run --all-files
```

## License

AI4TS is released under the [Apache License 2.0](https://github.com/TimeSeries-AI/AI4TS/blob/main/LICENSE).
