# Public API

These Python imports support the integrations with PyPOTS and AgenticTSA.
The preparation, evaluation and analysis APIs retain the same input, artifact
and result contracts used by the corresponding CLI workflows.

## Data and planning

| Import from | Entry points |
| --- | --- |
| `ai4ts`, `ai4ts.client` | Package metadata, the `evaluation` namespace, and `TimeSeriesAI` |
| `ai4ts.cli`, `ai4ts.cli.data_cmd` | Click entry points `cli` and `data` |
| `ai4ts.data_protocols` | `create_reshape_plan` and convenience exports for `analyze_dataset`, `create_ingestion_plan`, `validate_ingestion_plan`, `plan_clock`, `create_analysis_plan`, `validate_analysis_plan`, `analysis_rows`, `render_ingestion_preview`, `preview_time_basis`, `read_source`, `prepare_for_pypots`, `reconstruct_from_predictions`, `reconstruct_semantic_csv`, `WindowEntry`, `WindowRegistry` |
| `ai4ts.data_protocols.preparation.covariates` | `resolve_covariates` |
| `ai4ts.data_protocols.preparation.forecast_inputs` | `categorical_columns`, `entity_groups`, `forecast_sample`, `input_layout`, `prepare_live_future` |
| `ai4ts.data_protocols.preparation.ingestion_plans` | `create_ingestion_plan`, `validate_ingestion_plan`, `plan_clock`: each row's entity, as text, and clock, as UTC instants with the offsets written, as every reader of a ready plan reads them |
| `ai4ts.data_protocols.profiling.analysis_plans` | `create_analysis_plan`, `validate_analysis_plan`, `analysis_rows`: the rows of a ready analysis plan, read in place as the plan read them (numbers, entity text, UTC instants). A plan made with `snapshot=False` keeps no copy of the source, takes the general CSV bound, and is refused by `diagnose` and `compare_baselines` |
| `ai4ts.data_protocols.profiling.analysis_source` | `read_analysis_source`: the source table as read for analysis, with features as numbers and other columns as text, never sorted or repaired, plus the normalized roles and the source inspection. It refuses a file over its size limit, invalid roles, unreadable or infinite measurements, empty entity IDs and a file that changes during the read, and asks how to read values that need a declared reading. `analysis_groups`: that table split by entity, in the original row order. `time_profile`: one group's timestamps as they are, with duplicate, reversed and unreadable rows named and nothing repaired |
| `ai4ts.data_protocols.preparation.ingestion_preview` | `render_ingestion_preview` |
| `ai4ts.data_protocols.preparation.plan_files` | `write_ingestion_plan`, `read_ingestion_plan` |
| `ai4ts.data_protocols.preparation.pipeline` | `prepare_for_pypots` |
| `ai4ts.data_protocols.preparation.reconstruction` | `reconstruct_from_predictions`, `reconstruct_semantic_csv` |
| `ai4ts.data_protocols.preparation.registry` | `WindowEntry`, `WindowRegistry`, `file_sha256` |
| `ai4ts.data_protocols.preparation.scaling` | `fit_scaler`, `load_scaler`, `save_scaler`, `scaler_state`, `state_sha256`, `training_sha256`, `transform_targets`, `transform_values`, `validate_scaler` |
| `ai4ts.data_protocols.preparation.source_data` | `read_source` |
| `ai4ts.data_protocols.preparation.task_state` | `validate_task_state` |
| `ai4ts.data_protocols.metadata.feature_semantics` | `prepare_feature_semantics`, `validate_semantic_binding` |
| `ai4ts.data_protocols.profiling.dataset` | `analyze_dataset` |
| `ai4ts.data_protocols.preparation.composition` | `compose_sources` |
| `ai4ts.data_protocols.temporal.entity_selection` | `select_entities`, `selection_parent`, `selection_history` |
| `ai4ts.data_protocols.temporal.time_basis` | `preview_time_basis` |
| `ai4ts.derived_sources` | `input_result`: recognize a derived result by its canonical data file; `result_reference`: the plan keyword for a saved result's `data.csv`, as the CLI hands `--input` over as `--result`; `recorded_timezone`: the time zone a composition recorded for its clock, for its own `data.csv` only, and with `plan=` only with the bytes that plan verified |

## Evaluation and analysis

| Import from | Entry points |
| --- | --- |
| `ai4ts.evaluation` | Protocol version constants, `build_registry_positions`, `prepare_imputation` |
| `ai4ts.evaluation.anomaly` | `ANOMALY_TEST_ARTIFACTS`, `AnomalyInput`, `build_plan`, `build_positions`, `rank_csv`, `score`, `verify_run` |
| `ai4ts.evaluation.imputation` | `ImputationPositions`, `ImputationSplit`, `build_causal_queries`, `build_positions`, `check_causal_queries`, `positions_from_mask`, `prepare_imputation`, `prepare_training`, `score`, `verify_causal_receipt`, `verify_run` |
| `ai4ts.evaluation.positions` | `POSITION_KEYS`, `build_registry_positions`, `positions_from_registry`, `read_forecast_source`, `seasonal_period` |
| `ai4ts.evaluation.receipts` | `IMPUTATION_TEST_ARTIFACTS`, `TEST_ARTIFACTS`, `artifact_hashes`, `check_artifacts`, `begin_test`, `commit_selection`, `complete_test`, `confirmatory_evidence`, `inspect_test_state`, `selection_resume_allowed`, `fail_test`, `read_json`, `read_receipts`, `read_recorded_task_state`, `read_run`, `recover_pending`, `recover_test`, `test_state`, `write_bytes`, `write_json`, `write_manifest`, `write_text` |
| `ai4ts.evaluation.sample_data` | `role_keys` |
| `ai4ts.evaluation.samples` | `SAMPLE_TEST_ARTIFACTS`, `build_positions`, `create_plan`, `load_split`, `prediction_table`, `read_tables`, `score`, `validate_source`, `verify_run`, `write_tables` |
| `ai4ts.evaluation.scoring` | `FORECAST_SELECTION_METRICS`, `block_steps`, `bootstrap_comparisons`, `forecast_selection_winner`, `raw_forecasts`, `score`, `test_report` |
| `ai4ts.evaluation.tables` | `FALLBACK_ENTITY_MEAN`, `FALLBACK_GLOBAL_MEAN`, `FALLBACK_REFERENCE`, `prediction_table`, `prediction_table_from_rows`, `read_tables`, `write_tables` |
| `ai4ts.evaluation.verification` | `compare_values`, `verify_run` |
| `ai4ts.analysis` | `adjust_confirmatory`, `available_methods`, `compare_baselines`, `diagnose`, `inspect_analysis`, `run_test` |
| `ai4ts.analysis.statistical_tests` | `TEST_RULES`, `adjust_confirmatory`, `check`, `evidence`, `run_test`, `stationarity_interpretation` |

For sample manifests with window provenance, `create_plan(..., embargo=None)`
keeps one window length between the end of an earlier role's last window and
the start of a later role's first window on each timeline. Supply an integer
`embargo` to increase that gap. New provenance plans record the gap. Saved
provenance plans without the field still verify with their original purge-only
split. With explicit entities, whole-entity splitting still keeps each timeline
within one role.

## Compatibility

Flat compatibility modules such as `ai4ts.data_protocols.ingestion` remain
importable and emit a `DeprecationWarning` with the replacement path. The old
names `_read_source`, `_prepare` and `_positions` also remain importable and
warn. Use `read_source`, `prepare_imputation` and `build_registry_positions`
respectively.
## Paired bootstrap

Use `ai4ts.evaluation.bootstrap.bootstrap_settings` to check a planned span and
record its scheme, block length, complete block count, replicates and seed.
`resampled_sums` and `resampled_indices` share the same moving-block draws for
additive statistics and for metrics recomputed from individual positions.
`paired_means` reduces sampled errors and counts to paired mean intervals, and
`percentile_interval` summarizes finite replicates. The forecasting hook
`ai4ts.evaluation.positions.forecast_bootstrap_grid` resolves shared origin
coordinates from the ingestion plan and source ordering columns.

When no block is declared, `default_block(span, floor, season, stride)` decides
it before the test split is opened: the larger of `floor`, the dependence the
evaluation itself creates, and the cube root of the test span, rounded up to
whole `season`s when 20 blocks still fit. All of them are time steps, while
`span` and the returned block count positions, one every `stride` steps. The
floor is the forecast horizon (`ai4ts.evaluation.scoring.forecast_block`), the
imputation window, or the longest labelled anomaly event before test.
`bootstrap_settings(...,
rule=...)` records the rule's inputs as `block_rule` and refuses a default that
leaves fewer than 20 blocks. Without timestamps, blocks count rows only when a
time-ordered split confirmed the row order, and several entities are refused
with `DEPENDENCE_GRID_INVALID`: row k of one entity is not the moment of row k
of another.

`ai4ts.evaluation.imputation_bootstrap.plan_bootstrap` checks the imputation
test grid from ordering columns. `paired_intervals` compares normalized MAE
as `macro_mae`, as `micro_mae` and per feature, using the training scale. `verify_intervals`
recomputes those comparisons on the caller's replayed held-out positions.

`ai4ts.evaluation.anomaly_bootstrap.period_overlap` names the entities that are
trained or validated while another one is tested, given the manifest's `entities` and the plan.
`ai4ts.evaluation.anomaly_bootstrap.plan_bootstrap` binds the anomaly
resampling unit without reading test labels. `interval_evidence` compares
point-label metrics at the frozen thresholds or whole-series top-1 hit rates.
Fewer than 20 test series give no interval.

`ai4ts.evaluation.classification_bootstrap.plan_bootstrap` binds entity
clusters, blocks of window start positions, or explicitly independent samples.
Fewer than 20 of any of these give no interval.
`paired_intervals` sums their confusion matrices to compute accuracy and
macro-F1 for each paired resample. See
[classification evaluation](classification-evaluation.md).
