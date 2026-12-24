"""Keep AI4TS imports used by PyPOTS and AgenticTSA available."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from importlib import import_module

import pytest

# Scanned from PyPOTS pypots/ and tests/ and AgenticTSA src/ and tests/.
EXTERNAL_IMPORTS = (
    ("ai4ts", None),
    ("ai4ts", "evaluation"),
    ("ai4ts.analysis", "adjust_confirmatory"),
    ("ai4ts.analysis", "available_methods"),
    ("ai4ts.analysis", "compare_baselines"),
    ("ai4ts.analysis", "diagnose"),
    ("ai4ts.analysis", "inspect_analysis"),
    ("ai4ts.analysis", "run_test"),
    ("ai4ts.analysis.statistical_tests", "TEST_RULES"),
    ("ai4ts.analysis.statistical_tests", "adjust_confirmatory"),
    ("ai4ts.analysis.statistical_tests", "check"),
    ("ai4ts.analysis.statistical_tests", "evidence"),
    ("ai4ts.analysis.statistical_tests", "run_test"),
    ("ai4ts.analysis.statistical_tests", "stationarity_interpretation"),
    ("ai4ts.cli", "cli"),
    ("ai4ts.cli.data_cmd", "data"),
    ("ai4ts.client", "TimeSeriesAI"),
    ("ai4ts.data_protocols", "analyze_dataset"),
    ("ai4ts.data_protocols", "create_ingestion_plan"),
    ("ai4ts.data_protocols", "create_reshape_plan"),
    ("ai4ts.data_protocols", "read_source"),
    ("ai4ts.data_protocols", "reconstruct_semantic_csv"),
    ("ai4ts.data_protocols.metadata.feature_semantics", "prepare_feature_semantics"),
    ("ai4ts.data_protocols.metadata.feature_semantics", "validate_semantic_binding"),
    ("ai4ts.data_protocols.preparation", "pipeline"),
    ("ai4ts.data_protocols.preparation.covariates", "resolve_covariates"),
    ("ai4ts.data_protocols.preparation.forecast_inputs", "categorical_columns"),
    ("ai4ts.data_protocols.preparation.forecast_inputs", "entity_groups"),
    ("ai4ts.data_protocols.preparation.forecast_inputs", "forecast_sample"),
    ("ai4ts.data_protocols.preparation.forecast_inputs", "input_layout"),
    ("ai4ts.data_protocols.preparation.forecast_inputs", "prepare_live_future"),
    ("ai4ts.data_protocols.preparation.ingestion_plans", None),
    ("ai4ts.data_protocols.preparation.ingestion_plans", "create_ingestion_plan"),
    ("ai4ts.data_protocols.preparation.ingestion_plans", "plan_clock"),
    ("ai4ts.data_protocols.preparation.ingestion_plans", "reads_calendar_days"),
    ("ai4ts.data_protocols.preparation.ingestion_plans", "validate_ingestion_plan"),
    ("ai4ts.data_protocols.preparation.ingestion_preview", "render_ingestion_preview"),
    ("ai4ts.data_protocols.preparation.pipeline", "prepare_for_pypots"),
    ("ai4ts.data_protocols.preparation.plan_files", "write_ingestion_plan"),
    ("ai4ts.data_protocols.preparation.reconstruction", "reconstruct_from_predictions"),
    ("ai4ts.data_protocols.preparation.reconstruction", "reconstruct_semantic_csv"),
    ("ai4ts.data_protocols.preparation.registry", "WindowEntry"),
    ("ai4ts.data_protocols.preparation.registry", "WindowRegistry"),
    ("ai4ts.data_protocols.preparation.registry", "file_sha256"),
    ("ai4ts.data_protocols.preparation.scaling", "fit_scaler"),
    ("ai4ts.data_protocols.preparation.scaling", "load_scaler"),
    ("ai4ts.data_protocols.preparation.scaling", "save_scaler"),
    ("ai4ts.data_protocols.preparation.scaling", "scaler_state"),
    ("ai4ts.data_protocols.preparation.scaling", "state_sha256"),
    ("ai4ts.data_protocols.preparation.scaling", "training_sha256"),
    ("ai4ts.data_protocols.preparation.scaling", "transform_targets"),
    ("ai4ts.data_protocols.preparation.scaling", "transform_values"),
    ("ai4ts.data_protocols.preparation.scaling", "validate_scaler"),
    ("ai4ts.data_protocols.preparation.source_data", "read_source"),
    ("ai4ts.data_protocols.preparation.task_state", "validate_task_state"),
    ("ai4ts.data_protocols.profiling.analysis_source", "analysis_groups"),
    ("ai4ts.data_protocols.profiling.analysis_source", "read_analysis_source"),
    ("ai4ts.data_protocols.profiling.analysis_source", "time_profile"),
    ("ai4ts.data_protocols.profiling.dataset", "analyze_dataset"),
    ("ai4ts.data_protocols.preparation.composition", "compose_sources"),
    ("ai4ts.data_protocols.temporal.time_basis", "preview_time_basis"),
    ("ai4ts.data_protocols.temporal.entity_selection", "select_entities"),
    ("ai4ts.data_protocols.temporal.entity_selection", "selection_parent"),
    ("ai4ts.data_protocols.temporal.entity_selection", "selection_history"),
    ("ai4ts.derived_sources", "input_result"),
    ("ai4ts.derived_sources", "recorded_timezone"),
    ("ai4ts.derived_sources", "result_reference"),
    ("ai4ts.evaluation", "ANOMALY_PROTOCOL_VERSION"),
    ("ai4ts.evaluation", "CLASSIFICATION_PROTOCOL_VERSION"),
    ("ai4ts.evaluation", "CLUSTERING_PROTOCOL_VERSION"),
    ("ai4ts.evaluation", "FORECAST_PROTOCOL_VERSION"),
    ("ai4ts.evaluation", "IMPUTATION_PROTOCOL_VERSION"),
    ("ai4ts.evaluation", "build_registry_positions"),
    ("ai4ts.evaluation", "prepare_imputation"),
    ("ai4ts.evaluation.anomaly", "ANOMALY_TEST_ARTIFACTS"),
    ("ai4ts.evaluation.anomaly", "AnomalyInput"),
    ("ai4ts.evaluation.anomaly", "build_plan"),
    ("ai4ts.evaluation.anomaly", "build_positions"),
    ("ai4ts.evaluation.anomaly", "rank_csv"),
    ("ai4ts.evaluation.anomaly", "score"),
    ("ai4ts.evaluation.anomaly", "verify_run"),
    ("ai4ts.evaluation.imputation", "ImputationPositions"),
    ("ai4ts.evaluation.imputation", "ImputationSplit"),
    ("ai4ts.evaluation.imputation", "build_causal_queries"),
    ("ai4ts.evaluation.imputation", "build_positions"),
    ("ai4ts.evaluation.imputation", "check_causal_queries"),
    ("ai4ts.evaluation.imputation", "positions_from_mask"),
    ("ai4ts.evaluation.imputation", "prepare_imputation"),
    ("ai4ts.evaluation.imputation", "prepare_training"),
    ("ai4ts.evaluation.imputation", "score"),
    ("ai4ts.evaluation.imputation", "verify_causal_receipt"),
    ("ai4ts.evaluation.imputation", "verify_run"),
    ("ai4ts.evaluation.positions", "POSITION_KEYS"),
    ("ai4ts.evaluation.positions", "build_registry_positions"),
    ("ai4ts.evaluation.positions", "positions_from_registry"),
    ("ai4ts.evaluation.positions", "read_forecast_source"),
    ("ai4ts.evaluation.positions", "seasonal_period"),
    ("ai4ts.evaluation.receipts", "IMPUTATION_TEST_ARTIFACTS"),
    ("ai4ts.evaluation.receipts", "TEST_ARTIFACTS"),
    ("ai4ts.evaluation.receipts", "artifact_hashes"),
    ("ai4ts.evaluation.receipts", "check_artifacts"),
    ("ai4ts.evaluation.receipts", "complete_test"),
    ("ai4ts.evaluation.receipts", "read_json"),
    ("ai4ts.evaluation.receipts", "read_receipts"),
    ("ai4ts.evaluation.receipts", "read_run"),
    ("ai4ts.evaluation.receipts", "begin_test"),
    ("ai4ts.evaluation.receipts", "confirmatory_evidence"),
    ("ai4ts.evaluation.receipts", "fail_test"),
    ("ai4ts.evaluation.receipts", "recover_test"),
    ("ai4ts.evaluation.receipts", "test_state"),
    ("ai4ts.evaluation.receipts", "commit_selection"),
    ("ai4ts.evaluation.receipts", "recover_pending"),
    ("ai4ts.evaluation.receipts", "write_bytes"),
    ("ai4ts.evaluation.receipts", "write_json"),
    ("ai4ts.evaluation.receipts", "write_manifest"),
    ("ai4ts.evaluation.receipts", "write_text"),
    ("ai4ts.evaluation.sample_data", "role_keys"),
    ("ai4ts.evaluation.samples", "SAMPLE_TEST_ARTIFACTS"),
    ("ai4ts.evaluation.samples", "build_positions"),
    ("ai4ts.evaluation.samples", "create_plan"),
    ("ai4ts.evaluation.samples", "load_split"),
    ("ai4ts.evaluation.samples", "prediction_table"),
    ("ai4ts.evaluation.samples", "read_tables"),
    ("ai4ts.evaluation.samples", "score"),
    ("ai4ts.evaluation.samples", "validate_source"),
    ("ai4ts.evaluation.samples", "verify_run"),
    ("ai4ts.evaluation.samples", "write_tables"),
    ("ai4ts.evaluation.scoring", "FORECAST_SELECTION_METRICS"),
    ("ai4ts.evaluation.scoring", "block_steps"),
    ("ai4ts.evaluation.scoring", "bootstrap_comparisons"),
    ("ai4ts.evaluation.bootstrap", "bootstrap_settings"),
    ("ai4ts.evaluation.bootstrap", "resampled_sums"),
    ("ai4ts.evaluation.bootstrap", "resampled_indices"),
    ("ai4ts.evaluation.bootstrap", "paired_means"),
    ("ai4ts.evaluation.bootstrap", "percentile_interval"),
    ("ai4ts.evaluation.anomaly_bootstrap", "plan_bootstrap"),
    ("ai4ts.evaluation.anomaly_bootstrap", "interval_evidence"),
    ("ai4ts.evaluation.classification_bootstrap", "plan_bootstrap"),
    ("ai4ts.evaluation.classification_bootstrap", "paired_intervals"),
    ("ai4ts.evaluation.imputation_bootstrap", "plan_bootstrap"),
    ("ai4ts.evaluation.imputation_bootstrap", "paired_intervals"),
    ("ai4ts.evaluation.imputation_bootstrap", "verify_intervals"),
    ("ai4ts.evaluation.positions", "forecast_bootstrap_grid"),
    ("ai4ts.evaluation.scoring", "forecast_selection_winner"),
    ("ai4ts.evaluation.scoring", "raw_forecasts"),
    ("ai4ts.evaluation.scoring", "score"),
    ("ai4ts.evaluation.scoring", "test_report"),
    ("ai4ts.evaluation.tables", "FALLBACK_ENTITY_MEAN"),
    ("ai4ts.evaluation.tables", "FALLBACK_GLOBAL_MEAN"),
    ("ai4ts.evaluation.tables", "FALLBACK_REFERENCE"),
    ("ai4ts.evaluation.tables", "prediction_table"),
    ("ai4ts.evaluation.tables", "prediction_table_from_rows"),
    ("ai4ts.evaluation.tables", "read_tables"),
    ("ai4ts.evaluation.tables", "write_tables"),
    ("ai4ts.evaluation.verification", "compare_values"),
    ("ai4ts.evaluation.verification", "verify_run"),
)


@pytest.mark.parametrize("module, name", EXTERNAL_IMPORTS)
@pytest.mark.filterwarnings(r"error:ai4ts\.:DeprecationWarning")
def test_external_import(module, name):
    if name is None:
        import_module(module)
    else:
        imported = __import__(module, fromlist=[name])
        getattr(imported, name)


def test_deprecated_imports_still_work_and_warn():
    # Import shims in a fresh interpreter regardless of the suite's collection order.
    script = """
from importlib import import_module
from warnings import catch_warnings, simplefilter

prefix = "ai4ts.data_protocols."
modules = (
    ("analysis", "profiling.analysis_plans"),
    ("constants", "contracts.constants"),
    ("conversion", "tabular.conversion"),
    ("covariates", "preparation.covariates"),
    ("enums", "contracts.enums"),
    ("forecast_inputs", "preparation.forecast_inputs"),
    ("forecast_windows", "preparation.forecast_windows"),
    ("ingestion", "preparation.ingestion_plans"),
    ("limits", "contracts.limits"),
    ("merge", "tabular.merge"),
    ("merge_artifacts", "tabular.merge_artifacts"),
    ("pipeline", "preparation.pipeline"),
    ("preprocessing", "preparation.scaling"),
    ("profile", "profiling.dataset"),
    ("registry", "preparation.registry"),
    ("reshape", "tabular.reshape"),
    ("reshape_artifacts", "tabular.reshape_artifacts"),
    ("schemas", "contracts.schemas"),
    ("semantic_identity", "metadata.semantic_identity"),
    ("semantics", "metadata.feature_semantics"),
    ("task_data", "preparation.task_data"),
    ("temporal_artifacts", "temporal.artifacts"),
    ("temporal_preprocessing", "temporal.plans"),
    ("time_basis", "temporal.time_basis"),
    ("utils", "tabular.array_operations"),
    ("validation", "contracts.validation"),
)
for old, new in modules:
    with catch_warnings(record=True) as seen:
        simplefilter("always", DeprecationWarning)
        legacy = import_module(prefix + old)
    assert any(w.category is DeprecationWarning and prefix + old in str(w.message)
               and prefix + new in str(w.message) for w in seen), (old, new, seen)
    if old == "time_basis":
        selection = prefix + "temporal.selection"
        assert any(selection in str(w.message) for w in seen)
        assert legacy.preview_time_basis is import_module(prefix + new).preview_time_basis
        assert legacy.create_time_selection_plan is import_module(selection).create_time_selection_plan
    else:
        assert legacy is import_module(prefix + new)

for old_module, old, new_module, new in (
    (prefix + "pipeline", "_read_source", prefix + "preparation.source_data", "read_source"),
    (prefix + "preparation.pipeline", "_read_source", prefix + "preparation.source_data", "read_source"),
    (prefix + "preparation.source_data", "_read_source", prefix + "preparation.source_data", "read_source"),
    ("ai4ts.evaluation.imputation", "_prepare", "ai4ts.evaluation.imputation", "prepare_imputation"),
    ("ai4ts.evaluation.positions", "_positions", "ai4ts.evaluation.positions", "build_registry_positions"),
):
    module = import_module(old_module)
    with catch_warnings(record=True) as seen:
        simplefilter("always", DeprecationWarning)
        value = getattr(module, old)
    assert value is getattr(import_module(new_module), new)
    assert any(w.category is DeprecationWarning and f"{new_module}.{new}" in str(w.message)
               for w in seen), (old, new, seen)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
