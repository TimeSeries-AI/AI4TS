"""
Data protocols for the TimeSeries AI platform.

This subpackage defines the data formats, validation rules, and conversion utilities
used across all TimeSeries AI components (SDK, backend, model library).
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from .contracts.constants import (
    AT_LEAST_SAMPLE_NUM,
    CLAF_TARGET_SYMBOL,
    COL_NAME_SAMPLE_ID,
    COL_NAME_SAMPLE_LABEL,
    COL_NAME_STEP_LABEL,
    COL_NAME_TIMESTAMP,
    DEFAULT_ARTIFICIAL_MISSING_RATE,
    DEFAULT_FORECASTING_HORIZON,
    DEFAULT_N_ANCHOR_POINTS,
    DEFAULT_TS_CONTEXT_LEN,
    JSON_RESPONSE_PREFIX,
    RESERVED_COLUMNS,
    SUPPORTED_FILE_EXTENSIONS,
    SUPPORTED_FILE_TYPES,
    TEXT_RESPONSE_PREFIX,
)
from .contracts.enums import ColumnRole, FeatureType, InputFormat, MissingValueStrategy, ScalerType, TaskType
from .contracts.schemas import (
    ColumnDescriptor,
    DataUploadManifest,
    ProcessingConfig,
    ResultDescriptor,
    ScalerParams,
    TensorDescriptor,
    TimeSeriesMetadata,
)
from .contracts.validation import (
    ValidationError,
    validate_csv_file,
    validate_dataframe,
    validate_numpy_array,
    validate_processing_config,
)
from .preparation.covariates import export_tsfm_frames, validate_future_covariates

# Provider-free source-bound planning; preparation remains opt-in.
from .preparation.ingestion_plans import (
    create_ingestion_plan,
    inspect_csv,
    plan_clock,
    reads_calendar_days,
    validate_ingestion_plan,
)
from .preparation.ingestion_preview import render_ingestion_preview, verify_prepared_plan
from .preparation.pipeline import prepare_for_pypots
from .preparation.reconstruction import reconstruct_from_predictions, reconstruct_semantic_csv
from .preparation.registry import WindowEntry, WindowRegistry
from .preparation.source_data import read_source
from .preparation.source_splits import split_by_sample_id, split_source_rows
from .profiling.analysis_plans import analysis_rows, create_analysis_plan, validate_analysis_plan
from .profiling.dataset import DataProfile, DatasetStats, SchemaMapping, TimestampInfo, analyze_dataset
from .tabular.array_operations import (
    compute_n_samples,
    compute_sliding_stride,
    create_missing_mask,
    create_padding_mask,
    fill_and_get_mask,
    forward_fill,
    inject_artificial_missing,
    insert_anchor_points,
    pad_sequence,
    separate_features,
)
from .tabular.conversion import FeatureSeparator, TimeSeriesConverter
from .tabular.merge import create_merge_plan, inspect_merge_result, run_merge, validate_merge_plan
from .tabular.reshape import create_reshape_plan, validate_reshape_plan
from .tabular.reshape_results import inspect_reshape_result, run_reshape
from .temporal.plans import create_temporal_plan, validate_temporal_plan
from .temporal.results import inspect_temporal_result, run_temporal_preprocessing
from .temporal.time_basis import preview_time_basis

__all__ = [
    "AT_LEAST_SAMPLE_NUM",
    "CLAF_TARGET_SYMBOL",
    # Constants
    "COL_NAME_SAMPLE_ID",
    "COL_NAME_SAMPLE_LABEL",
    "COL_NAME_STEP_LABEL",
    "COL_NAME_TIMESTAMP",
    "DEFAULT_ARTIFICIAL_MISSING_RATE",
    "DEFAULT_FORECASTING_HORIZON",
    "DEFAULT_N_ANCHOR_POINTS",
    "DEFAULT_TS_CONTEXT_LEN",
    "JSON_RESPONSE_PREFIX",
    "RESERVED_COLUMNS",
    "SUPPORTED_FILE_EXTENSIONS",
    "SUPPORTED_FILE_TYPES",
    "TEXT_RESPONSE_PREFIX",
    # Schemas
    "ColumnDescriptor",
    "ColumnRole",
    # Profile
    "DataProfile",
    "DataUploadManifest",
    "DatasetStats",
    # Conversion
    "FeatureSeparator",
    "FeatureType",
    "InputFormat",
    "MissingValueStrategy",
    "ProcessingConfig",
    "ResultDescriptor",
    "ScalerParams",
    "ScalerType",
    "SchemaMapping",
    # Enums
    "TaskType",
    "TensorDescriptor",
    "TimeSeriesConverter",
    "TimeSeriesMetadata",
    "TimestampInfo",
    # Validation
    "ValidationError",
    # Registry
    "WindowEntry",
    "WindowRegistry",
    "analyze_dataset",
    "compute_n_samples",
    "compute_sliding_stride",
    "create_missing_mask",
    "create_padding_mask",
    "fill_and_get_mask",
    "forward_fill",
    "inject_artificial_missing",
    "insert_anchor_points",
    "pad_sequence",
    # Pipeline
    "prepare_for_pypots",
    "read_source",
    "reconstruct_from_predictions",
    "reconstruct_semantic_csv",
    # Utils
    "separate_features",
    "split_by_sample_id",
    "split_source_rows",
    "validate_csv_file",
    "validate_dataframe",
    "validate_numpy_array",
    "validate_processing_config",
]

__all__ += [
    "create_ingestion_plan",
    "inspect_csv",
    "plan_clock",
    "reads_calendar_days",
    "render_ingestion_preview",
    "validate_ingestion_plan",
    "verify_prepared_plan",
]

__all__ += ["create_temporal_plan", "inspect_temporal_result", "run_temporal_preprocessing", "validate_temporal_plan"]

__all__ += ["create_reshape_plan", "inspect_reshape_result", "run_reshape", "validate_reshape_plan"]

__all__ += ["preview_time_basis"]

__all__ += ["create_merge_plan", "inspect_merge_result", "run_merge", "validate_merge_plan"]

__all__ += ["export_tsfm_frames", "validate_future_covariates"]

__all__ += ["analysis_rows", "create_analysis_plan", "validate_analysis_plan"]
