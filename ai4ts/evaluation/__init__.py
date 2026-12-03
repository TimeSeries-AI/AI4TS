"""The AI4TS raw-unit time-series evaluation protocol."""

# SPDX-License-Identifier: Apache-2.0

FORECAST_PROTOCOL_VERSION = 1
IMPUTATION_PROTOCOL_VERSION = 1
ANOMALY_PROTOCOL_VERSION = 2
CLASSIFICATION_PROTOCOL_VERSION = 1
CLUSTERING_PROTOCOL_VERSION = 1


def __getattr__(name):
    if name == "build_registry_positions":
        from .positions import build_registry_positions

        return build_registry_positions
    if name == "prepare_imputation":
        from .imputation import prepare_imputation

        return prepare_imputation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
