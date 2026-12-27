"""Versioned, model-independent evaluation tables."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.refusals import refusal

from . import FORECAST_PROTOCOL_VERSION
from .positions import POSITION_KEYS
from .receipts import write_text

FALLBACK_SUFFIX = "__fallback"
FALLBACK_REFERENCE = 1
FALLBACK_ENTITY_MEAN = 2
FALLBACK_GLOBAL_MEAN = 3


@dataclass(frozen=True)
class TableSchema:
    """Task-specific keys, text fields and protocol version for a stored table."""

    name: str
    version: int
    keys: tuple[str, ...]
    text_fields: tuple[str, ...]


FORECAST_TABLE_SCHEMA = TableSchema(
    "Forecast",
    FORECAST_PROTOCOL_VERSION,
    tuple(POSITION_KEYS),
    ("entity", "origin_time", "target_time", "target"),
)


def _schema(positions):
    return getattr(positions, "table_schema", FORECAST_TABLE_SCHEMA)


@dataclass(frozen=True)
class PredictionTable:
    """Raw predictions in canonical position order, bound to a positions digest."""

    positions_sha256: str
    values: np.ndarray
    fallback: np.ndarray | None = None


def _check_table(positions, table):
    if table.positions_sha256 != positions.sha256 or table.values.shape != positions.truth.shape:
        raise refusal(
            ValueError(f"Prediction table does not match {_schema(positions).name.lower()} evaluation positions."),
            "EVALUATION_POSITIONS_MISMATCH",
            variant="bound",
            details={
                "check": "table_binding",
                "expected_count": int(positions.truth.size),
                "actual_count": int(table.values.size),
            },
        )
    if not np.isfinite(table.values[positions.mask]).all():
        if _schema(positions) != FORECAST_TABLE_SCHEMA:
            raise ValueError("Predictions must be finite at every scorable position.")
        raise ValueError("Forecasts must match validation target shape and be finite at every scorable position.")
    if table.fallback is not None and (
        table.fallback.shape != positions.truth.shape
        or not np.isin(
            table.fallback,
            [0, FALLBACK_REFERENCE, FALLBACK_ENTITY_MEAN, FALLBACK_GLOBAL_MEAN],
        ).all()
    ):
        raise ValueError("Invalid forecast fallback codes or shape.")


def prediction_table(positions, values, *, fallback=None):
    """Bind a raw array in canonical order to its evaluation positions."""
    table = PredictionTable(
        positions.sha256,
        np.asarray(values, dtype=np.float64),
        None if fallback is None else np.asarray(fallback),
    )
    _check_table(positions, table)
    return table


def prediction_table_from_rows(positions, rows):
    """Align keyed rows in arbitrary order with 'prediction' and optional 'fallback' columns."""
    schema = _schema(positions)
    keys = list(schema.keys)
    expected = pd.MultiIndex.from_frame(positions.frame[keys])
    indexed = rows.set_index(keys)
    if not indexed.index.is_unique or len(indexed) != len(expected) or not expected.isin(indexed.index).all():
        raise ValueError(f"Prediction rows must contain each {schema.name.lower()} evaluation key exactly once.")
    aligned = indexed.reindex(expected)
    shape = positions.truth.shape
    fallback = aligned["fallback"].to_numpy().reshape(shape) if "fallback" in aligned else None
    return prediction_table(positions, aligned["prediction"].to_numpy().reshape(shape), fallback=fallback)


def write_tables(path, positions, tables):
    """Store named prediction columns and fallback codes, returning their protocol receipt."""
    frame = positions.frame.copy()
    for method, table in tables.items():
        if method in frame or not method or method.endswith(FALLBACK_SUFFIX):
            raise ValueError(f"Invalid {_schema(positions).name.lower()} column name: {method!r}.")
        _check_table(positions, table)
        frame[method] = table.values.ravel()
        if table.fallback is not None:
            frame[method + FALLBACK_SUFFIX] = table.fallback.astype(int).ravel()
    write_text(path, frame.to_csv(index=False, lineterminator="\n"))
    return table_receipt(path, positions)


def table_receipt(path, positions):
    """Bind stored table bytes to the protocol version and the positions with truth."""
    schema = _schema(positions)
    return {
        "version": schema.version,
        **({key: positions.settings[key] for key in ("context", "delay")} if schema.name == "Imputation" else {}),
        "positions_sha256": positions.sha256,
        "table_sha256": file_sha256(path),
    }


def check_table_receipt(path, positions, receipt):
    if receipt != table_receipt(path, positions):
        raise refusal(
            ValueError(f"{_schema(positions).name} protocol receipt mismatch for {path.name}."),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The evaluation evidence differs from its bound protocol.",
            details={"field": "evaluation", "check": "protocol"},
        )


def read_tables(path, positions, methods, *, receipt=None):
    """Authenticate and read the requested method columns against canonical positions."""
    if receipt is not None:
        check_table_receipt(path, positions, receipt)
    schema = _schema(positions)
    text_fields = schema.text_fields
    table = pd.read_csv(
        path,
        dtype=dict.fromkeys(text_fields, str),
        keep_default_na=False,
        na_values={column: [""] for column in ["truth", *methods]},
        float_precision="round_trip",
    )
    expected = positions.frame
    columns = set(expected) | set(methods)
    if (
        len(table) != len(expected)
        or not columns <= set(table)
        or set(table) - columns - {name + FALLBACK_SUFFIX for name in methods}
    ):
        raise refusal(
            ValueError(f"{schema.name} columns or row count mismatch in {path.name}."),
            "ANALYSIS_BINDING_MISMATCH",
            variant="restore",
            details={"check": "shape", "path": path.name},
        )
    for column in expected:
        if column in text_fields:
            valid = np.array_equal(table[column], expected[column].fillna("").astype(str))
        else:
            valid = np.array_equal(
                table[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                equal_nan=True,
            )
        if not valid:
            raise refusal(
                ValueError(f"Source alignment or truth mismatch in {path.name} column {column}."),
                "RESULT_BINDING_MISMATCH",
                variant="bound",
                message="The evaluation evidence differs from its bound alignment.",
                details={"field": "evaluation", "check": "alignment"},
            )
    shape = positions.truth.shape
    return {
        name: prediction_table(
            positions,
            table[name].to_numpy(dtype=float).reshape(shape),
            fallback=table[name + FALLBACK_SUFFIX].to_numpy().reshape(shape)
            if name + FALLBACK_SUFFIX in table
            else None,
        )
        for name in methods
    }
