"""Keyed prediction tables, scoring and receipt verification for sample-level tasks."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from ai4ts.refusals import refusal

from .receipts import SAMPLE_TEST_ARTIFACTS as SAMPLE_TEST_ARTIFACTS  # noqa: PLC0414
from .receipts import check_artifacts, confirmatory_evidence, read_receipts, read_run, write_text
from .sample_data import VERSIONS, create_plan, load_split, role_keys, validate_source
from .tables import TableSchema, check_table_receipt, table_receipt
from .verification import compare_values

__all__ = ["create_plan", "load_split", "validate_source"]


@dataclass(frozen=True)
class SamplePositions:
    """Sample IDs and scoring truth for one role."""

    ids: tuple
    truth: np.ndarray | None
    table_schema: TableSchema
    prediction_count: int
    sha256: str


def build_positions(source, plan, role):
    """Bind sample keys and truth in canonical role order."""
    ids, truth = role_keys(source, plan, role)
    task = plan["protocol"]
    count = len(plan["classes"]) if task == "classification" else plan["n_clusters"]
    payload = [
        task,
        VERSIONS[task],
        role,
        ids,
        None if truth is None else truth.tolist(),
        plan["classes"],
        count,
    ]
    digest = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    schema = TableSchema(task, VERSIONS[task], ("sample",), ("sample",))
    return SamplePositions(ids, truth, schema, count, digest)


@dataclass(frozen=True)
class SamplePredictionTable:
    """Class or cluster codes in protocol order, with optional scoring inputs."""

    positions_sha256: str
    predictions: np.ndarray
    probabilities: np.ndarray | None = None
    features: np.ndarray | None = None


def _check_table(positions, table):
    count = len(positions.ids)
    if table.positions_sha256 != positions.sha256 or table.predictions.shape != (count,):
        raise refusal(
            ValueError("Predictions must match the evaluation positions."),
            "EVALUATION_POSITIONS_MISMATCH",
            variant="bound",
            details={"check": "table_binding", "expected_count": count, "actual_count": int(table.predictions.size)},
        )
    if not np.isin(table.predictions, np.arange(positions.prediction_count)).all():
        raise ValueError("Predicted codes must be within the declared class or cluster range.")
    classification = positions.table_schema.name == "classification"
    probs, features = table.probabilities, table.features
    if probs is not None and (
        not classification
        or probs.shape != (count, positions.prediction_count)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Probabilities must sum to one per sample in declared class order.")
    if features is not None and (
        classification
        or features.ndim != 2
        or features.shape[0] != count
        or not features.shape[1]
        or not np.isfinite(features).all()
    ):
        raise ValueError("Clustering features must be a finite sample-by-feature matrix.")


def prediction_table(positions, predictions, *, probabilities=None, features=None):
    """Bind canonical predictions, probabilities or silhouette features to sample keys."""
    table = SamplePredictionTable(
        positions.sha256,
        np.asarray(predictions),
        None if probabilities is None else np.asarray(probabilities, dtype=float),
        None if features is None else np.asarray(features, dtype=float),
    )
    _check_table(positions, table)
    return table


def _align(positions, rows):
    indexed = rows.set_index("sample")
    if not indexed.index.is_unique or set(indexed.index) != set(positions.ids):
        raise ValueError("Prediction rows must contain each sample key exactly once.")
    return indexed.loc[list(positions.ids)]


def prediction_table_from_rows(positions, rows):
    """Align arbitrary row order using sample and prediction columns."""
    aligned = _align(positions, rows)
    probability_fields = [f"p{i}" for i in range(positions.prediction_count)]
    fields = set(aligned)
    if fields not in (
        {"prediction"},
        {"prediction", "features"},
        {"prediction", *probability_fields},
    ):
        raise ValueError("Invalid prediction columns for the sample table.")
    return prediction_table(
        positions,
        aligned["prediction"].to_numpy(),
        probabilities=aligned[probability_fields].to_numpy() if "p0" in aligned else None,
        features=[json.loads(value) for value in aligned["features"]] if "features" in aligned else None,
    )


def _truth(positions):
    return (
        [""] * len(positions.ids)
        if positions.truth is None
        else [json.dumps(value) for value in positions.truth.tolist()]
    )


def write_tables(path, positions, tables):
    """Write one row per sample, with predictions and optional probabilities or features."""
    columns = {"sample": positions.ids, "truth": _truth(positions)}
    for method, table in tables.items():
        if not method or "__" in method or method in columns:
            raise ValueError(f"Invalid sample table column name: {method!r}.")
        _check_table(positions, table)
        columns[method] = table.predictions.astype(int)
        if table.probabilities is not None:
            columns.update({f"{method}__p{i}": p for i, p in enumerate(table.probabilities.T)})
        if table.features is not None:
            columns[f"{method}__features"] = [json.dumps(row) for row in table.features.tolist()]
    write_text(path, pd.DataFrame(columns).to_csv(index=False, lineterminator="\n"))
    return table_receipt(path, positions)


def read_tables(path, positions, methods, receipt):
    """Authenticate and decode stored sample prediction tables."""
    check_table_receipt(path, positions, receipt)
    rows = pd.read_csv(
        path,
        dtype={"sample": str, "truth": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    if rows["sample"].tolist() != list(positions.ids) or rows.pop("truth").tolist() != _truth(positions):
        raise refusal(
            ValueError("Stored sample keys or truth do not match the source."),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The samples evidence differs from its bound truth.",
            details={"field": "samples", "check": "truth"},
        )
    tables = {}
    columns = {"sample"}
    for method in methods:
        if method not in rows:
            raise refusal(
                ValueError(f"Missing predictions for {method}."),
                "ANALYSIS_BINDING_MISMATCH",
                variant="restore",
                details={"check": "coverage"},
            )
        extras = [column for column in rows if column.startswith(method + "__")]
        columns.update([method, *extras])
        selected = rows[["sample", method, *extras]].rename(
            columns={
                method: "prediction",
                **{column: column.split("__", 1)[1] for column in extras},
            }
        )
        tables[method] = prediction_table_from_rows(positions, selected)
    if columns != set(rows):
        raise refusal(
            ValueError("Unexpected columns in the sample prediction table."),
            "ANALYSIS_BINDING_MISMATCH",
            variant="restore",
            details={"check": "shape"},
        )
    return tables


def score(table, positions):
    """Score labels and provide descriptive silhouette in the candidate's own feature space."""
    _check_table(positions, table)
    pred, truth = table.predictions, positions.truth
    if positions.table_schema.name == "classification":
        codes = np.arange(positions.prediction_count)
        result = {
            "accuracy": float(accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, labels=codes, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, pred, labels=codes).tolist(),
        }
        if positions.prediction_count == 2 and table.probabilities is not None and len(np.unique(truth)) == 2:
            result["pr_auc"] = float(average_precision_score(truth, table.probabilities[:, 1]))
        return result
    silhouette = None
    if table.features is not None and 1 < len(np.unique(pred)) < len(pred):
        silhouette = float(silhouette_score(table.features, pred))
    return {
        "ari": None if truth is None else float(adjusted_rand_score(truth, pred)),
        "nmi": None if truth is None else float(normalized_mutual_info_score(truth, pred)),
        "silhouette": silhouette,
    }


def verify_run(output, *, task=None):
    """Verify the shared ledger, sample plans and predictions without executing candidates."""
    from .classification_bootstrap import verify_intervals
    from .receipts import read_json

    output = Path(output)
    manifest, source, plan = read_run(output)
    protocol = plan["protocol"]
    if task is not None and task != protocol:
        raise refusal(
            ValueError(f"Expected a {task} run, received {protocol}."),
            "PLAN_KIND_MISMATCH",
            variant="matching_run",
            details={"expected_kind": task, "plan_kind": str(protocol)},
        )
    check_artifacts(output, manifest)
    validate_source(source, plan)
    state = read_json(output / "run.json")
    selection, tested, _ = read_receipts(output, selection=True, test=True)
    access = manifest["test_access"]
    evaluated = {row["method"] for row in selection["candidates"] if row["status"] == "evaluated"}
    for role, result in (("val", selection), ("test", tested)):
        if result is None:
            continue
        positions = build_positions(source, plan, role)
        compare_values(result["sample_count"], len(positions.ids), f"{role}.sample_count")
        scores = {row["method"]: row["score"] for row in result["candidates"] if row["status"] == "evaluated"}
        if set(scores) != evaluated:
            raise refusal(
                ValueError("Test methods differ from the frozen validation methods."),
                "TEST_ALREADY_USED",
                variant="choice",
                details={"action": "verify_test", "test_access": "recorded"},
            )
        directory, receipt = (
            confirmatory_evidence(output, manifest)
            if role == "test"
            else (output, manifest[f"{protocol}_protocol"][role])
        )
        tables = read_tables(directory / f"{role}_predictions.csv", positions, scores, receipt=receipt)
        for name, table in tables.items():
            compare_values(scores[name], score(table, positions), f"{role}.{name}")
        if protocol == "classification" and role == "test":
            verify_intervals(source, plan, state, selection, result, access[manifest["active_test"]], tables, positions)
    return {
        "status": "verified",
        "artifacts_checked": len(manifest["artifacts"]),
        "test_accesses": len(access),
    }
