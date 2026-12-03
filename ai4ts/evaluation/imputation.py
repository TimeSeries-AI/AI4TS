"""Plan-bound raw-unit imputation holdouts and scoring."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.data_protocols.preparation.scaling import fit_scaler, state_sha256, validate_scaler

from . import IMPUTATION_PROTOCOL_VERSION
from .scoring import summarize_errors
from .tables import TableSchema, _check_table

POSITION_KEYS = ("entity", "time_row", "feature")
_TABLE_SCHEMA = TableSchema("Imputation", IMPUTATION_PROTOCOL_VERSION, POSITION_KEYS, ("entity", "feature"))


@dataclass(frozen=True)
class ImputationSplit:
    """Role windows in raw units, with source row IDs and padding marked by -1."""

    values: np.ndarray
    rows: np.ndarray
    entities: np.ndarray
    features: tuple[str, ...]

    def entity_indices(self):
        """Yield entity IDs and indices into the window grid in continuous order."""
        for entity in dict.fromkeys(self.entities):
            yield (
                entity,
                np.nonzero((self.entities[:, None] == entity) & (self.rows >= 0)),
            )


@dataclass(frozen=True)
class ImputationPositions:
    """Scorable cells in canonical window order and their original-unit truth."""

    frame: pd.DataFrame
    truth: np.ndarray
    mask: np.ndarray
    window_mask: np.ndarray
    sha256: str
    settings: dict
    counts: dict
    features: tuple[str, ...]
    entities: tuple[str, ...]
    table_schema = _TABLE_SCHEMA

    def from_windows(self, values):
        """Extract predictions at the held-out cells, checking the entire window shape."""
        values = np.asarray(values)
        if values.shape != self.window_mask.shape:
            raise ValueError(f"Imputation predictions must have shape {self.window_mask.shape}.")
        return values[self.window_mask]


def prepare_imputation(source, plan, role):
    """Load the raw-unit windows and row mapping for an imputation split."""
    params = plan["parameters"]
    prepared = prepare_for_pypots(
        source,
        "imputation",
        set_type=role,
        missing_rate=params["missing_rate"],
        seed=params["seed"],
        ingestion_plan=plan,
    )
    values = prepared["X_ori"]
    rows = np.full(values.shape[:2], -1, dtype=np.int64)
    entities = []
    for entry in prepared["registry"].entries:
        rows[entry.window_id, : entry.actual_length] = entry.row_indices
        entities.append(str(entry.original_sample_id))
    return ImputationSplit(values, rows, np.asarray(entities), tuple(prepared["registry"].feature_columns))


def prepare_training(source, plan):
    """Return observed training windows and a scaler fitted to real training rows only."""
    split = prepare_imputation(source, plan, "train")
    return split, fit_scaler(split.values[split.rows >= 0], split.features)


def _block_mask(split, eligible, rng, rate, length):
    candidates = []
    for _, indices in split.entity_indices():
        if len(indices[0]) < length:
            continue
        observed = np.lib.stride_tricks.sliding_window_view(eligible[indices], length, axis=0).all(axis=-1)
        candidates.extend((indices, start, feature) for start, feature in zip(*np.nonzero(observed)))
    mask = np.zeros_like(eligible)
    remaining = max(1, round(int(eligible.sum()) * rate / length))
    for index in rng.permutation(len(candidates)):
        indices, start, feature = candidates[index]
        rows, steps = (part[start : start + length] for part in indices)
        if not mask[rows, steps, feature].any():
            mask[rows, steps, feature] = True
            remaining -= 1
            if remaining == 0:
                break
    return mask


def build_positions(source, plan, role, *, rate=None, pattern="points", block_length=None, seed=None):
    """Return fixed evaluation positions and windows containing only permissible inputs.

    Point masking matches standard-v1. Blocks cover contiguous observed values
    of a single feature within an entity and role, including across window cuts.
    Natural gaps and padding never enter the prediction table.
    """
    if role not in ("val", "test"):
        raise ValueError("Imputation evaluation requires role 'val' or 'test'.")
    params = plan["parameters"]
    rate = params["missing_rate"] if rate is None else rate
    seed = params["seed"] if seed is None else seed
    if not 0 < rate < 1 or type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Set a holdout rate in (0, 1) and a uint32 seed.")
    if (
        pattern not in ("points", "blocks")
        or (pattern == "points" and block_length is not None)
        or (pattern == "blocks" and (type(block_length) is not int or block_length < 1))
    ):
        raise ValueError("Use points or blocks with a positive block length.")
    role_seed = int(np.random.SeedSequence([seed, ("train", "val", "test").index(role)]).generate_state(1)[0])
    settings = {
        "role": role,
        "rate": float(rate),
        "pattern": pattern,
        "block_length": block_length,
        "seed": seed,
    }
    split = prepare_imputation(source, plan, role)
    valid = split.rows >= 0
    eligible = np.isfinite(split.values) & valid[..., None]
    rng = np.random.RandomState(role_seed)
    mask = (
        eligible & (rng.rand(*eligible.shape) < rate)
        if pattern == "points"
        else _block_mask(split, eligible, rng, rate, block_length)
    )
    if not mask.any():
        raise ValueError(f"No scorable {role} imputation holdouts. Increase the rate or shorten the blocks.")
    windows, steps, features = mask.nonzero()
    truth = split.values[mask]
    frame = pd.DataFrame(
        {
            "entity": split.entities[windows],
            "time_row": split.rows[windows, steps],
            "feature": np.asarray(split.features)[features],
            "truth": truth,
        }
    )
    digest = state_sha256({"version": IMPUTATION_PROTOCOL_VERSION, "plan": plan["sha256"], **settings})
    fingerprint = sha256(digest.encode() + frame.to_csv(index=False).encode()).hexdigest()
    counts = {
        "observed": int(eligible.sum()),
        "held_out": int(mask.sum()),
        "natural_missing": int(valid.sum() * len(split.features) - eligible.sum()),
        "padding": int((~valid).sum() * len(split.features)),
    }
    positions = ImputationPositions(
        frame,
        truth,
        np.ones(len(truth), dtype=bool),
        mask,
        fingerprint,
        settings,
        counts,
        split.features,
        tuple(dict.fromkeys(split.entities.tolist())),
    )
    values = split.values.copy()
    values[mask] = np.nan
    return positions, ImputationSplit(values, split.rows, split.entities, split.features)


def score(table, positions, scaler):
    """Score per-feature raw MAE/RMSE, pooled standardized MAE and per-entity metrics."""
    _check_table(positions, table)
    scale = dict(zip(positions.features, validate_scaler(scaler, positions.features)["scale"]))
    errors = np.abs(table.values - positions.truth)
    features = positions.frame["feature"]
    standardized = errors / features.map(scale).to_numpy()
    entities = positions.frame["entity"]
    per_entity = {
        entity: summarize_errors(standardized[(entities == entity).to_numpy()], rmse=True)
        for entity in positions.entities
    }
    scored = [row for row in per_entity.values() if row["scored_positions"]]
    return {
        "per_feature": {
            feature: summarize_errors(errors[(features == feature).to_numpy()], rmse=True)
            for feature in positions.features
        },
        "pooled_standardized_mae": float(standardized.mean()),
        "per_entity": per_entity,
        "entity_aggregation": {
            "macro_mae": float(np.mean([row["mae"] for row in scored])),
            "macro_rmse": float(np.mean([row["rmse"] for row in scored])),
            "micro_mae": float(standardized.mean()),
            "micro_rmse": float(np.sqrt(np.square(standardized).mean())),
        },
    }


def verify_run(output):
    """Verify hashes, plan-derived truth, train-only scaling and stored scores without models."""
    from .receipts import (
        IMPUTATION_TEST_ARTIFACTS,
        check_artifacts,
        read_json,
        read_receipts,
        read_run,
    )
    from .tables import read_tables
    from .verification import compare_values

    manifest, source, plan = read_run(output)
    check_artifacts(output, manifest)
    selection, tested, _ = read_receipts(output, selection=True, test=True)
    state = read_json(output / "run.json")
    _, scaler = prepare_training(source, plan)
    compare_values(selection["scaler_sha256"], state_sha256(scaler), "scaler_sha256")
    access = manifest["test_access"]
    active = manifest["active_test"]
    compare_values(active, len(access) - 1 if access else None, "active_test")
    if active is not None and tested is None:
        raise ValueError("Test access is incomplete. Inspect the recorded attempt.")
    if tested is not None:
        compare_values(
            access[active]["artifacts"],
            {name: manifest["artifacts"][name] for name in IMPUTATION_TEST_ARTIFACTS},
            "test_access.artifacts",
        )
    for role, result in (("val", selection), ("test", tested)):
        if result is None:
            continue
        positions, _ = build_positions(source, plan, role, **state["holdout"])
        compare_values(result["holdout"], positions.settings, f"{role}.holdout")
        compare_values(result["counts"], positions.counts, f"{role}.counts")
        methods = {row["method"]: row["score"] for row in result["candidates"] if row["status"] == "evaluated"}
        tables = read_tables(
            output / f"{role}_imputations.csv",
            positions,
            methods,
            receipt=manifest["imputation_protocol"][role],
        )
        for name, table in tables.items():
            compare_values(methods[name], score(table, positions, scaler), f"{role}.{name}")
    return {
        "status": "verified",
        "artifacts_checked": len(manifest["artifacts"]),
        "test_accesses": len(access),
    }


def __getattr__(name):
    if name == "_prepare":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.evaluation.imputation.prepare_imputation")
        return prepare_imputation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
