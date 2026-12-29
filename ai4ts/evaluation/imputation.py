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
from ai4ts.refusals import refusal

from . import IMPUTATION_PROTOCOL_VERSION
from .scoring import summarize_errors
from .tables import TableSchema, _check_table

POSITION_KEYS = ("entity", "time_row", "feature")
_TABLE_SCHEMA = TableSchema(
    "Imputation", IMPUTATION_PROTOCOL_VERSION, POSITION_KEYS, ("entity", "feature", "context", "delay")
)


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
    table_schema: TableSchema = _TABLE_SCHEMA

    def from_windows(self, values):
        """Extract predictions at the held-out cells, checking the entire window shape."""
        values = np.asarray(values)
        if values.shape != self.window_mask.shape:
            raise ValueError(f"Imputation predictions must have shape {self.window_mask.shape}.")
        return values[self.window_mask]

    def query_indices(self):
        """Return the indices of target cells in an array of causal query windows."""
        queries = self.frame.groupby(list(POSITION_KEYS[:2]), sort=False).ngroup().to_numpy()
        features = pd.Index(self.features).get_indexer(self.frame["feature"])
        return queries, -1, features

    def from_queries(self, predictions):
        """Extract each target from the last step of its own query."""
        values = np.asarray(predictions)
        count = len(self.frame.drop_duplicates(subset=list(POSITION_KEYS[:2])))
        if values.ndim != 3 or values.shape[0] != count or values.shape[1] < 1 or values.shape[2] != len(self.features):
            raise ValueError(f"Imputation predictions must contain {count} queries with {len(self.features)} features.")
        return values[self.query_indices()]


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


def build_positions(
    source, plan, role, *, rate=None, pattern="points", block_length=None, seed=None, context="retrospective", delay=0
):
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
        raise refusal(
            ValueError("Use points or blocks with a positive block length."),
            "BOOTSTRAP_OPTIONS_INVALID",
            variant="choice",
            details={"field": "pattern/block_length", "task": "imputation"},
        )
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
        raise refusal(
            ValueError(f"No scorable {role} imputation holdouts. Increase the rate or shorten the blocks."),
            "BOOTSTRAP_OPTIONS_INVALID",
            variant="no_holdout",
            details={"field": "rate/block_length", "task": "imputation"},
        )
    return positions_from_mask(split, mask, plan, settings, context=context, delay=delay)


def positions_from_mask(split, mask, plan, settings, *, context="retrospective", delay=0):
    """Bind holdout settings and a role mask to canonical positions and masked windows."""
    if context not in ("retrospective", "causal"):
        raise ValueError("Use retrospective or causal imputation context.")
    if type(delay) is not int or delay < 0 or (context == "retrospective" and delay):
        raise ValueError("Use a nonnegative integer delay, or zero for retrospective imputation.")
    valid = split.rows >= 0
    eligible = np.isfinite(split.values) & valid[..., None]
    windows, steps, features = mask.nonzero()
    truth = split.values[mask]
    frame = pd.DataFrame(
        {
            "entity": split.entities[windows],
            "time_row": split.rows[windows, steps],
            "feature": np.asarray(split.features)[features],
            "context": context,
            "delay": delay,
            "truth": truth,
        }
    )
    settings = {**settings, "context": context, "delay": delay}
    digest = state_sha256({"version": IMPUTATION_PROTOCOL_VERSION, "plan": plan["sha256"], **settings})
    fingerprint = sha256(digest.encode() + frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    counts = {
        "observed": int(eligible.sum()),
        "held_out": int(mask.sum()),
        "natural_missing": int(valid.sum() * len(split.features) - eligible.sum()),
        "padding": int((~valid).sum() * len(split.features)),
    }
    if context == "causal":
        counts["queries"] = len(frame.drop_duplicates(subset=list(POSITION_KEYS[:2])))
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


def build_causal_queries(source, plan, role, positions, *, window, delay):
    """Build one causal window per target row in first-occurrence position order.

    Evaluation takes ImputationPositions for its role. Delivery takes a table of
    (entity, time_row, feature) keys for natural gaps and uses role "full".
    """
    if type(window) is not int or window < 1 or type(delay) is not int or delay < 0:
        raise ValueError("Use a positive integer query window and a nonnegative integer delay.")
    if role == "full" and isinstance(positions, pd.DataFrame):
        targets = positions
    elif role in ("val", "test") and positions.settings.get("role") == role:
        targets = positions.frame
    else:
        raise ValueError("Match the imputation query targets to their role.")
    keys = list(POSITION_KEYS[:2])
    endpoints = targets[keys].drop_duplicates(ignore_index=True)
    full = prepare_imputation(source, plan, "full")
    values = np.full((len(endpoints), window, len(full.features)), np.nan, dtype=full.values.dtype)
    rows = np.full(values.shape[:2], -1, dtype=np.int64)
    timelines = dict(full.entity_indices())
    features = pd.Index(full.features)
    lookback = np.arange(window - 1, -1, -1)
    for entity, group in targets.groupby("entity", sort=False):
        if entity not in timelines:
            raise ValueError(f"Unknown imputation query entity {entity!r}.")
        indices = timelines[entity]
        timeline = full.rows[indices]
        target_rows = pd.Index(timeline).get_indexer(group["time_row"])
        target_features = features.get_indexer(group["feature"])
        if (target_rows < 0).any() or (target_features < 0).any():
            raise ValueError("Imputation query targets must match source rows and features.")
        readings = full.values[indices]
        readings[target_rows, target_features] = np.nan
        query_indices = endpoints.index[endpoints["entity"] == entity]
        offsets = pd.Index(timeline).get_indexer(endpoints.loc[query_indices, "time_row"])[:, None] - lookback
        values[query_indices] = np.where(
            ((offsets >= 0) & (lookback >= delay))[..., None], readings[offsets.clip(min=0)], np.nan
        )
        rows[query_indices] = np.where(offsets >= 0, timeline[offsets.clip(min=0)], -1)
    return ImputationSplit(values, rows, endpoints["entity"].to_numpy(), full.features)


def check_causal_queries(source, plan, positions, queries):
    """Verify query endings, chronological input cutoffs, and absence of held-out truths."""
    targets = positions.frame
    endpoints = targets[list(POSITION_KEYS[:2])].drop_duplicates()
    if list(zip(queries.entities, queries.rows[:, -1])) != list(endpoints.itertuples(index=False, name=None)):
        raise ValueError("Causal imputation queries must end at their target rows.")
    delay = positions.settings["delay"]
    full = prepare_imputation(source, plan, "full")
    for entity, indices in full.entity_indices():
        selected = queries.entities == entity
        rows = queries.rows[selected]
        values = queries.values[selected]
        timeline = pd.Index(full.rows[indices])
        offsets = timeline.get_indexer(rows.ravel()).reshape(rows.shape)
        ends = timeline.get_indexer(rows[:, -1])
        forbidden = (offsets < 0) | (ends[:, None] - offsets < delay)
        if not np.isnan(values[forbidden]).all():
            raise ValueError("Causal imputation query contains a reading after its cutoff or in padding.")
        for feature, group in targets.loc[targets["entity"] == entity].groupby("feature"):
            if not np.isnan(values[..., full.features.index(feature)][np.isin(rows, group["time_row"])]).all():
                raise refusal(
                    ValueError("Causal imputation query contains a held-out reading."),
                    "HELDOUT_READING_UNSAFE",
                    variant="draft",
                    details={},
                )
    return {"queries": len(endpoints), "cutoff": "passed", "held_out": "passed"}


def verify_causal_receipt(source, plan, role, positions, receipt):
    """Rebuild causal evidence and return the table receipt and verified check."""
    from .verification import compare_values

    settings = positions.settings
    window = plan["preview"]["train"]["X_shape"][1]
    queries = build_causal_queries(source, plan, role, positions, window=window, delay=settings["delay"])
    checked = check_causal_queries(source, plan, positions, queries)
    receipt = dict(receipt or {})
    compare_values(receipt.pop("causal_check", None), checked, f"{role}.causal_check")
    return receipt, checked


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
    from .imputation_bootstrap import verify_intervals
    from .receipts import (
        check_artifacts,
        confirmatory_evidence,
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
    causal_checks = {}
    for role, result in (("val", selection), ("test", tested)):
        if result is None:
            continue
        positions, _ = build_positions(source, plan, role, **state["holdout"])
        compare_values(result["holdout"], positions.settings, f"{role}.holdout")
        compare_values(result["counts"], positions.counts, f"{role}.counts")
        methods = {row["method"]: row["score"] for row in result["candidates"] if row["status"] == "evaluated"}
        directory, receipt = (
            confirmatory_evidence(output, manifest)
            if role == "test"
            else (output, manifest["imputation_protocol"][role])
        )
        if positions.settings["context"] == "causal":
            receipt, causal_checks[role] = verify_causal_receipt(source, plan, role, positions, receipt)
        tables = read_tables(directory / f"{role}_imputations.csv", positions, methods, receipt=receipt)
        for name, table in tables.items():
            compare_values(methods[name], score(table, positions, scaler), f"{role}.{name}")
        if role == "test":
            verify_intervals(
                source, plan, state, selection, result, access[manifest["active_test"]], tables, positions, scaler
            )
    return {
        "status": "verified",
        "artifacts_checked": len(manifest["artifacts"]),
        "test_accesses": len(access),
        **({"causal_check": causal_checks} if causal_checks else {}),
    }


def __getattr__(name):
    if name == "_prepare":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.evaluation.imputation.prepare_imputation")
        return prepare_imputation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
