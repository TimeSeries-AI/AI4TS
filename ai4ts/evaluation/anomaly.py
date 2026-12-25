"""Role-isolated anomaly inputs, keyed score tables and model-independent metrics."""

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from json import dumps, loads
from pathlib import Path

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.refusals import refusal

from . import ANOMALY_PROTOCOL_VERSION
from .receipts import (
    ANOMALY_TEST_ARTIFACTS as ANOMALY_TEST_ARTIFACTS,  # noqa: PLC0414
)
from .receipts import (
    check_artifacts,
    confirmatory_evidence,
    read_receipts,
    read_run,
)
from .tables import TableSchema, _check_table, read_tables
from .verification import compare_values

KEYS = ("entity", "time_row")
SCHEMAS = {version: TableSchema("Anomaly", version, KEYS, ("entity",)) for version in (1, ANOMALY_PROTOCOL_VERSION)}
UCR_HIT_RULE = "start - max(100, length) < row < end + max(100, length)"
SOURCE_ROLES = {
    "point": ("train", "val", "val_truth", "test", "test_truth"),
    "single": ("train", "test", "test_truth"),
    "unlabelled": ("train", "val"),
}


@dataclass(frozen=True)
class AnomalyInput:
    """Unlabelled observations supplied to a candidate for a single entity."""

    entity: str
    train: np.ndarray
    values: np.ndarray
    gap: int = 0


@dataclass(frozen=True)
class AnomalyPositions:
    """Canonical entity and zero-based row keys and optional binary truth."""

    frame: pd.DataFrame
    mode: str
    quantile: float
    role: str
    sha256: str

    version: int = ANOMALY_PROTOCOL_VERSION

    @property
    def table_schema(self):
        return SCHEMAS[self.version]

    @property
    def truth(self):
        return self.frame["truth"].to_numpy()

    @property
    def mask(self):
        return np.ones(len(self.frame), dtype=bool)


def _refused(message, check, variant="anomaly_source"):
    return refusal(ValueError(message), "DECLARATION_INVALID", variant=variant, details={"check": check})


def _manifest(raw):
    """Return a source manifest's mode and entities. Anything else is refused with the format to write."""
    try:
        data = loads(raw)
    except ValueError as error:
        raise _refused("The anomaly source is not a JSON manifest.", "decode") from error
    mode, entities = (data.get("mode"), data.get("entities")) if isinstance(data, dict) else (None, None)
    if (
        mode not in tuple(SOURCE_ROLES)
        or not isinstance(entities, dict)
        or not entities
        or any(not name or not isinstance(refs, dict) for name, refs in entities.items())
    ):
        raise _refused("Provide a supported anomaly mode and named entities.", "manifest")
    return mode, entities


def build_plan(source, *, seed=2024, seasonal_period=None, quantile=None, anomaly_rate=None):
    """Freeze the source, role assignments and metric settings without loading arrays."""
    return _build_plan(Path(source).read_bytes(), seed, seasonal_period, quantile, anomaly_rate)


def _build_plan(
    raw,
    seed,
    seasonal_period,
    quantile,
    anomaly_rate,
    *,
    version=ANOMALY_PROTOCOL_VERSION,
):
    if type(version) is not int or version not in SCHEMAS:
        raise ValueError("Unsupported anomaly protocol version.")
    mode, entities = _manifest(raw)
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    if seasonal_period is not None and (type(seasonal_period) is not int or seasonal_period < 2):
        raise ValueError("Seasonal period must be at least two observation steps.")
    if quantile is not None and (mode != "point" or isinstance(quantile, bool) or not 0 <= quantile <= 1):
        raise ValueError("A threshold quantile between zero and one requires point labels.")
    if anomaly_rate is not None and (
        mode != "unlabelled" or isinstance(anomaly_rate, bool) or not 0 < anomaly_rate <= 1
    ):
        raise refusal(
            ValueError("An expected anomaly rate in (0, 1] requires unlabelled data."),
            "ANOMALY_RATE_INVALID",
            variant="correct",
        )
    for entity, refs in entities.items():
        optional = {"train_truth", "time_grid"} if mode == "point" else {"time_grid"}
        if set(refs) - optional != set(SOURCE_ROLES[mode]):
            raise _refused(f"Source roles do not match {mode} for {entity}.", "roles")
        for name, ref in refs.items():
            if name == "time_grid":
                continue
            path, rows, digest = map(ref.get, ("path", "rows", "sha256")) if isinstance(ref, dict) else (None,) * 3
            if (
                type(rows) is not int
                or rows < 1
                or not isinstance(path, str)
                or not path
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise _refused(f"Invalid array reference for {entity}/{name}.", "reference")
        for role in ("train", "val", "test"):
            if role + "_truth" in refs and refs[role]["rows"] != refs[role + "_truth"]["rows"]:
                raise _refused(f"Observations and truth have different lengths for {entity}/{role}.", "rows")
    times = None
    if any("time_grid" in refs for refs in entities.values()):
        from .anomaly_bootstrap import declared_grid, declared_times

        if mode == "point":  # Only point labels are resampled over a grid that all entities share.
            declared_grid(entities)
        else:
            times, _ = declared_times(entities)
    names = sorted(entities)
    roles = {"val": names, "test": names if mode == "point" else []}
    if mode == "single":
        if len(names) < 2:
            raise ValueError("Single-anomaly evaluation needs at least two separate series.")
        shuffled = np.random.default_rng(seed).permutation(names).tolist()
        if times is not None:
            # The detector is chosen on the earlier series and tested on the later ones. Equal times stay shuffled.
            shuffled.sort(key=lambda name: times[name].asi8[entities[name]["train"]["rows"]])
        half = len(names) // 2
        roles = {"val": sorted(shuffled[:half]), "test": sorted(shuffled[half:])}
    return {
        "version": version,
        "source_sha256": sha256(raw).hexdigest(),
        "mode": mode,
        "roles": roles,
        "seed": seed,
        "seasonal_period": seasonal_period,
        "quantile": quantile,
        "anomaly_rate": anomaly_rate,
        "threshold_rule": ("quantile" if quantile is not None else "best_validation_point_f1")
        if mode == "point"
        else None,
        "hit_rule": UCR_HIT_RULE if mode == "single" else None,
    }


def _load(root, ref):
    path = root / ref["path"]
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != ref["sha256"]:
        raise refusal(
            ValueError(f"Source array hash mismatch for {path}."),
            "SOURCE_CHANGED",
            variant="bound",
            message="The source differs from its recorded fingerprint.",
            details={"check": "digest", "stage": "anomaly"},
        )
    try:
        array = np.load(BytesIO(payload), allow_pickle=False)
    except (EOFError, ValueError) as error:  # NumPy's own message suggests unpickling the file.
        raise _refused(f"Source array is not an NPY file: {path}.", "array") from error
    if not isinstance(array, np.ndarray) or array.ndim == 0 or len(array) != ref["rows"]:
        raise _refused(f"Invalid source array shape for {path}.", "array")
    if array.dtype.kind not in "biuf":
        raise _refused(f"Source array must be real numeric for {path}.", "array")
    return array.astype(float, copy=False)


def build_positions(source, plan, role):
    """Load only the requested role, separating its truth from candidate inputs."""
    source = Path(source)
    raw = source.read_bytes()
    expected = _build_plan(
        raw,
        plan["seed"],
        plan["seasonal_period"],
        plan["quantile"],
        plan["anomaly_rate"],
        version=plan["version"],
    )
    if plan != expected:
        raise refusal(
            ValueError("Anomaly plan or requested role does not match the bound source."),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            details={"plan_kind": "anomaly", "check": "replay"},
            message="The anomaly plan differs from its source replay.",
        )
    if role not in expected["roles"] or not expected["roles"][role]:
        raise refusal(
            ValueError("Anomaly plan or requested role does not match the bound source."),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            details={"field": "role", "check": "split"},
            message="The requested role is not present in the anomaly plan.",
        )
    entities = loads(raw)["entities"]
    mode = plan["mode"]
    frames, inputs = [], []
    for entity in plan["roles"][role]:
        refs = entities[entity]
        key = "test" if mode == "single" else role
        train, values = (_load(source.parent, refs[part]) for part in ("train", key))
        if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
            raise _refused(f"Expected [row, feature] arrays with matching features for {entity}.", "array")
        found = []
        # An infinite value counts as missing here: that is what the remedy makes of it.
        if len(unseen := np.flatnonzero(~np.isfinite(train).any(axis=0))):
            features = "feature" if len(unseen) == 1 else "features"
            indices = ", ".join(map(str, unseen[:20]))
            total = f", {len(unseen)} total" if len(unseen) > 20 else ""
            found.append(f"no training value of {features} {indices} (counted from 0{total})")
        if empty := int((~np.isfinite(values).any(axis=1)).sum()):
            found.append(f"{empty} rows without any value in its {key} array")
        if np.isinf(train).any() or np.isinf(values).any():
            found.append("an infinite value")
        if found:
            raise _refused(f"Entity {entity} has {' and '.join(found)}.", "values", "anomaly_values")
        truth = np.full(len(values), np.nan)
        if mode != "unlabelled":
            truth = _load(source.parent, refs[key + "_truth"])
            if truth.ndim != 1 or not np.isin(truth, [0, 1]).all():
                raise _refused(f"Expected one binary label per row for {entity}.", "array")
            if mode == "single" and len(_event_bounds(truth.astype(bool))[0]) != 1:
                raise ValueError(f"Expected exactly one contiguous labelled anomaly for {entity}.")
        gap = refs["val"]["rows"] if role == "test" and mode == "point" else 0
        offset = len(train) + gap
        frames.append(
            pd.DataFrame(
                {
                    "entity": entity,
                    "time_row": np.arange(offset, offset + len(values)),
                    "truth": truth,
                }
            )
        )
        inputs.append(AnomalyInput(entity, train, values, gap))
    frame = pd.concat(frames, ignore_index=True)
    digest = sha256(dumps([plan, role], sort_keys=True).encode())
    digest.update(frame.to_csv(index=False).encode())
    return AnomalyPositions(frame, mode, plan["quantile"], role, digest.hexdigest(), plan["version"]), tuple(inputs)


def _event_bounds(flags):
    edges = np.diff(np.pad(flags.astype(np.int8), (1, 1)))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1


def _groups(positions):
    return positions.frame.groupby("entity", sort=False).indices.values()


def _f1(tp, predictions, positives):
    return np.divide(
        2 * tp,
        predictions + positives,
        where=(predictions + positives) > 0,
        out=np.zeros_like(tp, dtype=float),
    )


def _pr_auc(tp, predictions, positives):
    if not positives:
        return None
    recall = np.r_[0, tp / positives]
    precision = np.r_[
        1,
        np.divide(tp, predictions, where=predictions > 0, out=np.zeros_like(tp, dtype=float)),
    ]
    return float(np.sum(np.diff(recall) * (precision[1:] + precision[:-1]) / 2))


def _event_curve(truth, groups, scores, levels):
    """Count detected truth events and false alarm runs when every score of at least a level is flagged."""
    owner = np.empty(len(truth), dtype=int)
    for number, indices in enumerate(groups):
        owner[indices] = number
    rows = np.flatnonzero(truth)
    joined = owner[rows[1:]] == owner[rows[:-1]]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = ~joined | (np.diff(rows) > 1)
    peaks = np.maximum.reduceat(np.where(truth, scores, -np.inf), rows[first])

    def reached(values):
        return len(values) - np.searchsorted(np.sort(values), levels)

    # Flagged rows form one run fewer for each pair of flagged neighbours. In the same way, the runs that hold truth are
    # the flagged truth rows less the successive ones with only flagged rows between them. The rest are false alarms.
    neighbours = np.minimum(scores[1:], scores[:-1])[owner[1:] == owner[:-1]]
    between = np.minimum(np.minimum.reduceat(scores, rows)[:-1], scores[rows[1:]])[joined]
    return reached(peaks), reached(scores[~truth]) - reached(neighbours) + reached(between), len(peaks)


def score(table, positions, *, threshold=None):
    """Score point or single-anomaly labels; calibrate a point threshold only on validation."""
    _check_table(positions, table)
    if table.fallback is not None:
        raise ValueError("Anomaly tables do not support forecast fallback codes.")
    if positions.mode == "unlabelled":
        raise ValueError("Accuracy cannot be measured without labels.")
    groups, scores = _groups(positions), table.values
    truth = positions.truth.astype(bool)
    if positions.mode == "single":
        hits = {}
        for indices in groups:
            local = truth[indices]
            start, end = (int(x[0]) for x in _event_bounds(local))
            tolerance = max(100, end - start + 1)
            peak = int(np.argmax(scores[indices]))
            hits[str(positions.frame["entity"].iloc[indices[0]])] = bool(start - tolerance < peak < end + tolerance)
        return {
            "top1_accuracy": sum(hits.values()) / len(hits),
            "hits": hits,
            "series": len(hits),
        }

    return _point_metrics(scores, truth, groups, positions.version, threshold, positions.role, positions.quantile)


def _point_metrics(scores, truth, groups, version, threshold, role="test", quantile=None):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    boundaries = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    positives = int(truth.sum())
    tp = np.cumsum(truth[order])[boundaries]
    totals = boundaries + 1
    point_f1 = _f1(tp, totals, positives)
    event_tp, event_fp, event_total = _event_curve(truth, groups, scores, sorted_scores[boundaries])
    if threshold is None:
        if role == "test":
            raise refusal(
                ValueError("Point test scoring requires a frozen validation threshold."),
                "VALIDATION_THRESHOLD_MISSING",
                variant="used_or_unknown",
                details={},
            )
        threshold = (
            float(np.quantile(scores, quantile))
            if quantile is not None
            else float(sorted_scores[boundaries[np.argmax(point_f1)]])
        )
    if not np.isfinite(threshold):
        raise ValueError("Anomaly threshold must be finite.")
    chosen = int(np.searchsorted(-sorted_scores[boundaries], -threshold, side="right")) - 1
    result = {
        "threshold": threshold,
        "point_pr_auc": _pr_auc(tp, totals, positives),
        "point_f1": float(point_f1[chosen]) if chosen >= 0 else 0.0,
        "points": len(scores),
        "positive_points": positives,
        "events": event_total,
    }
    event_prefix = "" if version == 1 else "legacy_"
    result[f"{event_prefix}event_pr_auc"] = _pr_auc(event_tp, event_tp + event_fp, event_total)
    result[f"{event_prefix}event_f1"] = (
        float(_f1(event_tp, event_tp + event_fp, event_total)[chosen]) if chosen >= 0 else 0.0
    )
    if version != 1:
        precision = float(tp[chosen] / totals[chosen]) if chosen >= 0 else 0.0
        recall = float(event_tp[chosen] / event_total) if chosen >= 0 and event_total else 0.0
        result["point_precision"] = precision
        result["events_found"] = int(event_tp[chosen]) if chosen >= 0 else 0
        result["composite_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return result


def rank_scores(table, positions, rate=None):
    """Rank per entity, using source order for tied scores and ceil(rate × rows) flags."""
    _check_table(positions, table)
    if positions.mode != "unlabelled" or table.fallback is not None:
        raise ValueError("Ranked scores require an unlabelled anomaly table.")
    if rate is not None and (isinstance(rate, bool) or not 0 < rate <= 1):
        raise ValueError("Expected anomaly rate must be in (0, 1].")
    rank = np.empty(len(table.values), dtype=int)
    flagged = np.zeros(len(rank), dtype=bool)
    for indices in _groups(positions):
        ordered = indices[np.argsort(-table.values[indices], kind="stable")]
        rank[ordered] = np.arange(1, len(ordered) + 1)
        if rate is not None:
            flagged[ordered[: int(np.ceil(rate * len(ordered)))]] = True
    result = positions.frame[list(KEYS)].assign(score=table.values, rank=rank)
    return result.assign(flagged=flagged) if rate is not None else result


def rank_csv(path, positions, tables, rate):
    """Render deterministic unlabelled rankings for each candidate."""
    from .receipts import write_text

    frames = [rank_scores(table, positions, rate).assign(method=name) for name, table in tables.items()]
    write_text(path, pd.concat(frames, ignore_index=True).to_csv(index=False))


def verify_run(output):
    """Verify shared receipts, score tables, validation thresholds and held-out access."""
    from .anomaly_bootstrap import verify_intervals
    from .receipts import read_json

    output = Path(output)
    manifest, source, plan = read_run(output)
    state = read_json(output / "run.json")
    check_artifacts(output, manifest)
    selection, tested, _ = read_receipts(output, selection=True, test=True)
    access = manifest["test_access"]
    thresholds = {}
    for role, result in (("val", selection), ("test", tested)):
        if result is None:
            continue
        compare_values(result["plan"], plan, f"{role}.plan")
        positions, _ = build_positions(source, plan, role)
        methods = {row["method"]: row for row in result["candidates"] if row["status"] == "evaluated"}
        directory, receipt = (
            confirmatory_evidence(output, manifest) if role == "test" else (output, manifest["anomaly_protocol"][role])
        )
        tables = read_tables(directory / f"{role}_anomaly_scores.csv", positions, methods, receipt=receipt)
        for method, table in tables.items():
            if plan["mode"] == "unlabelled":
                continue
            metrics = score(table, positions, threshold=thresholds.get(method))
            compare_values(methods[method]["metrics"], metrics, f"{role}.{method}")
            if role == "val" and "threshold" in metrics:
                thresholds[method] = metrics["threshold"]
        if role == "test":
            verify_intervals(source, plan, state, selection, result, access[manifest["active_test"]], tables, positions)
        if plan["mode"] == "unlabelled":
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as directory:
                ranked = Path(directory) / "ranks.csv"
                rank_csv(ranked, positions, tables, plan["anomaly_rate"])
                compare_values(file_sha256(ranked), manifest["artifacts"]["ranks.csv"], "rankings")
    return {
        "status": "verified",
        "artifacts_checked": len(manifest["artifacts"]),
        "test_accesses": len(access),
    }
