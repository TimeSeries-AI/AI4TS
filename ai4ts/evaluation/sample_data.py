"""Bind fixed-shape sample data to disjoint training, validation and test roles."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    train_test_split,
)

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.data_protocols.preparation.source_splits import fraction_problem
from ai4ts.refusals import refusal

from . import CLASSIFICATION_PROTOCOL_VERSION, CLUSTERING_PROTOCOL_VERSION
from .receipts import read_json, require_plan_kind
from .sample_provenance import (
    SampleInputError,
    chronological_roles,
    read_clock,
    read_provenance,
    shared_roles,
    validate_timeline_entities,
)

_LEGACY_EMBARGO = object()

VERSIONS = {
    "classification": CLASSIFICATION_PROTOCOL_VERSION,
    "clustering": CLUSTERING_PROTOCOL_VERSION,
}


@dataclass(frozen=True)
class SampleSplit:
    """Candidate input in plan order, with training/validation labels for classifiers."""

    values: np.ndarray
    labels: np.ndarray | None


def _refused(error, check):
    return refusal(error, "DECLARATION_INVALID", variant="sample_source", details={"check": check})


def _source(source):
    source = Path(source)
    try:
        metadata = read_json(source)
    except ValueError as error:
        raise _refused(ValueError("The sample source is not a JSON manifest."), "decode") from error
    known = {"values", "labels", "entities", "sample_ids", "split", "timelines", "starts", "start_times", "end_times"}
    if isinstance(metadata, dict) and (unknown := metadata.keys() - known):
        raise _refused(
            ValueError(f"Unknown sample fields {sorted(unknown)}. Known fields are {sorted(known)}."), "manifest"
        )
    if not isinstance(metadata, dict) or not isinstance(metadata.get("values"), str):
        raise _refused(TypeError("An input JSON manifest must specify a values NPY file."), "manifest")
    values = (source.parent / metadata["values"]).resolve()
    return metadata, values


def _array(path):
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    except (EOFError, ValueError) as error:  # NumPy's own message suggests unpickling the file.
        raise _refused(ValueError("The values file is not an NPY array."), "values") from error
    if not isinstance(values, np.memmap) or values.ndim != 3 or not all(values.shape):
        raise _refused(ValueError("Expected a nonempty (sample, time, feature) NPY array."), "values")
    if values.dtype.kind not in "iuf":
        raise _refused(ValueError("Sample measurements must be real numbers."), "values")
    return values


def _column(metadata, name, count, default=None):
    column = metadata.get(name, default)
    if column is not None and (not isinstance(column, list) or len(column) != count):
        raise _refused(ValueError(f"{name} must have one entry per sample."), "rows")
    return column


def _identifiers(metadata, count):
    ids = _column(metadata, "sample_ids", count, [str(i) for i in range(count)])
    entities = _column(metadata, "entities", count, ids)
    if any(type(value) is not str or not value for value in [*ids, *entities]) or len(set(ids)) != count:
        raise _refused(
            ValueError("Sample IDs must be unique, and entity and sample IDs must be nonempty strings."), "identifiers"
        )
    return ids, np.asarray(entities)


def _labels(metadata, count):
    labels = _column(metadata, "labels", count)
    if labels is not None and not (
        all(type(value) is int for value in labels) or all(type(value) is str and value for value in labels)
    ):
        raise _refused(ValueError("Labels must be all integers or all nonempty strings."), "labels")
    return labels


def _divide(indices, groups, fraction, seed, labels=None):
    if labels is None:
        fit, heldout = next(
            GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(indices, groups=groups[indices])
        )
        return indices[fit], indices[heldout], "none"

    labels = np.asarray(labels)[indices]
    entities, inverse = np.unique(groups[indices], return_inverse=True)
    group_labels = {}
    mixed = False
    for group, label in zip(inverse, labels, strict=True):
        mixed |= group_labels.setdefault(group, label) != label
    if mixed:
        strategy = StratifiedGroupKFold(n_splits=max(2, round(1 / fraction)), shuffle=True, random_state=seed)
        fit, heldout = next(strategy.split(indices, labels, inverse))
        return indices[fit], indices[heldout], "stratified_group_fold"

    fit, heldout = train_test_split(
        np.arange(len(entities)),
        test_size=fraction,
        random_state=seed,
        stratify=[group_labels[i] for i in range(len(entities))],
    )
    return (
        indices[np.isin(inverse, fit)],
        indices[np.isin(inverse, heldout)],
        "stratified_entity",
    )


def _entity_roles(groups, provided, validation_fraction, test_fraction, seed, labels):
    if provided is None:
        pool, test, _ = _divide(np.arange(len(groups)), groups, test_fraction, seed)
    else:
        roles = np.asarray(provided)
        pool, test = np.flatnonzero(roles == "train"), np.flatnonzero(roles == "test")
        if set(groups[pool]) & set(groups[test]):
            raise refusal(
                ValueError("The supplied train/test split has entities in both roles."),
                "SPLIT_ISOLATION_INVALID",
                variant="redesign",
                details={"check": "entity_overlap"},
            )
    train, val, stratification = _divide(pool, groups, validation_fraction, seed, labels)
    return {
        "train": sorted(train.tolist()),
        "val": sorted(val.tolist()),
        "test": sorted(test.tolist()),
    }, stratification


def _class_problem(labels, train, val, purged):
    """Say what training holds and lacks, and whether the embargo took it: the numbers alone do not show why."""

    def named(rows):
        names = [repr(name) for name in sorted({labels[i] for i in rows})]
        shown = ", ".join(name if len(name) <= 40 else name[:39] + "…" for name in names[:5])
        return (shown or "none") + (f" and {len(names) - 5} more" if names[5:] else "")

    kept = set(np.asarray(labels, dtype=object)[train])
    message = "Training must include at least two classes and every validation class."
    message += f" Labels in training: {named(train)}."
    if lacking := [i for i in val if labels[i] not in kept]:
        message += f" In validation but not in training: {named(lacking)}."
    if removed := [i for i in purged if labels[i] not in kept]:
        message += f" Removed by the embargo next to another role: {named(removed)}."
    return message


def create_plan(
    source,
    task,
    *,
    seed=2024,
    validation_fraction=0.2,
    test_fraction=0.2,
    n_clusters=None,
    embargo=None,
):
    """Plan evaluation roles with an embargo of at least one window length on shared timelines."""
    if task not in VERSIONS:
        raise ValueError(f"Unknown sample evaluation task: {task!r}.")
    if field := fraction_problem(validation_fraction, test_fraction):
        raise refusal(
            ValueError("Split fractions must be between zero and one."),
            "SPLIT_DECLARATION_INVALID",
            variant="correct",
            details={"check": "range", "field": field, "minimum": 0, "maximum": 1},
        )
    source = Path(source)
    metadata, path = _source(source)
    shape = _array(path).shape
    count = shape[0]
    _, groups = _identifiers(metadata, count)
    provenance = read_provenance(metadata, count)
    clock = read_clock(metadata, provenance, shape[1])
    gap = 0 if embargo is _LEGACY_EMBARGO else shape[1] if embargo is None else embargo
    if embargo is not _LEGACY_EMBARGO and (type(gap) is not int or gap < shape[1]):
        raise refusal(
            SampleInputError(
                f"The embargo must be at least one window length ({shape[1]} positions) "
                "to separate serially correlated observations across roles.",
                f"Set embargo to an integer of at least {shape[1]}, or omit it to use the window length.",
            ),
            "SPLIT_ISOLATION_INVALID",
            variant="redesign",
            details={"check": "embargo", "window": shape[1], "minimum": shape[1]},
        )
    labels = _labels(metadata, count)
    if task == "classification" and labels is None:
        raise _refused(ValueError("Classification requires one label per sample."), "labels")
    provided = _column(metadata, "split", count)
    if provided is not None and set(provided) != {"train", "test"}:
        raise refusal(
            ValueError("The supplied split must contain train and test roles."),
            "SPLIT_ROLES_MISSING",
            variant="declare",
            details={
                "roles": [r for r in sorted(map(str, set(provided)))[:20] if len(r) <= 128],
                "roles_total": len(set(provided)),
                "required_roles": ["train", "test"],
                "required_roles_total": 2,
            },
        )
    split_basis = "provided train/test" if provided is not None else "entity"
    purged, shared = [], {}
    if provenance is not None and "entities" not in metadata:
        if clock is None:
            roles, purged = chronological_roles(
                *provenance, shape[1], provided, validation_fraction, test_fraction, embargo=gap
            )
        else:
            roles, purged, shared = shared_roles(
                *provenance, clock, shape[1], provided, validation_fraction, test_fraction, embargo=gap
            )
        stratification = "none"
        if provided is None:
            split_basis = "timeline chronological" if clock is None else "shared cutoff times"
    else:
        if provenance is not None:
            validate_timeline_entities(provenance[0], groups)
        roles, stratification = _entity_roles(
            groups, provided, validation_fraction, test_fraction, seed, labels if task == "classification" else None
        )
    train, val = roles["train"], roles["val"]
    classes = sorted({labels[i] for i in train}) if labels is not None else []
    if task == "classification" and (len(classes) < 2 or any(labels[i] not in classes for i in val)):
        raise refusal(
            ValueError(_class_problem(labels, train, val, purged)),
            "TRAINING_CLASSES_INVALID",
            variant="correct",
        )
    cluster_basis = None
    if task == "clustering":
        if labels is not None:
            if n_clusters is not None and n_clusters != len(classes):
                raise refusal(
                    ValueError("n_clusters must agree with the number of training classes."),
                    "CLUSTER_COUNT_INVALID",
                    variant="correct",
                )
            n_clusters = len(classes)
        cluster_basis = "training labels" if labels is not None else "user"
        if type(n_clusters) is not int or not 2 <= n_clusters <= len(train):
            raise refusal(
                ValueError("Set n_clusters between two and the number of training samples."),
                "CLUSTER_COUNT_INVALID",
                variant="correct",
            )
    elif n_clusters is not None:
        raise refusal(ValueError("n_clusters applies only to clustering."), "CLUSTER_COUNT_INVALID", variant="correct")
    return {
        "schema": "timeseries-sample-plan-v1",
        "protocol": task,
        "version": VERSIONS[task],
        "source_sha256": file_sha256(source),
        "values_sha256": file_sha256(path),
        "shape": list(shape),
        "seed": seed,
        "split_basis": split_basis,
        "stratification": stratification,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction if provided is None else None,
        "roles": roles,
        "classes": classes if task == "classification" else [],
        "n_clusters": n_clusters,
        "cluster_count_basis": cluster_basis,
        "has_labels": labels is not None,
        **({"window_length": shape[1], "purged": purged} if provenance is not None else {}),
        **({"embargo": gap} if provenance is not None and embargo is not _LEGACY_EMBARGO else {}),
        **shared,
    }


def validate_source(source, plan):
    """Authenticate both source files and reproduce the planned split."""
    require_plan_kind(plan, "sample")
    task = plan["protocol"]
    if plan["version"] != VERSIONS.get(task) or file_sha256(source) != plan["source_sha256"]:
        raise refusal(
            ValueError("Sample source or protocol version does not match the plan."),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The sample_plan evidence differs from its bound source.",
            details={"field": "sample_plan", "check": "source"},
        )
    if field := fraction_problem(plan["validation_fraction"], plan["test_fraction"] or 0.2):
        raise refusal(
            ValueError("Split fractions must be between zero and one."),
            "SPLIT_COVERAGE_INVALID",
            variant="bound",
            details={"check": field},
        )
    actual = create_plan(
        source,
        task,
        seed=plan["seed"],
        validation_fraction=plan["validation_fraction"],
        test_fraction=plan["test_fraction"] or 0.2,
        n_clusters=plan["n_clusters"],
        embargo=plan.get("embargo", _LEGACY_EMBARGO),
    )
    if actual["values_sha256"] != plan["values_sha256"]:
        raise refusal(
            ValueError("Sample values SHA-256 mismatch. Restore the bound NPY file."),
            "SOURCE_CHANGED",
            variant="bound",
            message="The source differs from its recorded fingerprint.",
            details={"check": "digest", "stage": "samples"},
        )
    if actual != plan:
        raise refusal(
            ValueError(
                "Sample split does not match the bound source and settings. "
                "Restore the matching manifest and plan to verify role boundaries and existing receipts."
            ),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The sample_plan evidence differs from its bound split.",
            details={"field": "sample_plan", "check": "split"},
        )


def role_keys(source, plan, role):
    """Return sample IDs and ground truth for one scoring role."""
    require_plan_kind(plan, "sample")
    metadata, _ = _source(source)
    count = plan["shape"][0]
    ids, _ = _identifiers(metadata, count)
    indices = plan["roles"][role]
    truth = None
    if plan["has_labels"]:
        labels = _labels(metadata, count)
        role_labels = [labels[i] for i in indices]
        if plan["protocol"] == "classification":
            codes = {label: i for i, label in enumerate(plan["classes"])}
            if any(label not in codes for label in role_labels):
                raise refusal(
                    ValueError(f"The {role} split has classes absent from train."),
                    "TRAINING_CLASS_MISSING",
                    variant="choice",
                    details={
                        "role": role,
                        "classes": [r for r in sorted(map(str, set(role_labels) - codes.keys()))[:20] if len(r) <= 128],
                        "classes_total": len(set(role_labels) - codes.keys()),
                    },
                )
            truth = np.asarray([codes[label] for label in role_labels], dtype=int)
        else:
            truth = np.asarray(role_labels)
    return tuple(ids[i] for i in indices), truth


def load_split(source, plan, role):
    """Load only one role's measurements. Clustering never receives labels."""
    require_plan_kind(plan, "sample")
    _, path = _source(source)
    values = _array(path)[plan["roles"][role]]
    if np.isinf(values).any():
        raise ValueError("Sample measurements may use NaN for missing values, but cannot contain infinity.")
    labels = role_keys(source, plan, role)[1] if plan["protocol"] == "classification" and role != "test" else None
    return SampleSplit(values, labels)
