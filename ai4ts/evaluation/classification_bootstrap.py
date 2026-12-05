"""Paired classification intervals from declared entity or sample groups."""

# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from .bootstrap import bootstrap_settings, percentile_interval, resampled_groups
from .sample_data import _identifiers, _source
from .verification import compare_values

UNDECLARED = "The sample dependence structure was not declared."


def plan_bootstrap(source, plan, *, independent_samples=False, replicates=None, block=None):
    """Resolve the test resampling groups without interpreting sample IDs as provenance."""
    if plan["protocol"] != "classification":
        raise ValueError("Classification bootstrap settings apply only to classification.")
    if type(independent_samples) is not bool:
        raise TypeError("independent_samples must be an explicit boolean declaration.")
    if isinstance(block, bool) or block not in (None, "1", 1):
        raise ValueError("Classification uses one whole entity or independent sample per draw. Use --block 1.")
    metadata, _ = _source(source)
    ids, entities = _identifiers(metadata, plan["shape"][0])
    declared = "entities" in metadata
    if declared and independent_samples:
        raise ValueError("Use the source entities or --independent-samples when entities are omitted.")
    if not (declared or independent_samples):
        return {"scheme": None, "reason": UNDECLARED}, None
    heldout = plan["roles"]["test"]
    groups = entities if declared else np.asarray(ids)
    units, indices = np.unique(groups[heldout], return_inverse=True)
    settings = bootstrap_settings(
        len(units), 1, 1000 if replicates is None else replicates, plan["seed"], require_minimum=False
    )
    scheme = "entity_cluster_bootstrap" if declared else "independent_sample_bootstrap"
    return {**settings, "scheme": scheme, "independent_samples": independent_samples}, indices


def paired_intervals(positions, tables, rows, selected, settings, groups):
    """Compare accuracy and macro-F1 from confusion matrices added over shared group draws."""
    baselines = [row["method"] for row in rows if row.get("baseline") and row["method"] in tables] or list(tables)
    baselines = [name for name in baselines if name != selected]
    if not baselines:
        return {}
    methods = [selected, *baselines]
    count = settings["block_count"]
    shape = (count, positions.prediction_count, positions.prediction_count, len(methods))
    counts = np.zeros(shape, dtype=int)
    for i, name in enumerate(methods):
        np.add.at(counts[..., i], (groups, positions.truth, tables[name].predictions), 1)
    accuracy, macro_f1 = [], []
    for draw in resampled_groups(count, settings):
        confusion = counts[draw].sum(axis=0)
        true_positives = np.diagonal(confusion, axis1=0, axis2=1).T
        acc = true_positives.sum(axis=0) / confusion.sum(axis=(0, 1))
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        f1 = np.divide(
            2 * true_positives, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0
        ).mean(axis=0)
        accuracy.append(acc[0] - acc[1:])
        macro_f1.append(f1[0] - f1[1:])
    accuracy, macro_f1 = np.asarray(accuracy), np.asarray(macro_f1)
    return {
        name: {"accuracy": percentile_interval(accuracy[:, i]), "macro_f1": percentile_interval(macro_f1[:, i])}
        for i, name in enumerate(baselines)
    }


def verify_intervals(source, plan, state, selection, result, attempt, tables, positions):
    """Reproduce classification intervals and their declared grouping."""
    if (settings := state.get("bootstrap")) is None:
        return
    expected, groups = plan_bootstrap(
        source,
        plan,
        independent_samples=settings.get("independent_samples", False),
        replicates=settings.get("replicates"),
    )
    for label, actual in (
        ("run", settings),
        ("selection", selection.get("bootstrap")),
        ("test", result.get("bootstrap")),
        ("attempt", attempt.get("bootstrap")),
    ):
        compare_values(actual, expected, f"{label}.bootstrap")
    if groups is not None:
        intervals = paired_intervals(
            positions, tables, result["candidates"], selection["selected_method"], expected, groups
        )
        compare_values(result.get("comparison"), intervals, "test.comparison")
