"""Paired classification intervals from declared groups or window provenance."""

# SPDX-License-Identifier: Apache-2.0

from numbers import Integral

import numpy as np

from ai4ts.refusals import refusal

from .bootstrap import (
    SHARED_TIME_BLOCKS,
    bootstrap_settings,
    percentile_interval,
    resampled_groups,
    resampled_sums,
    unit_settings,
)
from .sample_data import _identifiers, _source
from .sample_provenance import SampleInputError, read_clock, read_provenance
from .verification import compare_values

UNDECLARED = "The sample dependence structure was not declared."


def _time_settings(plan, place, replicates, block):
    """Block settings and positions of the test windows; PLACE gives their positions for a block length."""
    if isinstance(block, str) and block.isdecimal():
        block = int(block)
    if block is not None and (isinstance(block, bool) or not isinstance(block, Integral) or block < 1):
        raise refusal(
            SampleInputError("Window bootstrap needs a positive integer --block.", "Set --block in sampling steps."),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "length", "unit": "sampling_steps", "minimum": 1},
        )
    length = plan["window_length"] if block is None else int(block)
    positions = place(length)
    first = min(positions)
    span = max(positions) - first + 1
    settings = bootstrap_settings(span, length, replicates, plan["seed"], require_minimum=False)
    if (count := settings["block_count"]) < 20:
        if block is not None:
            try:
                bootstrap_settings(span, length, replicates, plan["seed"])
            except ValueError as error:
                raise refusal(
                    SampleInputError(str(error), "Use a shorter --block or a longer test span."),
                    "BOOTSTRAP_SUPPORT_TOO_SHORT",
                    variant="choice",
                    details={"complete_blocks": int(count), "minimum": 20, "block": int(length)},
                ) from error
        return {
            **settings,
            "scheme": None,
            "reason": f"The default window length leaves {count} complete blocks in the test span. At least 20 are required.",
        }, None
    return {**settings, "block": length}, (
        np.asarray([pos - first for pos in positions]),
        span,
    )


def plan_bootstrap(source, plan, *, independent_samples=False, replicates=None, block=None):
    """Resolve test resampling units from declared dependence or window provenance."""
    if plan["protocol"] != "classification":
        raise refusal(
            ValueError("Classification bootstrap settings apply only to classification."),
            "BOOTSTRAP_OPTIONS_INVALID",
            variant="choice",
            details={"field": "task", "task": "classification"},
        )
    if type(independent_samples) is not bool:
        raise refusal(
            TypeError("independent_samples must be an explicit boolean declaration."),
            "BOOTSTRAP_OPTIONS_INVALID",
            variant="choice",
            details={"field": "independent_samples", "task": "classification"},
        )
    metadata, _ = _source(source)
    declared = "entities" in metadata
    provenance = read_provenance(metadata, plan["shape"][0])
    replicates = 1000 if replicates is None else replicates
    if provenance is not None:
        if independent_samples:
            raise refusal(
                SampleInputError(
                    "--independent-samples cannot be used with window provenance.",
                    "Remove --independent-samples to use timeline blocks or declared entities.",
                ),
                "BOOTSTRAP_OPTIONS_INVALID",
                variant="choice",
                details={"field": "independent_samples", "task": "classification"},
            )
        if not declared:
            # Blocks hold what happened at one time on every timeline, so they follow the clock when it is known.
            clock, test = read_clock(metadata, provenance, plan["shape"][1]), plan["roles"]["test"]
            if clock is None:
                return _time_settings(plan, lambda _: [provenance[1][index] for index in test], replicates, block)
            return _time_settings(plan, lambda length: clock.positions(*provenance, test, length), replicates, block)
    if isinstance(block, bool) or block not in (None, "1", 1):
        raise refusal(
            SampleInputError(
                "Classification uses one whole entity or independent sample per draw. Use --block 1.",
                "Use --block 1 or omit --block.",
            ),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "unit", "unit": "entity_or_sample", "minimum": 1},
        )
    ids, entities = _identifiers(metadata, plan["shape"][0])
    if declared and independent_samples:
        raise refusal(
            ValueError("Use the source entities or --independent-samples when entities are omitted."),
            "SAMPLE_DEPENDENCE_MISSING",
            variant="choice",
            details={"field": "independent_samples"},
        )
    if not (declared or independent_samples):
        return {"scheme": None, "reason": UNDECLARED}, None
    heldout = plan["roles"]["test"]
    groups = entities if declared else np.asarray(ids)
    units, indices = np.unique(groups[heldout], return_inverse=True)
    kind = ("entity_cluster_bootstrap", "entities") if declared else ("independent_sample_bootstrap", "samples")
    settings = unit_settings(len(units), *kind, replicates, plan["seed"])
    return {**settings, "independent_samples": independent_samples}, indices if settings["scheme"] else None


def paired_intervals(positions, tables, rows, selected, settings, groups):
    """Compare accuracy and macro-F1 from confusion counts over paired draws."""
    baselines = [row["method"] for row in rows if row.get("baseline") and row["method"] in tables] or list(tables)
    baselines = [name for name in baselines if name != selected]
    if not baselines:
        return {}
    methods = [selected, *baselines]
    time_blocks = settings["scheme"] == SHARED_TIME_BLOCKS
    indices, count = groups if time_blocks else (groups, settings["block_count"])
    shape = (count, positions.prediction_count, positions.prediction_count, len(methods))
    counts = np.zeros(shape, dtype=int)
    for i, name in enumerate(methods):
        np.add.at(counts[..., i], (indices, positions.truth, tables[name].predictions), 1)
    accuracy, macro_f1 = [], []
    draws = (
        resampled_sums(counts, settings)
        if time_blocks
        else (counts[draw].sum(axis=0) for draw in resampled_groups(count, settings))
    )
    for confusion in draws:
        totals = confusion.sum(axis=(0, 1))
        if not totals[0]:
            continue
        true_positives = np.diagonal(confusion, axis1=0, axis2=1).T
        acc = true_positives.sum(axis=0) / totals
        denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
        f1 = np.divide(
            2 * true_positives, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0
        ).mean(axis=0)
        accuracy.append(acc[0] - acc[1:])
        macro_f1.append(f1[0] - f1[1:])
    accuracy = np.asarray(accuracy).reshape(-1, len(baselines))
    macro_f1 = np.asarray(macro_f1).reshape(-1, len(baselines))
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
        block=settings.get("block"),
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
