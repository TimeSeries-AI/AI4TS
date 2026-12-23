"""Split source entities and validate split membership."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ...refusals import refusal
from ..contracts.constants import COL_NAME_SAMPLE_ID
from ..profiling.dataset import SchemaMapping
from ..temporal import formats
from .source_data import read_source

# What a chronological split of several series does with those that have no training window (--untrained-series).
UNTRAINED = ("test-only", "leave-out")


def split_option_problem(set_type, missing_rate):
    """Return the invalid field using the preparation guard's original predicate."""
    if set_type not in ("train", "val", "test", "full"):
        return "set_type"
    if not np.isfinite(missing_rate) or not 0 <= missing_rate <= 1:
        return "missing_rate"
    return None


def fraction_problem(validation_fraction, test_fraction):
    """Return the invalid fraction using the sample plan guard's original predicate."""
    if not 0 < validation_fraction < 1:
        return "validation_fraction"
    if not 0 < test_fraction < 1:
        return "test_fraction"
    return None


def split_by_sample_id(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 2024,
    sample_id_col: str | None = None,
) -> tuple[list, list, list]:
    """Split sample IDs into train/val/test groups.

    Splitting is done strictly at the SAMPLE_ID level. No sample's windows
    will appear in multiple splits.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    train_ratio, val_ratio, test_ratio : float
        Split ratios (must sum to 1.0).
    seed : int
        Random seed.
    sample_id_col : str or None
        Column name for sample IDs. If None, uses COL_NAME_SAMPLE_ID.

    Returns
    -------
    tuple of (train_ids, val_ids, test_ids)
    """
    if sample_id_col is None:
        sample_id_col = COL_NAME_SAMPLE_ID

    if sample_id_col not in df.columns:
        raise ValueError(f"Column '{sample_id_col}' not found in DataFrame")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum:.6f}")

    unique_ids = sorted(df[sample_id_col].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    ratios = [train_ratio, val_ratio, test_ratio]
    if any(r < 0 for r in ratios):
        raise refusal(
            ValueError("Insufficient samples for nonempty requested splits"),
            "SPLIT_DECLARATION_INVALID",
            variant="correct",
            message="A split ratio is negative.",
            details={"check": "range", "field": "split_ratio", "minimum": 0},
        )
    if n < sum(r > 0 for r in ratios):
        raise refusal(
            ValueError("Insufficient samples for nonempty requested splits"),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"measured": n, "minimum": sum(r > 0 for r in ratios), "unit": "entities"},
        )
    counts = [max(int(n * r), int(r > 0)) for r in ratios]
    while sum(counts) > n:
        largest = max(range(3), key=lambda i: counts[i])
        counts[largest] -= 1
    # Allocate the remaining records to training, preserving small held-out sets.
    counts[0 if train_ratio > 0 else max(range(3), key=lambda i: ratios[i])] += n - sum(counts)
    n_train, n_val = counts[:2]

    train_ids = unique_ids[:n_train]
    val_ids = unique_ids[n_train : n_train + n_val]
    test_ids = unique_ids[n_train + n_val :]

    return list(train_ids), list(val_ids), list(test_ids)


def _shared_cutoffs(times):
    """When validation and test start for every series: the times that leave the last tenth and fifth of the rows.

    Series that share their whole clock get the rows that ``entity_chronological`` gives them.
    """
    counts = times.value_counts().sort_index(ascending=False)

    def latest(counts, tenths):
        return max(2, int((counts.cumsum() * 10 <= len(times) * tenths).sum()))

    test = latest(counts, 2)
    val = latest(counts.iloc[test:], 1)
    if len(counts) - test - val < 2:
        raise refusal(
            ValueError("Series too short: each split requires at least two records"),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"measured": len(counts), "minimum": 6, "unit": "observations"},
        )
    return counts.index[test + val - 1], counts.index[test - 1]


def is_shared_split(split):
    """Whether SPLIT cuts several series at the same times, so a series may have no rows in one of its roles."""
    return "cutoffs" in (split or {})


def kept_rows(source, split):
    """The rows of SOURCE that an analysis uses: all but those of the series its user left out."""
    left = (split or {}).get("rows", {}).get("left_out")
    return source.loc[~source.index.isin(left)] if left else source


def settle_untrained(source, id_col, split, untrained, choice):
    """Apply the user's CHOICE for the series of a shared split without a training window, or ask for it.

    No model learns from such a series. Whether the test should judge forecasts for it depends on the application,
    not on the data. If it does, the earlier rows of the series are only history for the final forecasts.
    """
    total = source[id_col].nunique()
    if not untrained or len(untrained) == total:
        return split
    if choice:
        series = set(source.index[source[id_col].isin(untrained)])
        names = [str(name) for name in untrained]
        rows = split["rows"]
        without = {role: [i for i in rows[role] if i not in series] for role in rows}
        # Only the test may rest on these series alone: too few rows for a window would still reach the scaler, the
        # category codes and the choice of a model.
        needed = ("train", "val", "test") if choice == "leave-out" else ("train", "val")
        if empty := [role for role in needed if not without[role]]:
            raise refusal(
                ValueError(f"Only series without a training window have rows in the {empty[0]} period"),
                "SPLIT_SUPPORT_TOO_SHORT",
                variant="choice",
                details={"role": empty[0], "measured": 0, "minimum": 1, "unit": "observations"},
            )
        if choice == "leave-out":
            return dict(split, rows=dict(without, left_out=sorted(series)), left_out=names)
        history = sorted(series.difference(rows["test"]))
        return dict(split, rows=dict(without, test=rows["test"], history_only=history), test_only=names)
    from ..contracts.entries import Clarification, option

    names = [str(name) for name in untrained]
    cutoff = split["cutoffs"]["val"]
    raise Clarification(
        f"{len(names)} of {total} series have no complete training window before {cutoff}: "
        f"{', '.join(names[:5])}{' and others' if len(names) > 5 else ''}. Test on them only, or leave them out",
        reason="UNTRAINED_SERIES_UNDECLARED",
        why="They have a say in the reported accuracy although no model was trained on them.",
        target="--untrained-series",
        details={"series": names, "cutoff": cutoff},
        choices=[
            option(
                "test-only",
                label="keep them: forecast them with the model trained on the other series, and count them in the test",
                set={"untrained_series": "test-only"},
            ),
            option(
                "leave-out",
                label="leave them out of training, evaluation and the final forecasts",
                set={"untrained_series": "leave-out"},
            ),
        ],
    )


def split_source_rows(
    csv_path: str | Path,
    schema_mapping: SchemaMapping | dict | None = None,
    seed: int = 2024,
    allow_irregular: bool = False,
    policy: str | None = None,
    *,
    categorical_columns: tuple[str, ...] = (),
) -> dict:
    """Assign original records to nonempty train/val/test splits before windowing.

    Independent entities are held out as entities. One series is partitioned
    chronologically (or by declared row order), with at least two rows per split.
    Several series are partitioned at the same two times, so no series is trained
    on a period that another one is tested on.
    Two entities cannot form an independent three-way comparison.

    Parameters
    ----------
    csv_path : str or Path
        Original CSV snapshot.
    schema_mapping : SchemaMapping or dict or None
        Confirmed column roles.
    seed : int
        Reproducible entity shuffle seed.
    allow_irregular : bool
        Consent to record-index analysis.
    policy : str or None
        Explicit ``chronological`` partitions all entities at shared times;
        ``entity_chronological`` partitions each entity over its own time.
        None preserves the legacy entity/single-series policy.
    categorical_columns : tuple of str
        Declared categorical features to read as labels during split validation.

    Returns
    -------
    dict
        Policy, seed, and original row positions for each split. Shared times
        are recorded as ``cutoffs``: when validation and test start.
    """
    df, profile = read_source(csv_path, "imputation", schema_mapping, allow_irregular, categorical_columns)
    id_col = profile.schema_mapping.sample_id_col
    groups = list(df.groupby(id_col, sort=True)) if id_col else [(0, df)]
    if policy not in (None, "entity", "chronological", "row_order", "entity_chronological"):
        raise refusal(
            ValueError("Unsupported source split policy"),
            "SPLIT_POLICY_UNSUPPORTED",
            variant="choice",
            details={"operation": "split"},
        )
    if policy == "entity_chronological":
        rows = {name: [] for name in ("train", "val", "test")}
        for sid, group in groups:
            n = len(group)
            nv, nt = max(2, int(n * 0.1)), max(2, int(n * 0.2))
            if n - nv - nt < 2:
                raise ValueError(f"Entity {sid!r} too short: each split requires at least two records")
            indices = group.index.tolist()
            for name, part in zip(rows, (indices[: n - nv - nt], indices[n - nv - nt : n - nt], indices[n - nt :])):
                rows[name].extend(part)
    elif policy == "chronological" and len(groups) > 1:
        clock = profile.schema_mapping.timestamp_col
        if not clock:
            raise refusal(
                ValueError("Several series are divided at shared times only with a timestamp column"),
                "SPLIT_POLICY_UNSUPPORTED",
                variant="shared_clock",
                details={"policy": policy, "operation": "split", "boundary": "timestamp"},
            )
        times = formats.strict(df[clock], clock)
        times = times.loc[[row for _, group in groups for row in group.index]]
        val, test = _shared_cutoffs(times)
        rows = {
            "train": times.index[times < val].tolist(),
            "val": times.index[(times >= val) & (times < test)].tolist(),
            "test": times.index[times >= test].tolist(),
        }
        cutoffs = {"val": val.isoformat(), "test": test.isoformat()}
        return {"policy": policy, "seed": seed, "rows": rows, "cutoffs": cutoffs}
    elif len(groups) >= 3 and policy in (None, "entity"):
        ids = split_by_sample_id(df, seed=seed, sample_id_col=id_col)
        rows = {
            name: df.index[df[id_col].isin(selected)].tolist() for name, selected in zip(("train", "val", "test"), ids)
        }
        policy = "entity"
    elif len(groups) == 1 and policy != "entity":
        n = len(df)
        n_val, n_test = max(2, int(n * 0.1)), max(2, int(n * 0.2))
        n_train = n - n_val - n_test
        if n_train < 2:
            raise ValueError("Series too short: each split requires at least two records")
        indices = df.index.tolist()
        rows = {
            "train": indices[:n_train],
            "val": indices[n_train : n_train + n_val],
            "test": indices[n_train + n_val :],
        }
        policy = "chronological" if profile.schema_mapping.timestamp_col else "row_order"
    else:
        raise refusal(
            ValueError("Two entities cannot form three independent splits"),
            "SPLIT_SUPPORT_TOO_SHORT",
            variant="choice",
            details={"measured": len(groups), "minimum": 3, "unit": "entities"},
        )
    return {"policy": policy, "seed": seed, "rows": rows}


def validate_source_split(source, roles, split_info, task, row_indices=None, set_type="train", strict=False):
    """Check source-row isolation; only explicit temporal policy shares entities."""
    rows = split_info.get("rows", {})
    source = kept_rows(source, split_info)
    assigned = [i for role in ("train", "val", "test") for i in rows.get(role, [])]
    if (
        any(type(i) is not int for i in assigned)
        or len(assigned) != len(set(assigned))
        or not set(assigned).issubset(source.index)
    ):
        raise ValueError("Split rows overlap or leave source bounds")
    policy, id_col = split_info.get("policy"), roles.get("sample_id_col")
    shared = is_shared_split(split_info)
    temporal = shared or policy == "entity_chronological"
    covered = [*assigned, *rows.get("history_only", ())]
    if (strict or temporal) and (
        len(covered) != len(source)
        or set(covered) != set(source.index)
        or any(not rows.get(r) for r in ("train", "val", "test"))
    ):
        raise refusal(
            ValueError("Split must cover source rows exactly once with three nonempty roles"),
            "SPLIT_COVERAGE_INVALID",
            variant="bound",
            details={"check": "coverage", "expected_rows": len(source), "actual_rows": len(assigned)},
        )
    if set_type != "full" and set(row_indices if row_indices is not None else source.index) != set(
        rows.get(set_type, [])
    ):
        raise refusal(
            ValueError("Split role/rows mismatch"),
            "SPLIT_COVERAGE_INVALID",
            variant="bound",
            details={
                "check": "role_rows",
                "role": set_type,
                "expected_rows": len(rows.get(set_type, [])),
                "actual_rows": len(row_indices if row_indices is not None else source.index),
            },
        )
    independent = task in ("classification", "clustering", "representation")
    if temporal and independent:
        raise refusal(
            ValueError(f"Independent samples cannot use {policy}"),
            "SPLIT_POLICY_UNSUPPORTED",
            variant="choice",
            details={"policy": policy, "operation": "independent_samples"},
        )
    groups = [source.loc[source.index.isin(rows.get(r, []))] for r in ("train", "val", "test")]
    if shared:
        clock = formats.strict(source[roles["timestamp_col"]], roles["timestamp_col"])
        spans = [clock.loc[group.index] for group in groups]
        if any(spans[i].max() >= spans[i + 1].min() for i in range(2)):
            raise refusal(
                ValueError("A chronological split of several series overlaps in time between its roles"),
                "SPLIT_ISOLATION_INVALID",
                variant="redesign",
                details={"check": "chronology"},
            )
        return
    multi = bool(id_col and source[id_col].nunique() > 1)
    if not temporal and (independent or multi):
        if not id_col:
            raise refusal(
                ValueError("Independent samples require sample identifiers"),
                "SAMPLE_DEPENDENCE_MISSING",
                variant="choice",
                details={"field": "sample_id"},
            )
        ids = [set(g[id_col]) for g in groups]
        if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
            raise refusal(
                ValueError("Sample entities overlap between splits"),
                "SPLIT_ISOLATION_INVALID",
                variant="redesign",
                details={"check": "entity_overlap"},
            )
        return
    entities = source.groupby(id_col, sort=True) if id_col else [(0, source)]
    for sid, group in entities:
        order = {idx: i for i, idx in enumerate(group.index)}
        boundaries = [[order[i] for i in g.index if i in order] for g in groups]
        if any(not b or b != list(range(min(b), max(b) + 1)) for b in boundaries) or any(
            max(boundaries[i]) >= min(boundaries[i + 1]) for i in range(2)
        ):
            raise ValueError(f"Forecast splits must be contiguous and chronological for entity {sid!r}")
