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
from .source_data import read_source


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
        Explicit ``entity_chronological`` partitions each entity in time.
        None preserves the legacy entity/single-series policy.
    categorical_columns : tuple of str
        Declared categorical features to read as labels during split validation.

    Returns
    -------
    dict
        Policy, seed, and original row positions for each split.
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
    assigned = [i for role in ("train", "val", "test") for i in rows.get(role, [])]
    if (
        any(type(i) is not int for i in assigned)
        or len(assigned) != len(set(assigned))
        or not set(assigned).issubset(source.index)
    ):
        raise ValueError("Split rows overlap or leave source bounds")
    temporal = split_info.get("policy") == "entity_chronological"
    if (strict or temporal) and (
        set(assigned) != set(source.index) or any(not rows.get(r) for r in ("train", "val", "test"))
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
    id_col = roles.get("sample_id_col")
    independent = task in ("classification", "clustering", "representation")
    if temporal and independent:
        raise refusal(
            ValueError("Independent samples cannot use entity_chronological"),
            "SPLIT_POLICY_UNSUPPORTED",
            variant="choice",
            details={"policy": "entity_chronological", "operation": "independent_samples"},
        )
    groups = [source.loc[source.index.isin(rows.get(r, []))] for r in ("train", "val", "test")]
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
