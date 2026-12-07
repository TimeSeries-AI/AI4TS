"""Read and profile a source for statistical analysis."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ..contracts.limits import MAX_ANALYSIS_CSV_BYTES
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256


def read_analysis_source(csv_path, roles, *, max_bytes=MAX_ANALYSIS_CSV_BYTES):
    """Read bounded CSV data without sorting or repairing temporal defects.

    Parameters
    ----------
    csv_path : str or Path
        Unmodified UTF-8 wide CSV.
    roles : dict
        Explicit feature and optional identifier/time/label columns.
    max_bytes : int or None
        Analysis snapshot bound by default. None uses the general CSV input bound.

    Returns
    -------
    tuple
        Source dataframe, normalized roles, and bounded source inspection.
    """
    facts = inspect_csv(csv_path, max_bytes=max_bytes, _legacy=True)
    if not isinstance(roles, dict) or set(roles) - {"feature_cols", "sample_id_col", "timestamp_col", "label_col"}:
        raise refusal(
            ValueError("Explicit supported column roles are required"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "roles"},
            message="The declared column roles are unsupported.",
        )
    roles = {
        key: copy.deepcopy(roles.get(key)) for key in ("feature_cols", "sample_id_col", "timestamp_col", "label_col")
    }
    features = roles["feature_cols"]
    special = [roles[key] for key in ("sample_id_col", "timestamp_col", "label_col") if roles[key] is not None]
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(c, str) for c in features)
        or len(set(features + special)) != len(features + special)
        or not set(features + special).issubset(facts["columns"])
    ):
        raise refusal(
            ValueError("Feature and special roles must be unique source columns"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "features_special_roles"},
            message="Feature and special roles are not unique available columns.",
        )
    source = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for column in features:
        values = source[column].str.strip().replace({"": np.nan, "NaN": np.nan, "nan": np.nan, "NA": np.nan})
        source[column] = pd.to_numeric(values, errors="raise").astype(float)
    if np.isinf(source[features].to_numpy()).any():
        raise refusal(
            ValueError("Features contain infinite values"),
            "ARRAY_VALUES_INVALID",
            variant="recover",
            details={"check": "finite"},
            message="Source measurements contain infinity.",
        )
    if roles["sample_id_col"] and source[roles["sample_id_col"]].str.strip().eq("").any():
        raise refusal(
            ValueError("Entity identifiers cannot be empty"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": roles["sample_id_col"][:128]},
            message="A source entity identifier is empty.",
        )
    if file_sha256(csv_path) != facts["sha256"]:
        raise refusal(
            ValueError("Source changed while reading"),
            "SOURCE_CHANGED",
            variant="during_read",
            message="The source changed before the local read completed.",
            details={"check": "during_read", "stage": "analysis"},
        )
    return source, roles, facts


def analysis_groups(source, roles):
    """Return separate entities in original row order."""
    column = roles["sample_id_col"]
    return list(source.groupby(column, sort=True)) if column else [("0", source)]


def time_profile(group, roles, expected_frequency=None):
    """Describe real timestamps without filling, sorting, or deduplicating."""
    column = roles["timestamp_col"]
    result = {
        "time_basis": "observation_index",
        "rows": group.index.tolist(),
        "valid": False,
        "regular_step_seconds": None,
        "missing_time_points": None,
        "seconds": None,
        "duplicate_rows": [],
        "reversed_rows": [],
        "unparseable_rows": [],
    }
    if not column:
        return result
    result["time_basis"] = "timestamp"
    raw = group[column]
    if pd.to_numeric(raw.replace("", np.nan), errors="coerce").notna().any():
        result["reason"] = "Numeric timestamps require explicit upstream epoch/unit conversion"
        return result
    times = pd.to_datetime(raw, format="ISO8601", errors="coerce", utc=True)
    result["unparseable_rows"] = group.index[times.isna()].tolist()
    result["duplicate_rows"] = group.index[times.duplicated(keep=False) & times.notna()].tolist()
    differences = times.diff().dt.total_seconds()
    result["reversed_rows"] = group.index[differences.lt(0)].tolist()
    if result["unparseable_rows"] or result["duplicate_rows"] or result["reversed_rows"]:
        result["reason"] = "Invalid, duplicate or reversed time; no repair performed"
        return result
    seconds = (times - times.iloc[0]).dt.total_seconds().to_numpy()
    result.update(valid=True, seconds=seconds.tolist())
    delta = np.diff(seconds)
    result["interval_seconds"] = (
        {"min": float(delta.min()), "median": float(np.median(delta)), "max": float(delta.max())}
        if len(delta)
        else None
    )
    if len(delta) and np.all(delta == delta[0]) and delta[0] > 0:
        result["regular_step_seconds"] = float(delta[0])
    if expected_frequency is not None:
        cadence = float(pd.Timedelta(expected_frequency).total_seconds())
        if not np.isfinite(cadence) or cadence <= 0:
            raise refusal(
                ValueError("Expected frequency must be a positive fixed duration"),
                "FREQUENCY_INVALID",
                variant="rerun",
                details={"field": "expected_frequency"},
                message="The expected frequency is not a positive fixed duration.",
            )
        positions = seconds / cadence
        aligned = bool(np.allclose(positions, np.rint(positions), rtol=0, atol=1e-6))
        result["declared_grid"] = {
            "step_seconds": cadence,
            "origin": "first observed timestamp",
            "within": "observed first-to-last span",
            "aligned": aligned,
        }
        if aligned:
            result["missing_time_points"] = int(round(positions[-1])) + 1 - len(group)  # noqa: RUF046 - positions may hold NumPy floats
    return result


def _applicability(method, values, temporal, period, period_range):
    finite = np.isfinite(values)
    minimum = (2 * (period or 2)) if method == "stl" else 16 if method in ("acf", "pacf") else 32
    if not temporal["valid"]:
        return "unsupported", "Valid strictly increasing timestamps required"
    if finite.sum() < minimum or np.ptp(values[finite]) == 0:
        return "skipped", "Insufficient finite observations or constant series"
    if method == "lombscargle":
        if period_range is None:
            return "unsupported", "Explicit physical period search range required"
        if period_range[1] > temporal["seconds"][-1]:
            return "unsupported", "Maximum period exceeds selected time span"
    else:
        if temporal["regular_step_seconds"] is None:
            return "unsupported", "Regular temporal grid required"
        if method != "acf" and not finite.all():
            return "unsupported", "Complete observations required; no implicit filling or dropping"
        if method == "stl" and (period is None or len(values) < 2 * period):
            return "skipped", "Explicit period and at least two cycles required"
    return "ready", None
