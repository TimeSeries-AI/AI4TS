"""Read and profile a source for statistical analysis."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ..contracts.csv_records import absent_columns
from ..contracts.entries import Clarification
from ..contracts.limits import MAX_ANALYSIS_CSV_BYTES
from ..preparation import values as value_readings
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256
from ..temporal import formats

RESULT_KEYS = ("temporal_result", "reshape_result", "merge_result")


def plan_readings(plan):
    """How a plan made from a verified result reads its copied source again: as when it was planned, asking nothing.

    A ready plan was planned without an open reading, so every feature then read as plain numbers or empty.
    """
    return (
        value_readings.result_readings(plan["roles"]["feature_cols"])
        if any(plan.get(key) for key in RESULT_KEYS)
        else None
    )


def read_analysis_source(
    csv_path, roles, *, max_bytes=MAX_ANALYSIS_CSV_BYTES, readings=None, run="compose", source=None
):
    """Read bounded CSV data without sorting or repairing temporal defects.

    Parameters
    ----------
    csv_path : str or Path
        Unmodified UTF-8 wide CSV.
    roles : dict
        Explicit feature and optional identifier/time/label columns.
    max_bytes : int or None
        Analysis snapshot bound by default. None uses the general CSV input bound.
    readings : dict or None
        Declared readings of feature columns, ``{column: rule}`` (see ``preparation.values``).
    run, source : str
        The command, and for merge plan the source, whose declarations answer a reading question.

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
    declared = [*features, *special] if isinstance(features, list) else []
    missing = [c for c in dict.fromkeys(c for c in declared if isinstance(c, str)) if c not in facts["columns"]]
    if missing:
        raise absent_columns(missing, facts["columns"], "features_special_roles")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(c, str) for c in features)
        or len(set(features + special)) != len(features + special)
    ):
        raise refusal(
            ValueError("Feature and special roles must be unique source columns"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "features_special_roles"},
            message="Feature and special roles are not unique available columns.",
        )
    column = None  # the declared column whose reading is refused
    try:
        checked = {}
        for column, rule in (readings or {}).items():
            checked[column] = value_readings.validate(rule)
        readings, column = checked, None
        if unknown := sorted(set(readings) - set(features)):
            column = unknown[0]
            raise refusal(
                ValueError(f"Value readings apply to declared features only; got {unknown}"),
                "VALUE_READING_INVALID",
                variant="recover",
                details={"field": "role"},
                message="A measurement reading refers to a column that is not a declared feature.",
            )
    except ValueError as error:
        if source is None:
            raise
        # A merge source's readings are corrected in its own --sources entry.
        named = {} if column is None else {"column": str(column)}
        raise refusal(
            ValueError(f"Source {source!r}{'' if column is None else f', column {column!r}'}: {error}"),
            "VALUE_READING_INVALID",
            variant="source_entry",
            details={**(getattr(error, "details", None) or {}), "source": source, **named},
            message="The measurement reading declaration is invalid.",
        ) from error
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    # A feature whose cells need a reading (codes, separators, booleans) is asked about, never read by default.
    asked = [
        value_readings.question(column, frame[column], rules, run=run, source=source)
        for column in features
        if column not in readings and (rules := value_readings.candidate_rules(frame[column]))
    ]
    if asked:
        raise Clarification(" ".join(text for text, _ in asked), questions=[item for _, item in asked])
    raw = frame[features].copy()
    for column in features:
        try:
            if column in readings:
                cells = frame[column].map(lambda cell, rule=readings[column]: value_readings.apply(cell, rule))
                frame[column] = pd.to_numeric(cells.replace("", np.nan), errors="raise").astype(float)
                continue
            values = frame[column].str.strip()
            values = values.mask(values.isin(value_readings.STANDARD_MISSING))
            frame[column] = pd.to_numeric(values, errors="raise").astype(float)
        except ValueError as error:
            reading = (getattr(error, "details", None) or {}).get("reading")
            of = f"{column!r}" + (f" of source {source!r}" if source else "")
            text = column not in readings and not value_readings.any_number(raw[column])
            raise refusal(
                ValueError(f"Values in {of} are neither numbers nor in the reading of the column: {error}"),
                "MEASUREMENT_UNREADABLE",
                # A merge source's reading is amended in its own --sources entry.
                variant="source_entry" if source else "text_column" if text else "recover",
                details={
                    "column": column,
                    **({"source": source} if source else {}),
                    **({"reading": reading} if reading else {}),
                },
                message="The declared measurement column holds text, without any number."
                if text
                else "A measurement column holds values that its reading does not fit.",
            ) from error
    infinite = np.isinf(frame[features].to_numpy())
    if infinite.any():
        index = int(np.flatnonzero(infinite.any(axis=0))[0])
        # The refused cells are those whose read value is not finite, after the column's declared reading.
        value_readings.refuse_non_finite(features[index], raw[features[index]][infinite[:, index]], source=source)
    if roles["sample_id_col"] and frame[roles["sample_id_col"]].str.strip().eq("").any():
        raise refusal(
            ValueError("Entity identifiers cannot be empty"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": roles["sample_id_col"]},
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
    return frame, roles, facts


def require_readable_clock(source, roles):
    """Ask how a non-ISO clock is read, with its candidate readings, or refuse it when none fits."""
    column = roles["timestamp_col"]
    if not column:
        return
    present = source[column][source[column].str.strip().ne("")].str.strip()
    if present.str.match(formats.ISO).all():
        return
    if rules := formats.candidate_rules(present):
        text, item = formats.question(column, present, rules)
        raise Clarification(text, questions=[item])
    formats.strict(present, column)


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
    present = raw[raw.str.strip().ne("")]
    if not present.str.strip().str.match(formats.ISO).all():
        formats.strict(present, column)  # never coerced; planning asked about the whole column first
    times = formats.instants(raw, coerce=True)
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
        try:
            cadence = float(pd.Timedelta(expected_frequency).total_seconds())
        except (ValueError, TypeError, OverflowError):
            cadence = np.nan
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
