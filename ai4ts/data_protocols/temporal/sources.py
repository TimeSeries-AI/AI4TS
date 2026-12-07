"""Read temporal declarations, source time, and split boundaries."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ...refusals import stated
from ..contracts.entries import Clarification
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import (
    MAX_DECLARATION_BYTES,
    enforce_limit,
)
from ..preparation.ingestion_plans import COMPOSE_TIME_COMMAND, validate_ingestion_plan
from . import formats

ROLES = ("feature_cols", "sample_id_col", "timestamp_col", "label_col")


def declaration(value):
    """Read a bounded JSON declaration or copy an already supplied mapping."""
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.is_symlink() or not path.is_file():
            raise stated(
                ValueError("Invalid declaration file"),
                "Check the selected JSON declaration's path, size and file type.",
            )
        enforce_limit(
            path.stat().st_size,
            MAX_DECLARATION_BYTES,
            "JSON declaration",
            "bytes",
            "Use a smaller plan or remove unnecessary declaration fields",
            budget="declaration_bytes",
        )
        value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise stated(
            ValueError("A JSON object declaration is required"),
            "Supply a JSON object in the selected declaration file.",
        )
    return json.loads(json.dumps(value, allow_nan=False))


def _confirmed(value, source):
    value = declaration(value)
    body = {k: v for k, v in value.items() if k not in ("sha256", "execution_identity")}
    # Analysis plans include execution identity in their content hash.
    if value.get("schema") == "timeseries-analysis-plan-v1":
        body = {k: v for k, v in value.items() if k != "sha256"}
    if value.get("sha256") != content_sha256(body):
        raise refusal(
            ValueError("Confirmed plan does not match its content/source"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            details={"plan_kind": "confirmed", "check": "digest"},
            message="The confirmed plan content differs from its recorded digest.",
        )
    if value.get("source", {}).get("sha256") != source["sha256"]:
        raise refusal(
            ValueError("Confirmed plan does not match its content/source"),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            details={"field": "confirmed_plan", "check": "source"},
            message="The current source differs from the confirmed plan source.",
        )
    if not value.get("roles"):
        raise stated(
            ValueError("Prior plan has no confirmed roles"),
            "Supply a source-matching --confirmed-plan with roles or declare the confirmed roles explicitly.",
        )
    return value


def _duration(value):
    match = re.fullmatch(r"([1-9][0-9]*)\s*(s|sec|seconds?|min|minutes?|h|hours?)", str(value))
    if not match:
        raise stated(
            ValueError("frequency must be a positive integer duration in seconds, minutes or hours"),
            "Set --frequency to a positive fixed duration such as 5min.",
        )
    factor = 3600 if match[2].startswith("h") else 60 if match[2].startswith("min") else 1
    nanos = int(match[1]) * factor * 1_000_000_000
    if nanos > np.iinfo(np.int64).max:
        raise stated(
            ValueError("frequency overflows supported physical time"),
            "Correct --frequency to a fixed duration representable within the source time span.",
        )
    return nanos


def _timestamps(values, timezone):
    if pd.to_numeric(values.replace("", np.nan), errors="coerce").notna().any():
        raise ValueError(
            "Numeric epoch timestamps are read only after normalization. "
            + formats.normalising_hint(values, values.name or "TIME")
        )
    if not values.astype(str).str.strip().str.match(formats.ISO).all():
        raise ValueError(
            "Physical timestamps must be ISO 8601. " + formats.normalising_hint(values, values.name or "TIME")
        )
    stamps = [pd.Timestamp(value) for value in values]
    if any(pd.isna(stamp) for stamp in stamps):
        raise stated(
            ValueError("Invalid or empty physical timestamp"),
            "Inspect the declared timestamp column for missing or unparseable clock values.",
        )
    naive = [stamp.tzinfo is None for stamp in stamps]
    if any(naive) and not all(naive):
        raise ValueError("Mixed timezone-aware and naive timestamps are unsupported")
    if all(naive):
        if not timezone:
            raise Clarification(
                "Declare timezone for naive timestamps",
                reason="TIMEZONE_UNDECLARED",
                why="Naive timestamps become instants only in a declared time zone.",
                target="--timezone",
                answer={"supply": "timezone", "value_type": "timezone"},
            )
        try:
            stamps = [stamp.tz_localize(timezone, ambiguous="raise", nonexistent="raise") for stamp in stamps]
        except Exception as error:
            raise stated(
                ValueError(f"Invalid/ambiguous/nonexistent timezone interpretation: {error}"),
                "Inspect --timezone and the affected timestamps for invalid zones or daylight-saving gaps and folds.",
            ) from error
    return [int(stamp.tz_convert("UTC").as_unit("ns").value) for stamp in stamps]


def iso(nanos):
    """Render a physical instant without discarding subsecond precision."""
    return pd.Timestamp(nanos, unit="ns", tz="UTC").isoformat().replace("+00:00", "Z")


def _source(csv_path, roles, timezone):
    from ..profiling.analysis_source import read_analysis_source

    path = Path(csv_path)
    if path.is_symlink():
        raise ValueError("Source symlinks are unsupported")
    source, roles, facts = read_analysis_source(path, roles, max_bytes=None)
    if not roles["timestamp_col"]:
        raise Clarification(
            f"Confirm a physical timestamp column or use {COMPOSE_TIME_COMMAND} for date parts",
            reason="TIMESTAMP_UNDECLARED",
            why="The clock orders every observation and decides the time grid.",
            target="--timestamp",
            answer={"supply": "timestamp", "value_type": "string"},
        )
    times = _timestamps(source[roles["timestamp_col"]], timezone)
    return source, roles, facts, times


def _partition(source, roles, times, split_plan, csv_path):
    if split_plan is None:
        return None, {}, {}
    donor = declaration(split_plan)
    validate_ingestion_plan(donor, csv_path)
    if donor["roles"] != roles or donor["split"]["policy"] not in ("entity", "chronological", "entity_chronological"):
        raise refusal(
            ValueError("Prior split roles/policy conflict with physical-time preprocessing"),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            message="The current roles/policy differs from the verified declaration.",
            details={"check": "split", "field": "roles/policy"},
        )
    assignment = {row: role for role, rows in donor["split"]["rows"].items() for row in rows}
    if set(assignment) != set(source.index):
        raise refusal(
            ValueError("Prior split must cover every original row"),
            "SPLIT_COVERAGE_INVALID",
            variant="bound",
            details={"check": "coverage", "expected_rows": len(source), "actual_rows": len(assignment)},
        )
    boundaries = {}
    groups = source.groupby(roles["sample_id_col"], sort=False) if roles["sample_id_col"] else [("0", source)]
    for entity, group in groups:
        present = {assignment[row] for row in group.index}
        if donor["split"]["policy"] == "entity":
            if len(present) != 1:
                raise refusal(
                    ValueError("Entity isolation was lost"),
                    "RECORDED_SPLIT_ENTITY_ISOLATION_INVALID",
                    variant="restore",
                    details={"roles": sorted(present)[:20], "roles_total": len(present)},
                )
            boundaries[str(entity)] = {"entity_role": next(iter(present))}
        else:
            if present != {"train", "val", "test"}:
                raise refusal(
                    ValueError("Temporal split requires all three roles per entity"),
                    "SPLIT_COVERAGE_INVALID",
                    variant="bound",
                    details={"check": "entity_roles"},
                )
            boundaries[str(entity)] = {
                role: min(times[row] for row in group.index if assignment[row] == role) for role in ("val", "test")
            }
            for row in group.index:
                if assignment[row] != _role(times[row], boundaries[str(entity)]):
                    raise refusal(
                        ValueError("Prior physical-time split is not chronological"),
                        "RECORDED_SPLIT_CHRONOLOGY_INVALID",
                        variant="restore",
                        details={"role": assignment[row]},
                    )
    return donor, assignment, boundaries


def _role(time, boundary):
    if "entity_role" in boundary:
        return boundary["entity_role"]
    return "train" if time < boundary["val"] else "val" if time < boundary["test"] else "test"
