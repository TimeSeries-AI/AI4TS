"""Explicit time meaning, structural preview and opt-in ingestion v2 (no estimators)."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ...refusals import stated
from ..contracts.entries import PlanBlocked, asked, blocked
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import REDUCE_TIME_INPUT, temporal_limit_remedy
from ..preparation.ingestion_plans import COMPOSE_TIME_COMMAND, _inspect_csv, inspect_csv
from ..preparation.registry import file_sha256
from ..profiling.column_account import account_columns
from . import formats
from .plans import create_temporal_plan
from .sources import Clarification, _source


def _derived(csv_path, roles, temporal_result=None, reshape_result=None, merge_result=None):
    if sum(ref is not None for ref in (temporal_result, reshape_result, merge_result)) > 1:
        raise ValueError("Choose one top-level derived source")
    if merge_result is not None:
        from ..tabular.merge import merge_context

        return merge_context(merge_result, csv_path, roles)
    if temporal_result is not None:
        from .results import temporal_context

        return temporal_context(temporal_result, csv_path, roles)
    if reshape_result is not None:
        from ..tabular.reshape_results import reshape_context

        return reshape_context(reshape_result, csv_path, roles)
    return None


def _grid_support(source, plan):
    step, anchor, times = plan["frequency_ns"], plan["origin_ns"], plan["times_ns"]
    features = plan["roles"]["feature_cols"]
    counts = {feature: {"finite": 0, "missing": 0, "longest_unsupported_run": 0} for feature in features}
    reducers = plan["request"]["reducers"] or {}
    for group in plan["groups"]:
        rows = group["retained"]
        points = (
            [times[row] for row in rows]
            if plan["request"]["mode"] == "regularize"
            else [anchor + (times[row] - anchor) // step * step for row in rows]
        )
        buckets = np.array([(point - group["first"]) // step for point in points], dtype=np.int64)
        # First occurrence in the reversed order is each bucket's last retained row.
        last_buckets, last_positions = np.unique(buckets[::-1], return_index=True)
        for feature in features:
            finite = source.loc[rows, feature].notna().to_numpy()
            if reducers.get(feature) == "last":
                supported = last_buckets[finite[::-1][last_positions]].tolist()
            else:
                supported = np.unique(buckets[finite]).tolist()
            edges = [-1, *supported, group["count"]]
            longest = max(right - left - 1 for left, right in itertools.pairwise(edges))
            counts[feature]["finite"] += len(supported)
            counts[feature]["missing"] += group["count"] - len(supported)
            counts[feature]["longest_unsupported_run"] = max(counts[feature]["longest_unsupported_run"], longest)
    return {
        "output_rows": plan["preview"]["output_rows"],
        "feature_cells": plan["preview"]["feature_cells"],
        "features": counts,
        "frequency_ns": step,
        "origin_ns": anchor,
        "mode": plan["request"]["mode"],
        "estimated_csv_bytes_upper_bound": plan["preview"]["estimated_csv_bytes_upper_bound"],
        "limits": plan["limits"],
        "bucket_rule": plan["preview"]["bucket_rule"],
    }


@dataclass
class _PreviewScan:
    """Transient source binding for the CLI, outside the signed preview and plan."""

    sha256: str | None = None
    verified: bool = False
    grid_limit: dict | None = None


def preview_time_basis(
    csv_path,
    roles=None,
    *,
    timezone=None,
    frequency=None,
    origin="epoch",
    mode="regularize",
    reducers=None,
    drop_columns=None,
    temporal_result=None,
    reshape_result=None,
    merge_result=None,
    _plan_snapshot=False,
    _description=None,
    _scan=None,
):
    """Preview physical intervals and optional fixed-grid support without producing data.

    Parameters
    ----------
    csv_path : str or Path
        One raw or verified derived wide CSV, under the existing CSV limits.
    roles : dict, optional
        Confirmed entity, timestamp, measurement and label roles. No inference.
    timezone : str, optional
        Explicit timezone for naive clocks; mixed/ambiguous clocks are rejected.
    frequency, origin : str, optional
        Candidate fixed seconds/minutes/hours and aware anchor (or ``epoch``).
    mode : str
        Exact ``regularize`` (default) or explicitly reduced ``aggregate``.
    reducers, drop_columns : dict, list, optional
        Existing temporal aggregation/exclusion declarations.
    temporal_result, reshape_result, merge_result : str or dict, optional
        At most one explicit independently verified source reference.

    Returns
    -------
    dict
        Bounded ready/needs_clarification/blocked structure. Unknown missing
        instants stay None without a schedule. No grid values are generated.
    """
    value = {
        "schema": "timeseries-time-preview-v1",
        "status": "needs_clarification",
        "unresolved": [],
        "errors": [],
        "entities": [],
        "finite_support": {},
        "grid": None,
        "roles": None,
        "limitations": [
            "Interval variation alone does not establish dropped samples.",
            "Grid support is not imputation truth or a prediction-quality estimate.",
            "No resampling, interpolation, fitting or model execution occurred.",
        ],
    }
    try:
        remedy = temporal_limit_remedy(REDUCE_TIME_INPUT, temporal_result)
        facts, frame = _inspect_csv(
            csv_path, date_parts=not _plan_snapshot, cell_remedy=remedy, legacy=_plan_snapshot, roles=roles
        )
        value["source"] = facts
        derived = _derived(csv_path, roles, temporal_result, reshape_result, merge_result)
        if derived:
            roles = derived["roles"]
            value["derived_reference"] = derived["reference"]
            value["inherited_split"] = derived["split"]
        if not _plan_snapshot or _description is not None:
            if derived and roles and not roles.get("sample_id_col"):
                entity = derived.get("role_hints", {}).get("sample_id_col")
                if entity is not None:
                    roles = dict(roles, sample_id_col=entity)
            if derived and not _plan_snapshot:
                facts = inspect_csv(
                    csv_path, _roles=roles, _composition=derived.get("composition"), _cell_remedy=remedy, _result=True
                )
                value["source"] = facts
            account = (
                account_columns(
                    csv_path, frame, roles=roles, composition=(derived or {}).get("composition"), result=bool(derived)
                )
                if _plan_snapshot
                else facts["column_account"]
            )
            if _description is not None:
                _description["column_account"] = account
            if account["questions"]:
                raise Clarification(" ".join(account["questions"]), questions=account["decisions"])
        if not roles or not roles.get("feature_cols"):
            raise Clarification(
                f"Confirm entity, timestamp and ordered feature roles or use {COMPOSE_TIME_COMMAND} for date parts",
                reason="ROLES_UNDECLARED",
                why="Roles decide which columns are measurements, which identify series and which is the clock.",
                target="--features",
                answer={"supply": "features", "value_type": "string"},
            )
        if not roles.get("timestamp_col"):
            raise Clarification(
                f"Confirm a physical timestamp column or use {COMPOSE_TIME_COMMAND} for date parts",
                reason="TIMESTAMP_UNDECLARED",
                why="The clock orders every observation and decides the time grid.",
                target="--timestamp",
                answer={"supply": "timestamp", "value_type": "string"},
            )
        from ..preparation.values import result_readings

        readings = result_readings(roles.get("feature_cols"), derived.get("composition")) if derived else None
        source, roles, observed, times = _source(csv_path, roles, timezone, readings=readings)
        if facts["sha256"] != observed["sha256"]:
            raise ValueError("Source changed while previewing time")
        value["roles"] = roles
        value["roles_sha256"] = content_sha256(roles)
        naive = all(formats.instant(item).tzinfo is None for item in source[roles["timestamp_col"]])
        value["requires_normalization"] = naive
        groups = source.groupby(roles["sample_id_col"], sort=False) if roles["sample_id_col"] else [("0", source)]
        for entity, frame in groups:
            rows = frame.index.tolist()
            points = [times[row] for row in rows]
            differences = [right - left for left, right in itertools.pairwise(points)]
            positive = [item / 1e9 for item in differences if item > 0]
            counts = Counter(points)
            duplicates = [row for row in rows if counts[times[row]] > 1]
            reversed_rows = [rows[index + 1] for index, difference in enumerate(differences) if difference < 0]
            regular = bool(differences) and len(set(differences)) == 1 and differences[0] > 0
            value["entities"].append(
                {
                    "entity": str(entity),
                    "rows": rows,
                    "times_ns": points,
                    "interval_seconds": (
                        {
                            "min": min(positive),
                            "median": float(np.median(positive)),
                            "max": max(positive),
                        }
                        if positive
                        else None
                    ),
                    "regular_step_seconds": differences[0] / 1e9 if regular else None,
                    "missing_time_points": None,
                    "duplicate_rows": duplicates,
                    "reversed_rows": reversed_rows,
                }
            )
            value["requires_normalization"] |= bool(reversed_rows)
        value["finite_support"] = {
            feature: {
                "finite": int(source[feature].notna().sum()),
                "missing": int(source[feature].isna().sum()),
            }
            for feature in roles["feature_cols"]
        }
        if _scan is not None:
            _scan.sha256 = observed["sha256"]
            _scan.verified = True
        if frequency is not None:
            if mode not in ("regularize", "aggregate"):
                raise stated(
                    ValueError("A grid requires regularize or aggregate semantics"),
                    "Use --grid-mode regularize or --grid-mode aggregate according to the confirmed operation.",
                    requires_approval=False,
                )
            if _scan is not None:
                # The planner must independently observe the same source.
                _scan.verified = False
            grid_plan = create_temporal_plan(
                csv_path,
                mode=mode,
                roles=roles,
                timezone=timezone,
                frequency=frequency,
                origin=origin,
                reducers=reducers,
                drop_columns=drop_columns,
                _preview_temporal_result=derived["reference"] if temporal_result is not None else None,
                _preview_readings=readings,
                _preview_scan=_scan,
            )
            if grid_plan["status"] == "needs_clarification":
                raise Clarification("; ".join(grid_plan["unresolved"]), questions=grid_plan.get("questions", []))
            if grid_plan["status"] != "ready":
                # PlanBlocked forwards the first refusal only. Do not lose a competing blocker.
                if _scan is not None and (
                    len(grid_plan.get("diagnostics", ())) != 1
                    or len(grid_plan["errors"]) != 1
                    or grid_plan.get("questions")
                    or grid_plan.get("unresolved")
                ):
                    _scan.grid_limit = None
                raise PlanBlocked(grid_plan)
            value["grid"] = _grid_support(source, grid_plan)
        elif reducers or drop_columns or mode != "regularize":
            raise Clarification(
                "Declare a target frequency for the candidate grid",
                reason="GRID_FREQUENCY_UNDECLARED",
                why="The frequency decides the regular grid that every observation is placed on.",
                target="--frequency",
                details={"timestamp_column": roles["timestamp_col"]},
                answer={"supply": "frequency", "value_type": "string"},
            )
        if file_sha256(csv_path) != facts["sha256"]:
            if _scan is not None:
                _scan.verified = False
            raise ValueError("Source changed during time preview")
        value["status"] = "ready"
    except Clarification as error:
        value.update(unresolved=[str(error)], **asked(error))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        if _scan is not None and isinstance(error, OSError):
            _scan.verified = False
        blocked(value, error)
    if _scan is not None and _scan.verified and value["status"] != "ready":
        # A refusal or late question bypassed the normal final fingerprint check.
        try:
            _scan.verified = file_sha256(csv_path) == _scan.sha256
        except OSError:
            _scan.verified = False
    value["sha256"] = content_sha256(value)
    return value
