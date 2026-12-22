"""Explicit, source-bound physical-time preparation; no imputation or estimators."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import pandas as pd

from ...refusals import refusal, stated
from ..contracts import entries
from ..contracts.entries import PlanNotReady, blocked, refuse_replay
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import (
    MAX_CONTRIBUTION_REFERENCES,
    MAX_DERIVED_CSV_BYTES,
    MAX_SOURCE_CELLS,
    MAX_TRANSFORM_FEATURE_CELLS,
    MAX_TRANSFORM_ROWS,
    REDUCE_TRANSFORM,
    LimitExceeded,
    enforce_limit,
    temporal_limit_remedy,
)
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import preparation_plan_identity, producer_provenance
from ..preparation.ingestion_plans import _options_invalid, inspect_csv
from ..preparation.registry import file_sha256
from ..profiling import column_hints
from . import formats
from .increments import POLICIES, SUFFIX, counter_increments, output_members
from .results import (
    inspect_temporal_result as inspect_temporal_result,
)
from .results import (
    run_temporal_preprocessing as run_temporal_preprocessing,
)
from .results import (
    temporal_context as temporal_context,
)
from .sources import ROLES, Clarification, _confirmed, _duration, _partition, _role, _source, declaration
from .sources import (
    _timestamps as _timestamps,
)
from .sources import (
    iso as iso,
)

PLAN_SCHEMA = "timeseries-temporal-plan-v1"


RESULT_SCHEMA = "timeseries-temporal-result-v1"


# Bump on changed output for a valid input. Keep old versions verifiable with their original checks.
TEMPORAL_SEMANTICS = "temporal-1"


TEMPORAL_RESULT_VERSIONS = ("temporal-1",)


LIMITS = {
    "output_rows": MAX_TRANSFORM_ROWS,
    "feature_cells": MAX_TRANSFORM_FEATURE_CELLS,
    "contribution_references": MAX_CONTRIBUTION_REFERENCES,
}


def _counters(source, roles, times):
    """The selected features that never decrease except at resets, in time order inside each entity: counter hints."""
    entity = source[roles["sample_id_col"]].reset_index(drop=True) if roles.get("sample_id_col") else None
    groups = column_hints.time_groups(pd.Series(list(times)), entity, len(source))
    if groups is None:
        return []
    return [
        name
        for name in roles["feature_cols"]
        if column_hints.counter(pd.to_numeric(source[name], errors="coerce").reset_index(drop=True), groups, "time")
    ]


def _increment_columns(increments, counter_resets, features, columns):
    """The new increment columns, in the order of INCREMENTS, after refusing options that cannot apply."""
    if increments is None:
        if counter_resets is not None:
            raise _options_invalid("counter_resets requires increments", "counter_resets_alone")
        return []
    names = increments if isinstance(increments, list) else []
    wrong = [name for name in names if name not in features or names.count(name) > 1]
    if wrong or not names:
        column = str(wrong[0]) if wrong else ""
        raise _options_invalid(f"increments must name declared features once each: {column!r}", "increments",
                               column=column)  # fmt: skip
    for name in increments:
        if name + SUFFIX in columns:
            raise _options_invalid(f"The source already has a column {name + SUFFIX!r}", "increment_column",
                                   column=name)  # fmt: skip
    if counter_resets is not None and (
        not isinstance(counter_resets, dict)
        or set(counter_resets) != set(increments)
        or any(value not in POLICIES for value in counter_resets.values())
    ):
        raise _options_invalid("counter_resets must map each increment column to restart or missing", "counter_resets")
    return [name + SUFFIX for name in increments]


def create_temporal_plan(
    csv_path,
    mode=None,
    roles=None,
    frequency=None,
    timezone=None,
    origin="epoch",
    duplicate_policy="error",
    reducers=None,
    drop_columns=None,
    feature_units=None,
    confirmed_plan=None,
    split_plan=None,
    execution_identity=None,
    reshape_result=None,
    merge_result=None,
    temporal_result=None,
    increments=None,
    counter_resets=None,
    *,
    _preview_temporal_result=None,
    _preview_readings=None,
    _preview_scan=None,
    _identity=None,
):
    """Plan explicit time operations without producing transformed numerical data.

    Parameters
    ----------
    csv_path : str or Path
        Bounded source wide CSV; never modified.
    mode : str or None
        normalize, regularize, or aggregate.
    roles : dict or None
        Confirmed entity, timestamp, ordered features and optional label.
    frequency, timezone, origin : str or None
        Fixed duration, naive-clock interpretation and shared grid anchor.
    duplicate_policy : str
        error, keep-first, or keep-last, applied to complete records.
    reducers : dict or None
        Explicit feature-to-mean/sum/last mapping for aggregation.
    drop_columns : list or None
        Explicitly excluded non-role metadata columns.
    feature_units : dict or None
        Source-bound unit declaration; absent units remain unknown.
    confirmed_plan, split_plan : dict, str or None
        Source-matching semantic declaration and optional ready ingestion split.
    execution_identity : dict or None
        Optional caller identity, in addition to the temporal semantic version.
    reshape_result : str, dict or None
        Verified long-to-wide parent; no fitted state or old split is inherited.
    merge_result : str, dict or None
        Unique verified unsplit merge parent, preserved by the temporal result.
    temporal_result : str, dict or None
        Verified composition parent. A temporal run result is refused: plan its original source once instead.
    increments : list of str or None
        Counters among the features whose increments are added beside their levels, as ``NAME@increment``.
    counter_resets : dict or None
        Each counter's reading of a reset: restart (from zero) or missing. Asked when a reset is found.

    Returns
    -------
    dict
        Content-bound ready, needs_clarification or blocked plan.
    """
    request = {
        "mode": mode,
        "roles": copy.deepcopy(roles),
        "frequency": frequency,
        "timezone": timezone,
        "origin": origin,
        "duplicate_policy": duplicate_policy,
        "reducers": copy.deepcopy(reducers),
        "drop_columns": copy.deepcopy(drop_columns),
        "feature_units": copy.deepcopy(feature_units),
        "confirmed_plan": declaration(confirmed_plan) if confirmed_plan is not None else None,
        "split_plan": declaration(split_plan) if split_plan is not None else None,
        "execution_identity": copy.deepcopy(execution_identity),
    }
    if increments is not None or counter_resets is not None:
        request.update(increments=copy.deepcopy(increments), counter_resets=copy.deepcopy(counter_resets))
    plan = dict(
        schema=PLAN_SCHEMA,
        status="needs_clarification",
        request=request,
        unresolved=[],
        errors=[],
        limits=dict(LIMITS),
        budget={"run_seconds": 60, "inspect_seconds": 30},
        **(
            _identity
            if _identity is not None
            else {"semantic_version": TEMPORAL_SEMANTICS, "producer": producer_provenance()}
        ),
    )
    try:
        facts = inspect_csv(csv_path)
        plan["source"] = {k: facts[k] for k in ("sha256", "bytes", "rows", "columns")}
        prior = _confirmed(request["confirmed_plan"], facts) if confirmed_plan is not None else None
        if roles is None and prior:
            roles = prior["roles"]
        derived = None
        parents = {"temporal_result": temporal_result, "reshape_result": reshape_result, "merge_result": merge_result}
        chosen = [key for key, ref in parents.items() if ref is not None]
        if len(chosen) > 1:
            raise ValueError("Choose one top-level derived reference")
        if temporal_result is not None:
            from pathlib import Path

            from ...derived_sources import result_receipt

            parent = Path(temporal_result["path"] if isinstance(temporal_result, dict) else temporal_result).absolute()
            parent_schema = (result_receipt(parent) or {}).get("schema")
            if parent_schema in (RESULT_SCHEMA, "timeseries-entity-selection-v1"):
                raise refusal(
                    ValueError(
                        "A temporal run result cannot be the parent of a temporal plan"
                        if parent_schema == RESULT_SCHEMA
                        else "Select from the prepared full parent instead."
                    ),
                    "RESULT_INPUT_UNSUPPORTED",
                    variant="temporal_parent",
                    details={"path": str(parent), "schema": parent_schema},
                )
        if chosen:
            from .time_basis import _derived

            derived = _derived(csv_path, roles, **parents)
            roles = derived["roles"]
            if (
                roles
                and not roles.get("sample_id_col")
                and (entity := derived.get("role_hints", {}).get("sample_id_col"))
            ):
                roles = dict(roles, sample_id_col=entity)  # the composition's recorded entity, read once (A1)
            request[chosen[0]] = derived["reference"]
            plan[chosen[0]] = derived["reference"]
        if not roles or roles.get("feature_cols") is None:
            raise Clarification(
                "Confirm entity, physical timestamp and ordered measurement roles",
                reason="ROLES_UNDECLARED",
                why="Roles decide which columns are measurements, which identify series and which is the clock.",
                target="--features",
                answer={"supply": "features", "value_type": "string"},
            )
        if timezone is None and prior:
            timezone = prior.get("request", {}).get("timezone")
            request["timezone"] = timezone
        if mode is None:
            raise Clarification(
                "Choose normalize, regularize or aggregate",
                reason="TEMPORAL_MODE_UNDECLARED",
                why="The mode decides whether timestamps are only normalized, placed on a grid, or aggregated.",
                target="--mode",
                choices=[entries.option(mode, set={"mode": mode}) for mode in ("normalize", "regularize", "aggregate")],
            )
        if mode not in ("normalize", "regularize", "aggregate"):
            raise ValueError("Unsupported temporal mode")
        if duplicate_policy not in ("error", "keep-first", "keep-last"):
            raise stated(
                ValueError("Unsupported duplicate policy"),
                "Use --duplicate-policy error, keep-first or keep-last according to the confirmed duplicate policy.",
                requires_approval=False,
            )
        from ..preparation.values import result_readings

        # A grid preview of a verified result reads its cells as that result recorded; its caller verified it.
        readings = result_readings(roles["feature_cols"], derived.get("composition")) if derived else _preview_readings
        source, roles, observed, times = _source(csv_path, roles, timezone, readings=readings)
        if observed["sha256"] != facts["sha256"]:
            raise ValueError("Source changed while planning")
        if _preview_scan is not None:
            _preview_scan.verified = observed["sha256"] == _preview_scan.sha256
        plan["roles"] = roles
        if mode != "normalize" and frequency is None:
            raise Clarification(
                "Declare the target fixed-duration frequency",
                reason="GRID_FREQUENCY_UNDECLARED",
                why="The frequency decides the regular grid that every observation is placed on.",
                target="--frequency",
                details={"timestamp_column": roles["timestamp_col"]},
                answer={"supply": "frequency", "value_type": "string"},
            )
        step = _duration(frequency) if mode != "normalize" else None
        if mode == "normalize" and (frequency is not None or reducers):
            raise stated(
                ValueError("normalize does not accept frequency or reducers"),
                "Remove --frequency and --reducers for --mode normalize.",
                requires_approval=False,
            )
        anchor = formats.EPOCH if origin == "epoch" else formats.instant(origin)
        if anchor.tzinfo is None or pd.isna(anchor):
            raise stated(
                ValueError("origin must be epoch or an explicit timezone-aware instant"),
                "Set --origin to epoch or an explicit offset-aware timestamp.",
                requires_approval=False,
            )
        anchor = int(anchor.tz_convert("UTC").as_unit("ns").value)
        if mode == "aggregate" and reducers is None:
            counters = _counters(source, roles, times)
            raise Clarification(
                "Declare mean, sum or last for each selected feature"
                + (f". {column_hints.reducer_text(counters)}" if counters else ""),
                reason="REDUCERS_UNDECLARED",
                why="Each reducer decides how observations inside one grid step become one value.",
                target="--reducers",
                details={"features": roles["feature_cols"], **({"counters": counters} if counters else {})},
            )
        if mode == "aggregate" and (
            not isinstance(reducers, dict)
            or set(reducers) != set(roles["feature_cols"])
            or any(v not in ("mean", "sum", "last") for v in reducers.values())
        ):
            raise stated(
                ValueError("reducers must name every selected feature with mean, sum or last"),
                "Rerun with one supported mean, sum or last --reducers entry per --features column.",
                requires_approval=False,
            )
        if mode != "aggregate" and reducers:
            raise stated(
                ValueError("reducers require aggregate mode"),
                "Remove --reducers for --mode regularize.",
                requires_approval=False,
            )
        dropped = drop_columns or []
        special = [roles[k] for k in ROLES if k != "feature_cols" and roles[k] is not None]
        if (
            not isinstance(dropped, list)
            or len(set(dropped)) != len(dropped)
            or not set(dropped).issubset(source.columns)
            or set(dropped) & set(special + roles["feature_cols"])
        ):
            raise stated(
                ValueError("drop_columns may only explicitly exclude non-role metadata"),
                "Remove role columns from --drop-columns; retain the declared role mapping.",
                requires_approval=False,
            )
        added = _increment_columns(increments, counter_resets, roles["feature_cols"], list(source.columns))
        width = len(roles["feature_cols"]) + len(added)
        counts = {name: {"resets": 0, "corrections": 0, "missing_increments": 0} for name in increments or ()}
        output_columns = [c for c in source.columns if c not in dropped] + added
        metadata = [c for c in source.columns if c not in special + roles["feature_cols"] + dropped]
        if roles["label_col"]:
            metadata.append(roles["label_col"])
        donor, _assignment, boundaries = _partition(source, roles, times, request["split_plan"], csv_path)
        groups = []
        total = 0
        estimated_bytes = sum(2 * len(c.encode("utf-8")) + 3 for c in output_columns)
        refs = 0
        grid_remedy = temporal_limit_remedy(REDUCE_TRANSFORM, _preview_temporal_result, grid=True)
        rows_by_role = {name: [] for name in ("train", "val", "test")}
        grouped = source.groupby(roles["sample_id_col"], sort=False) if roles["sample_id_col"] else [("0", source)]
        for entity, frame in grouped:
            ordered = sorted(frame.index.tolist(), key=lambda i: (times[i], i))
            by_time = {}
            for row in ordered:
                by_time.setdefault(times[row], []).append(row)
            if duplicate_policy == "error" and any(len(rows) > 1 for rows in by_time.values()):
                raise refusal(
                    ValueError(f"Duplicate physical timestamps in entity {entity!r}; declare a duplicate policy"),
                    "SOURCE_TIMESTAMP_MISMATCH",
                    variant="choice",
                    details={"entity": str(entity)},
                    message="The entity has duplicate physical instants.",
                )
            retained = [rows[-1] if duplicate_policy == "keep-last" else rows[0] for rows in by_time.values()]
            discarded = [
                {"row": row, "retained": keep, "reason": "unselected-duplicate"}
                for rows, keep in zip(by_time.values(), retained)
                for row in rows
                if row != keep
            ]
            constant = {
                c: source.loc[retained[0], c] for c in metadata if source.loc[retained, c].nunique(dropna=False) == 1
            }
            if mode == "aggregate" and set(constant) != set(metadata):
                raise ValueError(
                    f"Varying metadata require explicit exclusion: {sorted(set(metadata) - set(constant))}"
                )
            low, high = times[retained[0]], times[retained[-1]]
            if mode == "regularize" and any((times[i] - anchor) % step for i in retained):
                raise refusal(
                    ValueError("Observation is off the declared grid; no rounding or snapping performed"),
                    "CLOCK_CADENCE_MISMATCH",
                    variant="choice",
                    details={"check": "off_grid", "entity": str(entity)},
                    message="An observation is outside the declared grid.",
                )
            first = low if mode == "regularize" else anchor + ((low - anchor) // step) * step if step else low
            last = high if mode == "regularize" else anchor + ((high - anchor) // step) * step if step else high
            count = len(retained) if mode == "normalize" else (last - first) // step + 1
            if mode == "aggregate" and not pd.Timestamp.min.value <= last + step <= pd.Timestamp.max.value:
                raise ValueError("Bucket end overflows supported physical time")
            total += count
            refs += len(retained) * len(roles["feature_cols"])
            if counts:
                members = output_members(mode, retained, times, first, count, step, anchor)
                for name in increments:
                    policy = counter_resets[name] if counter_resets else None
                    cells, found = counter_increments(members, source[name], policy)
                    refs += sum(len(cell[1]) for cell in cells)
                    for key, value in found.items():
                        counts[name][key] += value
            metadata_size = sum(
                max(len(str(source.at[i, c]).encode("utf-8")) for i in retained) * 2 + 3 for c in metadata
            )
            estimated_bytes += count * (
                64 + 27 * width + metadata_size + 2 * len(str(entity).encode("utf-8")) + len(source.columns) + 4
            )
            # Omitting the grid skips these projections, not the input guards.
            # The projected CSV and the raw CSV share the source_cells budget.
            try:
                enforce_limit(
                    total, LIMITS["output_rows"], "Temporal output", "rows", grid_remedy, budget="output_rows"
                )
                enforce_limit(
                    total * width,
                    LIMITS["feature_cells"],
                    "Temporal feature output",
                    "cells",
                    grid_remedy,
                    budget="feature_cells",
                )
                enforce_limit(
                    refs,
                    LIMITS["contribution_references"],
                    "Temporal contributions",
                    "references",
                    REDUCE_TRANSFORM,
                    budget="contribution_references",
                )
                enforce_limit(
                    total * len(output_columns),
                    MAX_SOURCE_CELLS,
                    "Temporal output",
                    "cells",
                    grid_remedy,
                    budget="source_cells",
                )
                enforce_limit(
                    estimated_bytes,
                    MAX_DERIVED_CSV_BYTES,
                    "Estimated temporal output",
                    "bytes",
                    REDUCE_TRANSFORM,
                    budget="output_bytes",
                )
            except LimitExceeded as error:
                if _preview_scan is not None and _preview_scan.verified:
                    _preview_scan.grid_limit = dict(error.details)
                raise
            boundary = boundaries.get(str(entity))
            if (
                boundary
                and mode == "aggregate"
                and "entity_role" not in boundary
                and any((cut - anchor) % step for cut in boundary.values())
            ):
                raise refusal(
                    ValueError("Existing split boundary falls inside an aggregation bucket"),
                    "SPLIT_POLICY_UNSUPPORTED",
                    variant="choice",
                    details={"operation": "aggregate", "boundary": "split"},
                )
            group = {
                "entity": str(entity),
                "rows": frame.index.tolist(),
                "retained": retained,
                "discarded": discarded,
                "first": first,
                "last": last,
                "count": count,
                "constants": constant,
                "original_first": low,
                "original_last": high,
                "boundary": boundary,
            }
            groups.append(group)
            if donor:
                for offset in range(count):
                    point = times[retained[offset]] if mode == "normalize" else first + offset * step
                    role = _role(point, boundary)
                    rows_by_role[role].append(total - count + offset)
        if donor and not all(rows_by_role.values()):
            raise ValueError("Temporal operation emptied an inherited split")
        reset = [name for name in counts if counts[name]["resets"]]
        if reset and counter_resets is None:
            raise Clarification(
                f"Declare how a reset of {', '.join(reset)} is read: --counter-resets restart or missing",
                reason="COUNTER_RESET_UNDECLARED",
                why="A reset decides whether the increment of its step is the reading after it or missing.",
                target="--counter-resets",
                details={"columns": reset, "resets": sum(counts[name]["resets"] for name in reset)},
                choices=[
                    entries.option(
                        "restart", label="the counter restarted from zero", set={"counter_resets": "restart"}
                    ),
                    entries.option(
                        "missing", label="leave the increment of that step missing", set={"counter_resets": "missing"}
                    ),
                ],
            )
        units = feature_units
        if units is None and prior and prior.get("feature_semantics"):
            unit_state = prior["feature_semantics"]
        else:
            unit_state = None
        if derived and derived["feature_semantics"]:
            inherited = derived["feature_semantics"]
            supplements = {}
            if unit_state:
                for feature in roles["feature_cols"]:
                    old, new = unit_state["units"][feature], inherited["units"][feature]
                    if old != "unknown" and new not in ("unknown", old):
                        raise refusal(
                            ValueError("Confirmed units conflict with reshape source units"),
                            "FEATURE_SEMANTICS_MISMATCH",
                            variant="restore_or_match",
                            message="The recorded units semantics are invalid or inconsistent.",
                            details={"check": "units"},
                        )
                    if new == "unknown" and old != "unknown":
                        supplements[feature] = old
            unit_state = inherited
            if supplements:
                unit_state = prepare_feature_semantics(
                    supplements, roles["feature_cols"], facts["sha256"], unit_state=inherited
                )
        semantic = prepare_feature_semantics(units, roles["feature_cols"], facts["sha256"], unit_state=unit_state)
        plan.update(
            groups=groups,
            times_ns=times,
            metadata=metadata,
            columns=output_columns,
            frequency_ns=step,
            origin_ns=anchor,
            feature_semantics=semantic,
            split=(
                {"policy": donor["split"]["policy"], "seed": donor["split"]["seed"], "rows": rows_by_role}
                if donor
                else None
            ),
            preview={
                "input_rows": len(source),
                "output_rows": total,
                "feature_cells": total * width,
                "estimated_csv_bytes_upper_bound": estimated_bytes,
                "contribution_references": refs,
                "original_missing": int(source[roles["feature_cols"]].isna().sum().sum()),
                "retained_rows": sum(len(g["retained"]) for g in groups),
                "unselected_duplicates": sum(len(g["discarded"]) for g in groups),
                "grid_added_rows": total - sum(len(g["retained"]) for g in groups) if mode == "regularize" else 0,
                "dropped_columns": dropped,
                "split_status": "inherited" if donor else "unsplit",
                "bucket_rule": "[start,end), labelled end" if mode == "aggregate" else None,
                **({"increments": [{"column": name, **counts[name]} for name in increments]} if counts else {}),
            },
            status="ready",
        )
        if file_sha256(csv_path) != facts["sha256"]:
            if _preview_scan is not None:
                _preview_scan.verified = False
            raise ValueError("Source changed while planning")
    except Clarification as error:
        plan.update(unresolved=[str(error)], **entries.asked(error))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        if _preview_scan is not None and isinstance(error, OSError):
            _preview_scan.verified = False
        blocked(plan, error)
    plan["sha256"] = content_sha256(plan)
    return plan


def validate_temporal_plan(plan, csv_path, *, verify=False):
    """Rebuild ready plan semantics from the actual unchanged source.

    Parameters
    ----------
    plan : dict
        Ready temporal plan.
    csv_path : str or Path
        Actual source to validate against all recorded declarations.

    Returns
    -------
    dict
        The validated plan.
    """
    if plan.get("schema") != PLAN_SCHEMA:
        raise refusal(
            ValueError("A ready supported temporal plan is required"),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            message="The supplied plan does not describe the requested operation or a supported plan kind.",
            details={"expected_kind": "temporal"},
        )
    if plan.get("status") != "ready":
        raise PlanNotReady(plan, "temporal")
    remedy = "Run ai4ts-cli data temporal plan with the current source and confirmed settings."
    identity = preparation_plan_identity(plan, TEMPORAL_SEMANTICS, TEMPORAL_RESULT_VERSIONS, remedy, verify)
    rebuilt = create_temporal_plan(csv_path, **plan["request"], _identity=identity)
    if rebuilt != plan:
        refuse_replay(rebuilt, "temporal", plan, [((plan.get("source") or {}).get("sha256"), csv_path)])
        raise refusal(
            ValueError(f"Temporal plan/source/implementation changed. {remedy}"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The temporal plan differs from its recorded content or replay.",
            details={"plan_kind": "temporal", "path": "plan.json", "check": "replay"},
        )
    return plan
