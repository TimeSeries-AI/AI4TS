"""Bounded explicit long-to-wide plans; no estimator or implicit aggregation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...refusals import refusal, stated
from ..contracts.entries import PlanNotReady, asked, blocked, entry, refuse_replay
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import (
    MAX_CONTRIBUTION_REFERENCES,
    MAX_SOURCE_CELLS,
    MAX_TRANSFORM_FEATURE_CELLS,
    MAX_TRANSFORM_ROWS,
    REDUCE_TRANSFORM,
    enforce_limit,
)
from ..contracts.limits import MAX_DECLARATION_BYTES as MAX_PLAN_BYTES
from ..contracts.limits import MAX_DERIVED_CSV_BYTES as MAX_CSV_BYTES
from ..metadata.semantic_identity import preparation_plan_identity, producer_provenance
from ..preparation import values as value_readings
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256
from ..temporal import formats
from ..temporal.sources import Clarification, declaration
from .reshape_results import (
    inspect_reshape_result as inspect_reshape_result,
)
from .reshape_results import (
    reshape_context as reshape_context,
)
from .reshape_results import (
    run_reshape as run_reshape,
)
from .reshape_source import (
    ROLES as ROLES,
)
from .reshape_source import _read_long, _units, readings_of

PLAN_SCHEMA = "timeseries-reshape-plan-v1"


RESULT_SCHEMA = "timeseries-reshape-result-v1"


# Bump on changed output for a valid input. Keep old versions verifiable with their original checks.
RESHAPE_SEMANTICS = "reshape-1"


RESHAPE_RESULT_VERSIONS = ("reshape-1",)


LIMITS = {
    "output_rows": MAX_TRANSFORM_ROWS,
    "feature_cells": MAX_TRANSFORM_FEATURE_CELLS,
    "contribution_references": MAX_CONTRIBUTION_REFERENCES,
}


def _check_readings(timestamp_rule, readings, roles):
    """A clock reading is one format or one epoch unit; value readings apply to the value column only."""
    if timestamp_rule is not None and not formats.valid_rule(timestamp_rule):
        raise refusal(
            ValueError("Declare one of --timestamp-format FORMAT or --epoch-unit (s, ms, us, ns)"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "timestamp_reading", "check": "one_rule"},
            message="The clock reading must be one strftime format or one epoch unit.",
        )
    if readings is None:
        return
    if not isinstance(readings, dict):
        raise refusal(
            TypeError("Readings must map the value column to its reading"),
            "VALUE_READING_INVALID",
            variant="recover",
            details={"field": "readings"},
            message="The supplied readings declaration is not a JSON object.",
        )
    for rule in readings.values():
        value_readings.validate(rule)
    if isinstance(roles, dict) and set(readings) - {roles.get("value_col")}:
        raise refusal(
            ValueError(f"A long table reads only its value column {roles.get('value_col')!r} by a declared reading"),
            "VALUE_READING_INVALID",
            variant="recover",
            details={"field": "role"},
            message="A measurement reading refers to a column other than the value column.",
        )


def create_reshape_plan(
    csv_path,
    roles=None,
    variables=None,
    timezone=None,
    duplicate_policy=None,
    drop_columns=None,
    feature_units=None,
    confirmed_plan=None,
    execution_identity=None,
    timestamp_rule=None,
    readings=None,
    *,
    _identity=None,
):
    """Plan long-to-wide reshaping without producing a dense table or fitting state.

    Parameters
    ----------
    csv_path : str or Path
        Bounded source long CSV, retained unchanged.
    roles : dict or None
        Confirmed timestamp/variable/value and optional entity/unit/label columns.
    variables : list of str or None
        Explicit selected measurement names in output order.
    timezone : str or None
        Interpretation required for naive clocks.
    duplicate_policy : str or None
        error (default), keep-first or keep-last; selects one complete record.
    drop_columns : list of str or None
        Explicitly excluded non-role metadata columns.
    feature_units : dict or None
        Source-bound or user-confirmed units; never a unit conversion.
    confirmed_plan : dict, str or None
        Same-source previous reshape declaration to reuse.
    execution_identity : dict or None
        Optional caller identity in addition to the reshape semantic version.
    timestamp_rule : dict or None
        Recorded reading of a non-ISO clock: ``{"format": strftime}`` or ``{"epoch_unit": unit}``.
    readings : dict or None
        Recorded reading of the value column, ``{value_column: rule}`` (see ``preparation.values``).

    Returns
    -------
    dict
        A ready, needs_clarification or blocked content-bound plan.
    """
    identity = (
        _identity
        if _identity is not None
        else {"semantic_version": RESHAPE_SEMANTICS, "producer": producer_provenance()}
    )
    plan = dict(
        schema=PLAN_SCHEMA,
        status="needs_clarification",
        unresolved=[],
        errors=[],
        limits=dict(LIMITS),
        budget={
            "run_seconds": 60,
            "inspect_seconds": 30,
            "model_fit": 0,
            "model_predict": 0,
            "statistical_estimation": 0,
            "scaler_fit": 0,
            "provider": 0,
            "replay": 0,
        },
        **identity,
    )
    try:
        if Path(csv_path).is_symlink():
            raise refusal(
                ValueError("Source symlinks are unsupported"),
                "SOURCE_PATH_UNSAFE",
                variant="rerun",
                details={"path": Path(csv_path).name, "check": "symlink"},
                message="The selected source is a symbolic link.",
            )
        initial = inspect_csv(csv_path, _legacy=True)
        plan["source"] = initial
        prior = declaration(confirmed_plan) if confirmed_plan is not None else None
        if prior:
            expected = content_sha256({k: v for k, v in prior.items() if k != "sha256"})
            if prior.get("schema") != PLAN_SCHEMA or expected != prior.get("sha256"):
                raise stated(
                    ValueError("Invalid confirmed reshape plan"),
                    "Pass a verified reshape plan.json from this source to --confirmed-plan.",
                    requires_approval=False,
                )
            if prior.get("source", {}).get("sha256") != file_sha256(csv_path):
                raise refusal(
                    ValueError("Confirmed reshape plan belongs to another source"),
                    "PLAN_OVERRIDE_MISMATCH",
                    variant="inherit",
                    message="The current confirmed_plan differs from the verified declaration.",
                    details={"check": "source", "field": "confirmed_plan"},
                )
            previous = prior["request"]
            roles = previous["roles"] if roles is None else roles
            variables = previous["variables"] if variables is None else variables
            timezone = previous["timezone"] if timezone is None else timezone
            duplicate_policy = previous["duplicate_policy"] if duplicate_policy is None else duplicate_policy
            drop_columns = previous["drop_columns"] if drop_columns is None else drop_columns
            feature_units = previous["feature_units"] if feature_units is None else feature_units
            timestamp_rule = previous.get("timestamp_rule") if timestamp_rule is None else timestamp_rule
            readings = previous.get("readings") if readings is None else readings
        policy = duplicate_policy or "error"
        drops = [] if drop_columns is None else drop_columns
        plan["request"] = declaration(
            {
                "roles": roles,
                "variables": variables,
                "timezone": timezone,
                "duplicate_policy": policy,
                "drop_columns": drops,
                "feature_units": feature_units,
                "confirmed_plan": prior,
                "execution_identity": execution_identity,
                # Recorded only when declared, so plans made before readings replay unchanged.
                **({"timestamp_rule": timestamp_rule} if timestamp_rule is not None else {}),
                **({"readings": readings} if readings is not None else {}),
            }
        )
        if policy not in ("error", "keep-first", "keep-last"):
            raise stated(
                ValueError("Unsupported duplicate policy"),
                "Use --duplicate-policy error, keep-first or keep-last according to the confirmed duplicate policy.",
                requires_approval=False,
            )
        _check_readings(timestamp_rule, readings, roles)
        source, roles, facts, times = _read_long(csv_path, roles, timezone, timestamp_rule)
        if initial != facts:
            raise refusal(
                ValueError("Source changed while planning"),
                "SOURCE_CHANGED",
                variant="during_read",
                message="The source changed before the local read completed.",
                details={"check": "during_read", "stage": "reshape"},
            )
        if variables is None:
            plan["candidates"] = list(dict.fromkeys(source[roles["variable_col"]]))
            raise Clarification(
                "Confirm the selected measurement variables and their order",
                reason="VARIABLES_UNDECLARED",
                why="The variables become the ordered features of every series.",
                target="--feature",
                details={"variable_column": roles["variable_col"]},
            )
        if (
            not isinstance(variables, list)
            or not variables
            or any(not isinstance(v, str) or not v.strip() for v in variables)
            or len(set(variables)) != len(variables)
        ):
            raise stated(
                ValueError("Select distinct nonempty variable names"),
                "Use one --feature for each distinct nonempty variable.",
                requires_approval=False,
            )
        if not set(variables).issubset(set(source[roles["variable_col"]])):
            raise refusal(
                ValueError("Selected variables are absent from the source"),
                "SOURCE_COLUMNS_MISSING",
                variant="select_columns",
                details={"check": "column_absent", "role": "variable"},
                missing=set(variables) - set(source[roles["variable_col"]]),
                message="Selected measurement variables are absent.",
            )
        if not isinstance(drops, list) or len(set(drops)) != len(drops):
            raise stated(
                ValueError("drop_columns must be a list of unique source columns"),
                "Repeat --drop-column once per unique source column to be excluded.",
                requires_approval=False,
            )
        structural = {roles[k] for k in ("variable_col", "value_col", "unit_col") if roles[k]}
        special = {value for value in roles.values() if value}
        if not set(drops).issubset(set(facts["columns"]) - special):
            raise stated(
                ValueError("Only non-role metadata columns can be explicitly dropped"),
                "Remove role names from --drop-column.",
                requires_approval=False,
            )
        metadata = [
            c
            for c in facts["columns"]
            if c not in structural | set(drops) and c not in (roles["sample_id_col"], roles["timestamp_col"])
        ]
        prefix = [roles[k] for k in ("sample_id_col", "timestamp_col") if roles[k]]
        columns = prefix + variables + metadata
        if len(set(columns)) != len(columns):
            raise refusal(
                ValueError("Variable names conflict with output role or metadata headers"),
                "OUTPUT_ROLE_OCCUPIED",
                variant="naming",
                details={"column": next(str(c) for c in columns if columns.count(c) > 1)},
                message="A variable name conflicts with an output role or metadata column.",
            )
        selected = source[roles["variable_col"]].isin(variables)
        rule = (readings or {}).get(roles["value_col"])
        numeric = pd.Series(readings_of(source, roles["value_col"], rule, source.index[selected]), dtype=float)
        if np.isinf(numeric).any():
            raise refusal(
                ValueError("Nonempty readings must be finite numbers"),
                "ARRAY_VALUES_INVALID",
                variant="recover",
                details={"check": "finite", "column": roles["value_col"]},
                message="A nonempty measurement is not a finite number.",
            )
        entities, keys, excluded = {}, {}, []
        chosen_names = set(variables)
        for index in source.index:
            variable = source.at[index, roles["variable_col"]]
            if variable not in chosen_names:
                excluded.append(int(index))
                continue
            entity = source.at[index, roles["sample_id_col"]] if roles["sample_id_col"] else "0"
            entities.setdefault(entity, len(entities))
            key = (entity, times[index])
            keys.setdefault(key, {}).setdefault(variable, []).append(int(index))
        count, width = len(keys), len(variables)
        enforce_limit(count, LIMITS["output_rows"], "Wide output", "rows", REDUCE_TRANSFORM, budget="output_rows")
        enforce_limit(
            count * width,
            LIMITS["feature_cells"],
            "Wide feature output",
            "cells",
            REDUCE_TRANSFORM,
            budget="feature_cells",
        )
        enforce_limit(
            count * len(columns), MAX_SOURCE_CELLS, "Wide output", "cells", REDUCE_TRANSFORM, budget="source_cells"
        )
        enforce_limit(
            int(selected.sum()),
            LIMITS["contribution_references"],
            "Wide contributions",
            "references",
            REDUCE_TRANSFORM,
            budget="contribution_references",
        )
        rows, discarded = [], []
        missing, present, finite = 0, 0, 0
        for key in sorted(keys, key=lambda item: (entities[item[0]], item[1])):
            entity = key[0]
            measurements, retained = {}, []
            for variable, indexes in keys[key].items():
                if len(indexes) > 1 and policy == "error":
                    raise refusal(
                        ValueError(f"Duplicate measurement key: {entity}/{variable}"),
                        "SOURCE_TIMESTAMP_MISMATCH",
                        variant="choice",
                        details={
                            "entity": str(entity),
                            "column": str(variable),
                            "rows": [int(i) for i in indexes[:20]],
                            "rows_total": len(indexes),
                        },
                        message="The source has duplicate measurement keys.",
                    )
                chosen = indexes[-1] if policy == "keep-last" else indexes[0]
                measurements[variable] = {"source_rows": indexes, "selected_row": chosen}
                retained.append(chosen)
                present += 1
                missing += int(pd.isna(numeric.at[chosen]))
                finite += int(pd.notna(numeric.at[chosen]))
                discarded.extend(
                    {"row": i, "retained": chosen, "reason": "unselected-duplicate"} for i in indexes if i != chosen
                )
            values = {}
            for column in metadata:
                labels = {source.at[i, column] for i in retained}
                if len(labels) != 1:
                    raise stated(
                        ValueError(f"Conflicting metadata or label {column}; explicitly drop non-role metadata"),
                        "Obtain approval to resolve conflicting metadata/label readings; use --drop-column only for approved non-role metadata.",
                        requires_approval=True,
                    )
                values[column] = next(iter(labels))
            rows.append({"entity": entity, "time_ns": key[1], "measurements": measurements, "metadata": values})
        semantics, evidence = _units(source, roles, rows, variables, feature_units, facts["sha256"])
        # CSV quoting may double every source character; include headers and all metadata.
        byte_bound = 2 * sum(len(c.encode()) + 3 for c in columns)
        for row in rows:
            byte_bound += 3 * len(columns) + 1 + 40 + width * 26
            byte_bound += 2 * (len(row["entity"].encode()) + sum(len(v.encode()) for v in row["metadata"].values())) + 8
        enforce_limit(byte_bound, MAX_CSV_BYTES, "Estimated wide output", "bytes", REDUCE_TRANSFORM, budget="csv_bytes")
        request = {
            "roles": roles,
            "variables": list(variables),
            "timezone": timezone,
            "duplicate_policy": policy,
            "drop_columns": list(drops),
            "feature_units": copy.deepcopy(feature_units),
            "confirmed_plan": prior,
            "execution_identity": copy.deepcopy(execution_identity),
            **({"timestamp_rule": copy.deepcopy(timestamp_rule)} if timestamp_rule is not None else {}),
            **({"readings": copy.deepcopy(readings)} if readings is not None else {}),
        }
        plan.update(
            status="ready",
            request=request,
            source=facts,
            roles=roles,
            wide_roles={
                "sample_id_col": roles["sample_id_col"],
                "timestamp_col": roles["timestamp_col"],
                "feature_cols": list(variables),
                "label_col": roles["label_col"],
            },
            columns=columns,
            metadata=metadata,
            rows=rows,
            discarded=discarded,
            excluded=excluded,
            feature_semantics=semantics,
            unit_evidence=evidence,
            split=None,
            preview={
                "input_rows": len(source),
                "output_rows": count,
                "feature_cells": count * width,
                "absent_measurements": count * width - present,
                "recorded_missing": missing,
                "finite_measurements": finite,
                "unselected_duplicates": len(discarded),
                "excluded_variable_records": len(excluded),
                "dropped_columns": list(drops),
                "estimated_csv_bytes_upper_bound": byte_bound,
                "split_status": "unsplit",
            },
        )
        if file_sha256(csv_path) != facts["sha256"]:
            raise refusal(
                ValueError("Source changed while planning"),
                "SOURCE_CHANGED",
                variant="during_read",
                message="The source changed before the local read completed.",
                details={"check": "during_read", "stage": "reshape"},
            )
    except Clarification as error:
        plan.update(status="needs_clarification", unresolved=[str(error)], **asked(error))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        blocked(plan, error)
    plan["sha256"] = content_sha256(plan)
    # The exact CLI serialization must fit the declaration reader as well as the CSV.
    plan_bytes = len((json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    try:
        enforce_limit(
            plan_bytes,
            MAX_PLAN_BYTES,
            "Reshape plan declaration",
            "bytes",
            REDUCE_TRANSFORM,
            budget="declaration_bytes",
        )
    except ValueError as error:
        plan = dict(
            schema=PLAN_SCHEMA,
            status="blocked",
            unresolved=[],
            errors=[str(error)],
            **entry(error),
            limits=dict(LIMITS, declaration_bytes=MAX_PLAN_BYTES),
            budget=plan["budget"],
            source={"sha256": plan.get("source", {}).get("sha256")},
            **identity,
        )
        plan["sha256"] = content_sha256(plan)
    return plan


def validate_reshape_plan(plan, csv_path, *, verify=False):
    """Rebuild a ready plan from the unchanged source and confirmed declarations.

    Parameters
    ----------
    plan : dict
        Ready reshape plan.
    csv_path : str or Path
        Actual long source.

    Returns
    -------
    dict
        The validated plan, unchanged.
    """
    if plan.get("schema") != PLAN_SCHEMA:
        raise refusal(
            ValueError("A ready supported reshape plan is required"),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            message="The supplied plan does not describe the requested operation or a supported plan kind.",
            details={"expected_kind": "reshape"},
        )
    if plan.get("status") != "ready":
        raise PlanNotReady(plan, "reshape")
    remedy = "Run ai4ts-cli data reshape plan with the current source and confirmed settings."
    identity = preparation_plan_identity(plan, RESHAPE_SEMANTICS, RESHAPE_RESULT_VERSIONS, remedy, verify)
    rebuilt = create_reshape_plan(csv_path, **plan["request"], _identity=identity)
    if rebuilt != plan:
        refuse_replay(rebuilt, "reshape", plan, [((plan.get("source") or {}).get("sha256"), csv_path)])
        raise refusal(
            ValueError(f"Reshape plan/source/implementation changed. {remedy}"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The reshape plan differs from its recorded content or replay.",
            details={"plan_kind": "reshape", "path": "plan.json", "check": "replay"},
        )
    return plan
