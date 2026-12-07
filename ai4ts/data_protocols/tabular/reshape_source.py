"""Validate long-table roles and measurement units."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd

from ai4ts.refusals import refusal

from ...refusals import stated
from ..metadata.feature_semantics import prepare_feature_semantics
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256
from ..temporal.sources import Clarification, _timestamps

ROLES = ("sample_id_col", "timestamp_col", "variable_col", "value_col", "unit_col", "label_col")


def _read_long(path, roles, timezone):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Source symlinks are unsupported")
    facts = inspect_csv(path, _legacy=True)
    if not isinstance(roles, dict):
        raise Clarification(
            "Confirm entity, timestamp, variable and value columns",
            reason="ROLES_UNDECLARED",
            why="The long-table roles decide which rows form each series and each measurement.",
            details={"layout": "long"},
        )
    if set(roles) - set(ROLES):
        raise ValueError("Unsupported long-table roles")
    roles = {key: copy.deepcopy(roles.get(key)) for key in ROLES}
    if any(not roles[key] for key in ("timestamp_col", "variable_col", "value_col")):
        raise Clarification(
            "Confirm timestamp, variable and value columns",
            reason="ROLES_UNDECLARED",
            why="The long-table roles decide which rows form each series and each measurement.",
            details={"layout": "long"},
        )
    columns = [value for value in roles.values() if value is not None]
    if any(not isinstance(c, str) for c in columns) or len(set(columns)) != len(columns):
        raise stated(
            ValueError("Role columns must be distinct strings"),
            "Use different source columns for --timestamp, --variable, --value and any other role flags.",
        )
    if not set(columns).issubset(facts["columns"]):
        raise stated(
            ValueError("Role names must be source columns"),
            "Check --timestamp, --variable, --value and any other declared role against the CSV header.",
        )
    source = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if roles["sample_id_col"] and source[roles["sample_id_col"]].str.strip().eq("").any():
        raise ValueError("Entity identifiers cannot be empty")
    if source[roles["variable_col"]].str.strip().eq("").any():
        raise ValueError("Measurement variable names cannot be empty")
    times = _timestamps(source[roles["timestamp_col"]], timezone)
    if file_sha256(path) != facts["sha256"]:
        raise refusal(
            ValueError("Source changed while reading"),
            "SOURCE_CHANGED",
            variant="during_read",
            message="The source changed before the local read completed.",
            details={"check": "during_read", "stage": "reshape"},
        )
    return source, roles, facts, times


def _units(source, roles, rows, variables, supplied, source_sha):
    declared = prepare_feature_semantics(supplied, variables, source_sha) if supplied is not None else None
    units, evidence = {}, {}
    for variable in variables:
        selected = [row["measurements"][variable]["selected_row"] for row in rows if variable in row["measurements"]]
        labels = [source.at[index, roles["unit_col"]] for index in selected] if roles["unit_col"] else []
        known = set(labels) - {""}
        if len(known) > 1:
            raise ValueError(f"Conflicting source units for {variable}")
        value = next(iter(known), "unknown")
        explicit = declared["units"][variable] if declared else "unknown"
        if known and explicit not in ("unknown", value):
            raise ValueError(f"Explicit unit conflicts with source unit for {variable}")
        if known and "" in labels and explicit != value:
            raise Clarification(
                f"Confirm blank-unit records for {variable}; other records declare {value}",
                reason="UNIT_AMBIGUOUS",
                why="A unit decides how a measurement is compared and reported.",
                target="--units",
                details={"variable": variable, "unit": value},
            )
        units[variable] = value if known else explicit
        evidence[variable] = {"source_rows": selected, "source_units": labels, "explicit_unit": explicit}
    if not roles["unit_col"] and declared is None:
        return None, evidence
    declaration_record = {
        "units": units,
        "origin": "user-confirmed" if declared else "source",
        "source_sha256": source_sha,
        "reference": ("long measurement unit column " + roles["unit_col"]) if roles["unit_col"] else "explicit units",
    }
    return prepare_feature_semantics(declaration_record, variables, source_sha), evidence
