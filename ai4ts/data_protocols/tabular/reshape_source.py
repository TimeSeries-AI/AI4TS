"""Validate long-table roles and measurement units."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import math
from pathlib import Path

import pandas as pd

from ai4ts.refusals import refusal

from ..metadata.feature_semantics import prepare_feature_semantics
from ..preparation import values as value_readings
from ..preparation.ingestion_plans import inspect_csv
from ..preparation.registry import file_sha256
from ..temporal import formats
from ..temporal.sources import Clarification, _timestamps

ROLES = ("sample_id_col", "timestamp_col", "variable_col", "value_col", "unit_col", "label_col")


def _read_long(path, roles, timezone, timestamp_rule=None):
    path = Path(path)
    if path.is_symlink():
        raise refusal(
            ValueError("Source symlinks are unsupported"),
            "SOURCE_PATH_UNSAFE",
            variant="rerun",
            details={"path": path.name, "check": "symlink"},
            message="The selected source is a symbolic link.",
        )
    facts = inspect_csv(path, _legacy=True)
    if not isinstance(roles, dict):
        raise Clarification(
            "Confirm entity, timestamp, variable and value columns",
            reason="ROLES_UNDECLARED",
            why="The long-table roles decide which rows form each series and each measurement.",
            details={"layout": "long"},
        )
    if set(roles) - set(ROLES):
        raise refusal(
            ValueError("Unsupported long-table roles"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "long_table_roles"},
            message="The long-table role declaration is unsupported.",
        )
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
        raise refusal(
            ValueError("Role columns must be distinct strings"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "role_names"},
            message="The long-table role names overlap or are invalid.",
        )
    if not set(columns).issubset(facts["columns"]):
        raise refusal(
            ValueError("Role names must be source columns"),
            "SOURCE_COLUMNS_MISSING",
            variant="select_columns",
            details={"check": "column_absent", "role": "long_table"},
            message="Required long-table role columns are absent.",
        )
    source = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if roles["sample_id_col"] and source[roles["sample_id_col"]].str.strip().eq("").any():
        raise refusal(
            ValueError("Entity identifiers cannot be empty"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": roles["sample_id_col"]},
            message="A source entity identifier is empty.",
        )
    if source[roles["variable_col"]].str.strip().eq("").any():
        raise refusal(
            ValueError("Measurement variable names cannot be empty"),
            "VARIABLE_NAME_MISSING",
            variant="recover",
            details={"column": roles["variable_col"]},
            message="A measurement variable name is empty.",
        )
    times = _timestamps(_clock(source[roles["timestamp_col"]], timestamp_rule), timezone)
    if file_sha256(path) != facts["sha256"]:
        raise refusal(
            ValueError("Source changed while reading"),
            "SOURCE_CHANGED",
            variant="during_read",
            message="The source changed before the local read completed.",
            details={"check": "during_read", "stage": "reshape"},
        )
    return source, roles, facts, times


def _clock(raw, rule):
    """ISO text of the clock read by its recorded RULE; without one, a non-ISO clock is asked about, never guessed."""
    if rule is None:
        present = raw[raw.str.strip().ne("")]
        if not present.str.strip().str.match(formats.ISO).all() and (rules := formats.candidate_rules(present)):
            text, item = formats.question(str(raw.name), present, rules, run="reshape plan")
            raise Clarification(text, questions=[item])
        return raw  # ISO, or refused by _timestamps with its normalising hint
    try:
        stamps = formats.parse(raw, rule)
    except ValueError as error:
        if getattr(error, "reason", None):
            raise
        raise refusal(
            ValueError(f"Timestamps in {raw.name!r} do not fit the declared reading {formats.describe(rule)}: {error}"),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock",
            details={"check": "format", "column": str(raw.name)},
            message="The source timestamps do not match the declared reading.",
        ) from error
    return pd.Series([stamp.isoformat() for stamp in stamps], index=raw.index, name=raw.name)


def readings_of(source, column, rule, rows):
    """The cells of COLUMN in ROWS as floats, read by the recorded RULE; without one, a reading is asked about."""
    raw = source.loc[rows, column]
    if rule is None and (rules := value_readings.candidate_rules(raw)):
        text, item = value_readings.question(column, raw, rules, run="reshape plan")
        raise Clarification(text, questions=[item])
    return {index: cell_value(source.at[index, column], rule, column) for index in rows}


def cell_value(raw, rule, column):
    """One measurement as a float (NaN when missing), read by RULE or as a plain number."""
    try:
        text = (
            value_readings.apply(raw, rule) if rule else ("" if raw.strip() in value_readings.STANDARD_MISSING else raw)
        )
    except ValueError as error:
        raise refusal(
            ValueError(f"{error} in {column!r}"),
            "MEASUREMENT_UNREADABLE",
            variant="recover",
            details={"column": str(column), "reading": (getattr(error, "details", None) or {}).get("reading", "")},
            message="A cell does not match its column's declared reading.",
        ) from error
    if text == "":
        return math.nan
    try:
        return float(text)
    except ValueError as error:
        raise refusal(
            ValueError(f"Values in {column!r} are neither numbers nor in a reading that fits the column: {raw!r}"),
            "MEASUREMENT_UNREADABLE",
            variant="recover",
            details={"column": str(column)},
            message="A measurement column holds values that no reading fits.",
        ) from error


def _units(source, roles, rows, variables, supplied, source_sha):
    declared = prepare_feature_semantics(supplied, variables, source_sha) if supplied is not None else None
    units, evidence = {}, {}
    for variable in variables:
        selected = [row["measurements"][variable]["selected_row"] for row in rows if variable in row["measurements"]]
        labels = [source.at[index, roles["unit_col"]] for index in selected] if roles["unit_col"] else []
        known = set(labels) - {""}
        if len(known) > 1:
            raise refusal(
                ValueError(f"Conflicting source units for {variable}"),
                "UNIT_MISMATCH",
                variant="choice",
                details={
                    "variable": str(variable),
                    "units": [str(v) for v in sorted(known)[:5]],
                    "units_total": len(known),
                },
                message="Source records disagree on the measurement unit.",
            )
        value = next(iter(known), "unknown")
        explicit = declared["units"][variable] if declared else "unknown"
        if known and explicit not in ("unknown", value):
            raise refusal(
                ValueError(f"Explicit unit conflicts with source unit for {variable}"),
                "UNIT_MISMATCH",
                variant="choice",
                details={
                    "variable": str(variable),
                    "units": [str(value), str(explicit)],
                    "units_total": 2,
                },
                message="The explicit unit conflicts with source records.",
            )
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
