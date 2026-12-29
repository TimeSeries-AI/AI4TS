"""Read and validate input sources for exact joins."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from pathlib import Path

from ...refusals import refusal, stated
from ..contracts.entries import Questions
from ..contracts.limits import (
    MAX_CSV_BYTES,
    MAX_DECLARATION_BYTES,
    MAX_DERIVED_CSV_BYTES,
    MAX_MERGE_CONTRIBUTION_REFERENCES,
    MAX_MERGE_SOURCES,
    MAX_SOURCE_CELLS,
    MAX_TRANSFORM_FEATURE_CELLS,
    MAX_TRANSFORM_ROWS,
    REDUCE_SOURCE,
    enforce_limit,
)
from ..metadata.feature_semantics import prepare_feature_semantics
from ..preparation.values import result_readings
from ..temporal import formats
from ..temporal.sources import Clarification, _source

LIMITS = {
    "input_bytes": 2 * MAX_CSV_BYTES,
    "source_cells": MAX_SOURCE_CELLS,
    "output_rows": MAX_TRANSFORM_ROWS,
    "feature_cells": MAX_TRANSFORM_FEATURE_CELLS,
    "output_bytes": MAX_DERIVED_CSV_BYTES,
    "output_cells": MAX_SOURCE_CELLS,
    "contribution_references": MAX_MERGE_CONTRIBUTION_REFERENCES,
    "declaration_bytes": MAX_DECLARATION_BYTES,
}


FIELDS = {
    "source_id",
    "path",
    "roles",
    "timezone",
    "timestamp_format",
    "epoch_unit",
    "readings",
    "feature_units",
    "retain_columns",
    "drop_columns",
    "reshape_result",
    "temporal_result",
}


def safe_path(value):
    """Reject symlinks in the complete explicitly supplied local path."""
    path = Path(value).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise refusal(
            ValueError("Source/result path symlinks are unsupported"),
            "SOURCE_PATH_UNSAFE",
            variant="rerun",
            details={"path": path.name, "check": "symlink"},
            message="The selected source or result path contains a symbolic link.",
        )
    return path.resolve()


def _parents(sources):
    """Check the fixed four-branch shape before any inspector can recurse."""
    from ..preparation import composition
    from ..temporal.artifact_files import _json

    seen = set()
    for source in sources:
        refs = [key for key in ("reshape_result", "temporal_result") if source.get(key) is not None]
        if len(refs) > 1:
            raise stated(
                ValueError("Choose one derived parent per source"),
                "Obtain approval to correct --sources to one temporal_result or reshape_result parent per entry.",
                requires_approval=True,
            )
        if not refs:
            continue
        kind = refs[0]
        ref = source[kind]
        root = safe_path(ref["path"] if isinstance(ref, dict) else ref)
        if str(root) in seen:
            raise ValueError("Duplicate/cyclic parent directory")
        seen.add(str(root))
        from ...derived_sources import result_receipt

        if (result_receipt(root) or {}).get("schema") == "timeseries-entity-selection-v1":
            raise refusal(
                ValueError("A selection cannot be a merge parent."),
                "RESULT_INPUT_UNSUPPORTED",
                variant="merge_parent",
                details={"path": str(root), "schema": "timeseries-entity-selection-v1"},
            )
        plan = _json(root, "plan.json")
        if plan.get("merge_result") or plan.get("request", {}).get("merge_result"):
            raise ValueError("Nested merge parents are unsupported")
        expected = "timeseries-temporal-plan-v1" if kind == "temporal_result" else "timeseries-reshape-plan-v1"
        if plan.get("schema") != expected:
            raise ValueError("Unsupported parent shape")
        prior = plan.get("reshape_result") or plan.get("temporal_result")
        if prior:
            ancestor = safe_path(prior["path"])
            if str(ancestor) in seen:
                raise ValueError("Duplicate/cyclic parent directory")
            seen.add(str(ancestor))
            if plan.get("reshape_result"):
                if _json(ancestor, "plan.json").get("schema") != "timeseries-reshape-plan-v1":
                    raise ValueError("Unsupported reshape ancestor")
            elif _json(ancestor, "result.json").get("schema") != composition.SCHEMA:
                raise ValueError("Unsupported composition ancestor")
    enforce_limit(
        len(seen),
        2 * MAX_MERGE_SOURCES,
        "Merge ancestry",
        "results",
        "Use fewer derived inputs",
        budget="merge_ancestry",
    )


def _inputs(sources, snapshots=None):
    from ..temporal.time_basis import _derived

    _parents(sources)
    prepared, ask = [], Questions()
    total_bytes = total_cells = 0
    for item in sources:
        if not isinstance(item, dict) or set(item) - FIELDS:
            raise stated(
                ValueError("Unsupported source declaration fields"),
                "Obtain approval to correct unsupported --sources keys to the documented schema; preserve actual parents and roles.",
                requires_approval=True,
            )
        source_id = item.get("source_id")
        if not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", source_id):
            raise stated(
                ValueError("source_id must be a safe unique identifier"),
                "Obtain approval to correct source_id in --sources to a unique safe identifier.",
                requires_approval=True,
            )
        path = safe_path(snapshots[source_id] if snapshots is not None else item["path"])
        roles = item.get("roles")
        derived = _derived(path, roles, item.get("temporal_result"), item.get("reshape_result"))
        if derived:
            roles = derived["roles"]
        if not roles or not roles.get("feature_cols"):
            ask.open.append(
                Clarification(
                    f"Confirm roles for source {source_id}",
                    reason="ROLES_UNDECLARED",
                    why="Roles decide which columns of each source are merged as measurements.",
                    target="--sources",
                    details={"source": source_id},
                )
            )
            continue
        rule = {
            key: item[field]
            for field, key in (("timestamp_format", "format"), ("epoch_unit", "epoch_unit"))
            if item.get(field) is not None
        } or None
        if rule is not None and not formats.valid_rule(rule):
            clock = roles.get("timestamp_col") if isinstance(roles, dict) else None
            raise refusal(
                ValueError(
                    f"Source {source_id} declares its clock reading by one timestamp_format (a strftime format) or "
                    "one epoch_unit (s, ms, us or ns) in --sources"
                ),
                "DECLARATION_INVALID",
                variant="source_entry",
                details={
                    "source": source_id,
                    "field": "timestamp_reading",
                    "check": "one_rule",
                    **({"column": clock} if isinstance(clock, str) else {}),
                },
                message="The clock reading must be one strftime format or one epoch unit.",
            )
        if derived and (rule is not None or item.get("readings") is not None):
            # Reading a verified parent's cells again would change its evidence without a new result.
            raise refusal(
                ValueError(
                    f"Source {source_id} is a verified result, read by the readings it records; remove "
                    "timestamp_format, epoch_unit and readings from its --sources entry"
                ),
                "DECLARATION_INVALID",
                variant="parent_reading",
                details={"source": source_id, "field": "timestamp_reading" if rule is not None else "readings"},
                message="A verified parent's cells cannot be read again by a new declaration.",
            )
        if item.get("readings") is not None and not isinstance(item["readings"], dict):
            raise refusal(
                TypeError(f"readings of source {source_id} must map feature columns to readings"),
                "VALUE_READING_INVALID",
                variant="source_entry",
                details={"source": source_id, "field": "readings"},
                message="The supplied readings declaration is not a JSON object.",
            )
        read = ask.read(
            _source,
            path,
            roles,
            item.get("timezone"),
            timestamp_rule=rule,
            readings=result_readings(roles["feature_cols"]) if derived else item.get("readings"),
            run="merge plan",
            source=source_id,
        )
        if read is None:
            continue
        frame, roles, facts, times = read
        total_bytes += facts["bytes"]
        total_cells += facts["rows"] * len(facts["columns"])
        enforce_limit(
            total_bytes, LIMITS["input_bytes"], "Combined merge input", "bytes", REDUCE_SOURCE, budget="input_bytes"
        )
        enforce_limit(
            total_cells, LIMITS["source_cells"], "Combined merge input", "cells", REDUCE_SOURCE, budget="source_cells"
        )
        state = prepare_feature_semantics(
            item.get("feature_units"),
            roles["feature_cols"],
            facts["sha256"],
            derived["feature_semantics"] if derived else None,
        )
        index = {}
        for row in frame.index:
            entity = str(frame.at[row, roles["sample_id_col"]]) if roles["sample_id_col"] else "0"
            key = (entity, times[row])
            if key in index:
                raise refusal(
                    ValueError(f"Duplicate physical key in {source_id}: rows {index[key]} and {row}"),
                    "SOURCE_TIMESTAMP_MISMATCH",
                    variant="choice",
                    details={"entity": entity, "rows": [int(index[key]), int(row)], "rows_total": 2},
                    message="The source contains a duplicate physical key.",
                )
            index[key] = int(row)
        prepared.append(
            {
                "source_id": source_id,
                "frame": frame,
                "roles": roles,
                "facts": facts,
                "times": times,
                "index": index,
                "semantics": state,
                "derived": derived,
                "path": path,
            }
        )
    ask.settle()
    return prepared
