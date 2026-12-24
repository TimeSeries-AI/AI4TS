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

from ..contracts.entries import Clarification, Questions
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
            raise refusal(
                ValueError("Invalid declaration file"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "file", "path": path.name},
                message="The supplied declaration is not a safe regular JSON file.",
            )
        enforce_limit(
            path.stat().st_size,
            MAX_DECLARATION_BYTES,
            "JSON declaration",
            "bytes",
            "Use a smaller plan or remove unnecessary declaration fields",
            budget="declaration_bytes",
        )
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise refusal(
                error,
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "file", "check": "decode", "path": path.name},
            )
    if not isinstance(value, dict):
        raise refusal(
            ValueError("A JSON object declaration is required"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "object"},
            message="The declaration is not a JSON object.",
        )
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except ValueError as error:
        raise refusal(
            ValueError("A declaration value is not finite JSON"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "object", "check": "finite"},
        ) from error


def recorded_declaration(path, field):
    """Read a declaration located by a verified layout, not an explicit user path."""
    try:
        return declaration(path)
    except ValueError as error:
        if getattr(error, "reason", None) != "DECLARATION_INVALID":
            raise
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": path.name, "field": field, "check": error.details.get("check", "structure")},
        )
    except OSError as error:
        raise refusal(
            error,
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details={"path": path.name, "error": type(error).__name__},
        )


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
        raise refusal(
            ValueError("Prior plan has no confirmed roles"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "roles"},
            message="The supplied prior plan lacks confirmed roles.",
        )
    return value


def _duration(value):
    match = re.fullmatch(r"([1-9][0-9]*)\s*(s|sec|seconds?|min|minutes?|h|hours?)", str(value))
    if not match:
        raise refusal(
            ValueError("frequency must be a positive integer duration in seconds, minutes or hours"),
            "FREQUENCY_INVALID",
            variant="rerun",
            details={"field": "frequency"},
            message="The physical frequency is not a positive fixed duration.",
        )
    factor = 3600 if match[2].startswith("h") else 60 if match[2].startswith("min") else 1
    nanos = int(match[1]) * factor * 1_000_000_000
    if nanos > np.iinfo(np.int64).max:
        raise refusal(
            ValueError("frequency overflows supported physical time"),
            "FREQUENCY_INVALID",
            variant="rerun",
            details={"field": "frequency"},
            message="The physical frequency exceeds the supported time range.",
        )
    return nanos


def _timestamps(values, timezone, *, run="compose", source=None):
    """Physical instants of the clock VALUES; RUN and a merge SOURCE decide where a reading or timezone is declared."""
    column = str(values.name or "TIME")
    named = {"column": column, **({"source": source} if source else {})}
    variant = formats.CLOCK_REPAIR.get(run, "repair_clock")
    local = "source_entry" if source else "resolve_local_time"  # a merge source declares its zone in --sources
    if pd.to_numeric(values.replace("", np.nan), errors="coerce").notna().any():
        raise refusal(
            ValueError(
                "Numeric epoch timestamps are read only after normalization. "
                + formats.declaring_hint(values, column, run, source)
            ),
            "TIMESTAMP_UNREADABLE",
            variant=variant,
            details={"check": "epoch", **named},
            message="The source epoch timestamps have not been normalized.",
        )
    if not values.astype(str).str.strip().str.match(formats.ISO).all():
        stray, text = formats.stray_values(values, column)
        others = values if stray is None else values[~stray]
        if not others.astype(str).str.strip().str.match(formats.ISO).all():
            text += f"{' ' if text else ''}Physical timestamps must be ISO 8601. " + formats.declaring_hint(
                others, column, run, source
            )
        raise refusal(
            ValueError(text),
            "TIMESTAMP_UNREADABLE",
            variant=variant if stray is None else "not_times",
            details={"check": "format", **named},
            message="The physical timestamps are not ISO 8601.",
        )
    stamps = [formats.instant(value) for value in values]
    if any(pd.isna(stamp) for stamp in stamps):
        raise refusal(
            ValueError("Invalid or empty physical timestamp"),
            "TIMESTAMP_UNREADABLE",
            variant=variant,
            details={"check": "missing", **named},
            message="A physical timestamp is invalid or empty.",
        )
    naive = [stamp.tzinfo is None for stamp in stamps]
    if any(naive) and not all(naive):
        raise refusal(
            ValueError("Mixed timezone-aware and naive timestamps are unsupported"),
            "LOCAL_TIME_INVALID",
            variant=local,
            details={"check": "mixed_awareness", **named},
            message="The source mixes offset-aware and naive timestamps.",
        )
    if all(naive):
        if not timezone and source:
            # A merge source declares its zone in its own --sources entry; merge plan has no --timezone.
            raise Clarification(
                f"Timestamps in {column!r} of source {source!r} are naive. Declare "
                f'{{"timezone": "<IANA zone>"}} for source {source!r} in --sources.',
                reason="TIMEZONE_UNDECLARED",
                why="Naive timestamps become instants only in a declared time zone.",
                target="--sources",
                details=named,
            )
        if not timezone and all(stamp == stamp.normalize() for stamp in stamps):
            timezone = "UTC"  # calendar days: no value has a time of day that a zone could move
        if not timezone:
            raise Clarification(
                f"The times in {column!r} have no time zone. Set --timezone to the one they were recorded in, such as "
                "Europe/Berlin",
                reason="TIMEZONE_UNDECLARED",
                why="Naive timestamps become instants only in a declared time zone.",
                target="--timezone",
                answer={"supply": "timezone", "value_type": "timezone"},
            )
        if not source:
            formats.check_zone(timezone)
        try:
            stamps = [stamp.tz_localize(timezone, ambiguous="raise", nonexistent="raise") for stamp in stamps]
        except Exception as error:
            gap = not source and any(
                pd.isna(stamp.tz_localize(timezone, ambiguous=True, nonexistent="NaT")) for stamp in stamps
            )
            raise refusal(
                ValueError(f"Invalid/ambiguous/nonexistent timezone interpretation: {error}"),
                "LOCAL_TIME_INVALID",
                variant="skipped_hour" if gap else local,
                details={"check": "gap" if gap else "interpretation", "timezone": str(timezone), **named},
                message="The local timestamps cannot be resolved under the declared timezone.",
            ) from error
    return [int(stamp.tz_convert("UTC").as_unit("ns").value) for stamp in stamps]


def read_clock(raw, rule, timezone, *, run="compose", source=None):
    """The instants of the clock RAW. Its reading and its time zone are asked about together."""
    ask = Questions()
    clock = ask.read(formats.iso_clock, raw, rule, run=run, source=source)
    if clock is None:
        # The candidate readings agree on whether the times carry a zone, so the first one tells.
        rule = ask.open[0].questions[0]["choices"][0]["value"]
        try:
            ask.read(
                _timestamps, formats.iso_clock(raw, rule, run=run, source=source), timezone, run=run, source=source
            )
        except ValueError:
            pass  # refused only under a reading that is not chosen yet
        ask.settle()
    return _timestamps(clock, timezone, run=run, source=source)


def iso(nanos):
    """Render a physical instant without discarding subsecond precision."""
    return formats.from_nanos(nanos).isoformat().replace("+00:00", "Z")


def _source(csv_path, roles, timezone, *, timestamp_rule=None, readings=None, run="compose", source=None):
    """Read a source's measurements and physical clock.

    A merge source states its own readings (TIMESTAMP_RULE, READINGS), and its questions name SOURCE; other callers
    keep the strict ISO clock, refused with a normalising hint.
    """
    from ..profiling.analysis_source import read_analysis_source

    path = Path(csv_path)
    if path.is_symlink():
        raise refusal(
            ValueError("Source symlinks are unsupported"),
            "SOURCE_PATH_UNSAFE",
            variant="rerun",
            details={"path": path.name, "check": "symlink"},
            message="The selected source is a symbolic link.",
        )
    ask, column = Questions(), (roles or {}).get("timestamp_col")
    read = ask.read(read_analysis_source, path, roles, max_bytes=None, readings=readings, run=run, source=source)
    if read is None and column and run != "compose":
        raw = pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False, encoding="utf-8-sig")[column]
        try:
            ask.read(read_clock, raw, timestamp_rule, timezone, run=run, source=source)
        except ValueError:
            pass  # a clock that cannot be read is refused once the values have their reading
    ask.settle()
    frame, roles, facts = read
    if not roles["timestamp_col"]:
        raise Clarification(
            f"Confirm a physical timestamp column or use {COMPOSE_TIME_COMMAND} for date parts",
            reason="TIMESTAMP_UNDECLARED",
            why="The clock orders every observation and decides the time grid.",
            target="--timestamp",
            answer={"supply": "timestamp", "value_type": "string"},
        )
    clock = frame[roles["timestamp_col"]]
    if timestamp_rule is not None or run != "compose":
        return frame, roles, facts, read_clock(clock, timestamp_rule, timezone, run=run, source=source)
    return frame, roles, facts, _timestamps(clock, timezone, run=run, source=source)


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
    if cutoffs := donor["split"].get("cutoffs"):
        if "left_out" in donor["split"]:
            raise refusal(
                ValueError("A split that leaves series out cannot pass to a new time grid. Plan the split after it"),
                "SPLIT_POLICY_UNSUPPORTED",
                variant="choice",
                details={"operation": "time_grid", "boundary": "left_out"},
            )
        shared = {role: int(at) for role, at in zip(cutoffs, formats.nanos(list(cutoffs.values())))}
        # The next plan settles these series again, so their rows go back to the roles of their times.
        history = donor["split"]["rows"].get("history_only", ())
        assignment.update({row: _role(times[row], shared) for row in history})
        donor = dict(donor, split={key: value for key, value in donor["split"].items() if key != "test_only"})
        return donor, assignment, {str(entity): shared for entity, _ in groups}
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
