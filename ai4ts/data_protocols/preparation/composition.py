"""Row-preserving UTC timestamp composition and independent lineage verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from ...refusals import classified, refusal, refusal_details
from ...tsa_cli_core import from_error
from ..contracts.csv_records import csv_header, csv_records
from ..contracts.entries import forward_failure
from ..contracts.limits import MAX_CSV_BYTES, MAX_DECLARATION_BYTES, MAX_SOURCE_CELLS, REDUCE_SOURCE, enforce_limit
from ..temporal import formats
from . import values as value_readings
from .ingestion_plans import DATE_PARTS
from .registry import file_sha256

SCHEMA = "timeseries-date-part-composition-v1"


UTC = timezone.utc


INTEGER = re.compile(r"[+-]?[0-9]+")


def _utc_timestamp(values, zone):
    parts = {}
    for part, value in values:
        value = value.strip()
        if not INTEGER.fullmatch(value):
            raise refusal(
                ValueError(f"Expected an integer {part} date part"),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "calendar_component", "part": part},
                message="A calendar component is not an integer.",
            )
        parts[part] = int(value)
    try:
        wall_time = datetime(**parts)
    except ValueError as error:
        raise refusal(
            ValueError(f"Invalid date parts: {error}"),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock",
            details={"check": "calendar_component"},
            message="The supplied calendar components do not form a valid date and time.",
        ) from error
    first, second = wall_time.replace(tzinfo=zone, fold=0), wall_time.replace(tzinfo=zone, fold=1)
    instant = first.astimezone(UTC)
    if first.utcoffset() != second.utcoffset():
        alternate = second.astimezone(UTC)
        if all(t.astimezone(zone).replace(tzinfo=None) == wall_time for t in (instant, alternate)):
            raise refusal(
                ValueError(f"Ambiguous local time {wall_time} in {zone.key}"),
                "LOCAL_TIME_INVALID",
                variant="resolve_local_time",
                details={"check": "fold", "timezone": zone.key},
                message="The local timestamp is ambiguous.",
            )
        raise refusal(
            ValueError(f"Nonexistent local time {wall_time} in {zone.key}"),
            "LOCAL_TIME_INVALID",
            variant="resolve_local_time",
            details={"check": "gap", "timezone": zone.key},
            message="The local timestamp does not exist.",
        )
    return instant.isoformat(timespec="seconds").removesuffix("+00:00") + "Z"


def _normalize_timestamp(raw, zone, rule=None):
    if rule is not None:
        try:
            stamp = formats.parse([raw], rule).iloc[0]
        except (ValueError, TypeError, OverflowError) as error:
            raise refusal(
                ValueError(f"Timestamp {raw!r} does not fit {formats.describe(rule)}"),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "format"},
                message="The timestamp does not fit the declared representation.",
            ) from error
        return _to_utc(stamp, raw, zone)
    try:
        value = raw.strip()
        if not re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ]|$)", value):
            raise ValueError
        stamp = pd.to_datetime(value, format="ISO8601")
    except ValueError as error:
        raise refusal(
            ValueError(
                f"Invalid timestamp {raw!r}; use an ISO 8601 date and time, or declare how to read it with "
                "--timestamp-format or --epoch-unit"
            ),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock",
            details={"check": "format"},
            message="The source timestamp cannot be parsed without a declared reading.",
        ) from error
    return _to_utc(stamp, raw, zone)


def _timezone_undeclared(text):
    from ..contracts.entries import Clarification

    return Clarification(
        text,
        reason="TIMEZONE_UNDECLARED",
        why="Naive timestamps become instants only in a declared time zone.",
        target="--timezone",
        answer={"supply": "timezone", "value_type": "timezone"},
    )


def _to_utc(stamp, raw, zone):
    if stamp.tzinfo is None:
        if zone is None:
            raise _timezone_undeclared("Declare --timezone for naive timestamps")
        try:
            stamp = stamp.tz_localize(zone, ambiguous="raise", nonexistent="raise")
        except Exception as error:
            raise refusal(
                ValueError(f"Invalid, ambiguous or nonexistent local timestamp {raw!r}: {error}"),
                "LOCAL_TIME_INVALID",
                variant="resolve_local_time",
                details={"check": "interpretation", "timezone": zone.key},
                message="The local timestamp cannot be resolved in the declared zone.",
            ) from error
    return stamp.tz_convert("UTC").as_unit("ns").isoformat().removesuffix("+00:00") + "Z"


def composition_problem(error, check):
    error.composition_check = check
    return error


def composition_refusal(error, *, verifying):
    """A recorded replay is not an unbound declaration."""
    return refusal(
        error,
        "COMPOSITION_RECEIPT_INVALID" if verifying else "COMPOSITION_DECLARATION_INVALID",
        variant="restore" if verifying else "correct",
        details={"check": error.composition_check},
    )


def composition_clock(
    date_parts, zone_name, timestamp, timestamp_column, sample_id, source_entity, single_series, timestamp_rule
):
    """Shared option predicates, also applied to the original stored clock."""
    columns = []
    if (date_parts is None) == (timestamp_column is None):
        raise composition_problem(ValueError("Provide exactly one of --date-parts and --timestamp-column"), "clock")
    if timestamp_rule is not None and (timestamp_column is None or not formats.valid_rule(timestamp_rule)):
        raise composition_problem(
            ValueError("Declare one of --timestamp-format or --epoch-unit (s, ms, us, ns) with --timestamp-column"),
            "reading",
        )
    if date_parts is not None:
        columns = [c for c in date_parts if c]
        if (
            not 4 <= len(date_parts) <= len(DATE_PARTS)
            or not all(date_parts[:4])
            or len(set(columns)) != len(columns)
            or (len(date_parts) > 4 and not date_parts[-1])
        ):
            raise composition_problem(
                ValueError("Declare distinct year,month,day,hour[,minute[,second]] columns in that order"), "clock"
            )
        if not zone_name:
            raise _timezone_undeclared("Declare --timezone for naive date parts")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise composition_problem(ValueError("Choose a nonempty output timestamp column"), "output_name")
    if isinstance(zone_name, str) and len(zone_name.encode("utf-8")) > 255:
        raise composition_problem(ValueError(f"Unknown IANA timezone: {zone_name}"), "timezone")
    try:
        zone = ZoneInfo(zone_name) if zone_name else None
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise composition_problem(ValueError(f"Unknown IANA timezone: {zone_name}"), "timezone") from error
    except OSError as error:
        raise classified(error, "ENVIRONMENT")

    if sum((sample_id is not None, source_entity is not None, bool(single_series))) > 1:
        raise composition_problem(
            ValueError(
                "Composition needs one entity interpretation to keep observations on their timeline. "
                "Use only one of --sample-id, --source-entity or --single-series."
            ),
            "entity",
        )
    return columns, zone


def unique_source(path, seen):
    if path in seen:
        raise composition_problem(ValueError(f"Duplicate source CSV: {path}"), "duplicate_source")
    seen.add(path)


def validate_composition_options(
    sources, date_parts, zone_name, timestamp, timestamp_column, sample_id, source_entity, single_series, timestamp_rule
):
    """Invocation preflight only; do not treat an unsafe source as a duplicate."""
    composition_clock(
        date_parts, zone_name, timestamp, timestamp_column, sample_id, source_entity, single_series, timestamp_rule
    )
    seen = set()
    for source in sources:
        path = Path(source).absolute()
        if path.is_symlink() or not path.is_file():
            return  # The original source guard owns this failure.
        unique_source(path.resolve(), seen)


def _compose(
    sources,
    date_parts,
    zone_name,
    timestamp,
    emit,
    *,
    timestamp_column=None,
    sample_id=None,
    source_entity=None,
    single_series=False,
    timestamp_rule=None,
    value_readings_by_column=None,
    verifying=False,
):
    try:
        readings = {name: value_readings.validate(rule) for name, rule in (value_readings_by_column or {}).items()}
    except ValueError as error:
        if not verifying:
            raise
        # A reading an earlier version recorded can be malformed now; the result is evidence, so it is not edited.
        raise refusal(
            ValueError(f"The recorded value reading is malformed: {error}"),
            "COMPOSITION_RECEIPT_INVALID",
            variant="restore",
            details={"check": "reading"},
            message="The recorded value reading is malformed; compose again from the original sources.",
        ) from error
    try:
        columns, zone = composition_clock(
            date_parts, zone_name, timestamp, timestamp_column, sample_id, source_entity, single_series, timestamp_rule
        )
    except ValueError as error:
        if getattr(error, "composition_check", None):
            raise composition_refusal(error, verifying=verifying)
        raise
    bindings, header, seen = [], None, set()
    seen_times = set()
    total_rows = total_bytes = 0
    for source in sources:
        path = Path(source).absolute()
        if path.is_symlink() or not path.is_file():
            raise refusal(
                ValueError(f"Missing or unsafe source CSV: {path}"),
                "SOURCE_PATH_UNSAFE",
                variant="rerun",
                details={"path": path.name, "check": "file_kind"},
                message="The selected source is missing or unsafe.",
            )
        path = path.resolve()
        try:
            unique_source(path, seen)
        except ValueError as error:
            raise composition_refusal(error, verifying=verifying)

        total_bytes += path.stat().st_size
        enforce_limit(
            total_bytes, MAX_CSV_BYTES, "Combined composition input", "bytes", REDUCE_SOURCE, budget="csv_bytes"
        )
        digest = file_sha256(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            current = csv_header(reader)
            if header is None:
                header = current
                if timestamp in header and timestamp != timestamp_column:
                    raise refusal(
                        ValueError("Output timestamp column already exists. Choose a new name with --timestamp"),
                        "OUTPUT_ROLE_OCCUPIED",
                        variant="naming",
                        details={"column": timestamp, "role": "timestamp"},
                        message="The output time column collides with a source column.",
                    )
                if timestamp_column is None:
                    missing = [c for c in columns if c not in header]
                    if missing:
                        raise refusal(
                            ValueError(f"Missing date-part columns: {missing}"),
                            "SOURCE_COLUMNS_MISSING",
                            variant="select_columns",
                            details={
                                "check": "column_absent",
                                "columns": [str(name) for name in missing[:5]],
                                "columns_total": len(missing),
                            },
                            message="The declared date components are absent from the source.",
                        )
                    indices = [(part, header.index(col)) for part, col in zip(DATE_PARTS, date_parts) if col]
                    output_header = [*header, timestamp]
                else:
                    if timestamp_column not in header:
                        raise refusal(
                            ValueError(f"Set --timestamp-column to a source header; {timestamp_column!r} is missing"),
                            "SOURCE_COLUMNS_MISSING",
                            variant="select_columns",
                            details={"check": "column_absent", "columns": [timestamp_column], "columns_total": 1},
                            message="The declared timestamp column is absent.",
                        )
                    time_index = header.index(timestamp_column)
                    output_header = header.copy()
                    output_header[time_index] = timestamp
                if sample_id is not None and (sample_id not in header or sample_id == timestamp_column):
                    raise refusal(
                        ValueError("Set --sample-id to a source entity column distinct from the timestamp"),
                        "COLUMN_ROLES_INVALID",
                        variant="rerun",
                        details={"check": "sample_id", "column": sample_id},
                        message="The declared entity role is not a distinct source column.",
                    )
                entity_index = header.index(sample_id) if sample_id is not None else None
                if unknown := sorted(set(readings) - set(header)):
                    raise refusal(
                        ValueError(f"Value readings name columns that are not in the source header: {unknown}"),
                        "SOURCE_COLUMNS_MISSING",
                        variant="select_columns",
                        details={
                            "check": "column_absent",
                            "columns": [str(name) for name in unknown[:5]],
                            "columns_total": len(unknown),
                        },
                        message="The readings refer to absent source columns.",
                    )
                if reserved := sorted(set(readings) & {timestamp_column, sample_id, *(date_parts or ())} - {None}):
                    raise refusal(
                        ValueError(f"Value readings apply to measurements, not to clock or entity columns: {reserved}"),
                        "VALUE_READING_INVALID",
                        variant="recover",
                        details={"field": "role"},
                        message="A measurement reading refers to a clock or entity column.",
                    )
                read_at = {header.index(name): rule for name, rule in readings.items()}
                if source_entity is not None:
                    if not source_entity.strip() or source_entity in output_header:
                        raise refusal(
                            ValueError("Use --source-entity with a new nonempty column name to preserve source data"),
                            "OUTPUT_ROLE_OCCUPIED",
                            variant="naming",
                            details={"column": source_entity, "role": "source_entity"},
                            message="The source entity output name is empty or occupied.",
                        )
                    output_header.append(source_entity)
                emit(output_header)
            elif current != header:
                raise refusal(
                    ValueError(f"Composition inputs must have exactly the same ordered columns: {path}"),
                    "COMPOSITION_HEADERS_MISMATCH",
                    variant="rerun",
                    details={"path": path.name},
                    message="Composition inputs differ in ordered headers.",
                )
            start = total_rows
            for row in csv_records(reader, len(header)):
                total_rows += 1
                enforce_limit(
                    total_rows * len(output_header),
                    MAX_SOURCE_CELLS,
                    "Composition output",
                    "cells",
                    REDUCE_SOURCE,
                    budget="source_cells",
                )
                try:
                    for index, rule in read_at.items():
                        try:
                            row[index] = value_readings.apply(row[index], rule)
                        except ValueError as error:
                            contextual = ValueError(f"Column {header[index]!r}: {error}")
                            detail = from_error(error, "ai4ts-cli")
                            if detail.get("reason") == "MEASUREMENT_UNREADABLE":
                                detail["details"] = refusal_details(
                                    detail["reason"], {**detail.get("details", {}), "column": header[index]}
                                )
                            raise forward_failure(contextual, {"diagnostics": [detail]}) from error
                    if timestamp_column is None:
                        value = _utc_timestamp(((part, row[i]) for part, i in indices), zone)
                        row.append(value)
                    else:
                        value = _normalize_timestamp(row[time_index], zone, timestamp_rule)
                        row[time_index] = value
                    entity = row[entity_index] if entity_index is not None else None
                    if source_entity is not None:
                        entity = str(len(bindings) + 1)
                        row.append(entity)
                    if sample_id is not None or source_entity is not None or single_series:
                        if entity == "" and not verifying:
                            raise refusal(
                                ValueError("Entity value is empty. Restore it to keep the row on its source timeline"),
                                "ENTITY_VALUE_MISSING",
                                variant="recover",
                                details={"column": sample_id if sample_id else "entity"},
                                message="The source entity value is empty.",
                            )
                        key = (entity, value)
                        if key in seen_times:
                            raise refusal(
                                ValueError(
                                    f"Duplicate composition timestamp {value} in entity {entity!r}. "
                                    "A timeline needs one row per instant. Resolve the listed observations in the source."
                                ),
                                "SOURCE_TIMESTAMP_MISMATCH",
                                variant="choice",
                                details={"entity": str(entity), "timestamp": str(value)},
                                message="The composition contains a duplicate entity-time key.",
                            )
                        seen_times.add(key)
                except (ValueError, OverflowError) as error:
                    if hasattr(error, "questions"):
                        raise  # a question for the whole column, not a refusal of one row
                    contextual = ValueError(f"{path.name}, source row {total_rows - start - 1}: {error}")
                    detail = from_error(error, "ai4ts-cli")
                    if detail.get("reason") in {
                        "MEASUREMENT_UNREADABLE",
                        "TIMESTAMP_UNREADABLE",
                        "LOCAL_TIME_INVALID",
                        "ENTITY_VALUE_MISSING",
                    }:
                        detail.setdefault("details", {})["row"] = total_rows - start - 1
                    if detail.get("reason") in {"TIMESTAMP_UNREADABLE", "LOCAL_TIME_INVALID"} and timestamp_column:
                        detail["details"] = refusal_details(
                            detail["reason"], {**detail.get("details", {}), "column": timestamp_column}
                        )
                    raise forward_failure(contextual, {"diagnostics": [detail]}) from error
                emit(row)
        if total_rows == start:
            raise refusal(
                ValueError(f"CSV must contain data: {path}"),
                "CSV_ROWS_MISSING",
                variant="rerun",
                details={"path": path.name, "row_count": 0},
                message="A composition input has no observations.",
            )
        if file_sha256(path) != digest:
            raise refusal(
                ValueError(f"Source changed during composition: {path}"),
                "SOURCE_CHANGED",
                variant="during_read",
                message="The source changed before the local read completed.",
                details={"check": "during_read", "stage": "composition"},
            )
        bindings.append({"path": str(path), "sha256": digest, "rows": total_rows - start, "output_start": start})
    if not bindings:
        raise composition_refusal(
            composition_problem(ValueError("Provide at least one input CSV"), "source_count"), verifying=verifying
        )
    clock = (
        {"date_parts": list(date_parts)}
        if timestamp_column is None
        else {"timestamp_column": timestamp_column, "sample_id_col": sample_id}
    )
    if sample_id is not None:
        clock["sample_id_col"] = sample_id
    if source_entity is not None:
        clock.update(source_entity=source_entity, sample_id_col=source_entity)
    if single_series:
        clock["single_series"] = True
    if timestamp_rule is not None:
        clock["timestamp_rule"] = timestamp_rule
    if readings:
        clock["value_readings"] = readings
    return dict(
        schema=SCHEMA,
        status="success",
        sources=bindings,
        **clock,
        timezone=zone_name,
        timestamp_col=timestamp,
        rows=total_rows,
    )


def compose_sources(
    sources,
    date_parts=None,
    timezone=None,
    timestamp=None,
    output=None,
    *,
    timestamp_column=None,
    sample_id=None,
    source_entity=None,
    single_series=False,
    timestamp_rule=None,
    value_readings_by_column=None,
):
    """Write a new composition result with a compact, lossless row map and its recorded readings."""
    from ..temporal.artifacts import write_json

    if timestamp is None:
        timestamp = "timestamp" if timestamp_column is None else timestamp_column
    if output is None:
        raise composition_refusal(
            composition_problem(ValueError("Choose a composition --output directory"), "output"), verifying=False
        )
    root = Path(output).absolute()
    if root.exists() or root.is_symlink():
        raise refusal(
            FileExistsError(f"Choose a new composition output directory: {root}"),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            message="The requested output destination already exists.",
            details={"output_kind": "composition"},
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as scratch:
        data, manifest = Path(scratch) / "data.csv", Path(scratch) / "result.json"
        with data.open("x", encoding="utf-8", newline="") as stream:
            result = _compose(
                sources,
                date_parts,
                timezone,
                timestamp,
                csv.writer(stream).writerow,
                timestamp_column=timestamp_column,
                sample_id=sample_id,
                source_entity=source_entity,
                single_series=single_series,
                timestamp_rule=timestamp_rule,
                value_readings_by_column=value_readings_by_column,
            )
        enforce_limit(data.stat().st_size, MAX_CSV_BYTES, "Composed CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes")
        _refuse_non_finite(data, {timestamp, timestamp_column, sample_id, source_entity, *(date_parts or ())})
        result["derived_sha256"] = file_sha256(data)
        write_json(manifest, result)
        enforce_limit(
            manifest.stat().st_size,
            MAX_DECLARATION_BYTES,
            "Composition manifest",
            "bytes",
            "Use fewer input CSVs",
            budget="declaration_bytes",
        )
        root.mkdir()
        data.rename(root / data.name)
        manifest.rename(root / manifest.name)
    return _response(result, root)


def _refuse_non_finite(data, reserved):
    """Refuse a composed measurement column that holds infinity, as reshape and merge do, before it is published."""
    frame = pd.read_csv(data, dtype=str, keep_default_na=False, encoding="utf-8")
    if counts := value_readings.non_finite(frame, exclude=reserved - {None}):
        column, count = next(iter(counts.items()))
        raise refusal(
            ValueError(
                f"Column {column!r} holds {count} infinite measurement(s). If they mark missing observations, declare "
                f'--reading {column} \'{{"missing": ["inf", "-inf"]}}\' with each spelling the source uses; if '
                "they are errors, correct the source."
            ),
            "ARRAY_VALUES_INVALID",
            variant="non_finite",
            details={"check": "finite", "column": column, "count": count},
            message="A composed measurement column holds infinite values.",
        )


def _response(result, root):
    response = dict(**result, data=str(root / "data.csv"), result=str(root))
    if "timestamp_column" in result:
        args = ["ai4ts-cli", "data", "compose"]
        for source in result["sources"]:
            args.extend(("--input", source["path"]))
        args.extend(("--timestamp-column", result["timestamp_column"]))
        for option, field in (
            ("--timezone", "timezone"),
            ("--timestamp", "timestamp_col"),
            ("--source-entity" if result.get("source_entity") else "--sample-id", "sample_id_col"),
        ):
            if result[field] is not None:
                args.extend((option, result[field]))
        if result.get("single_series"):
            args.append("--single-series")
        response["command"] = join([*args, "--output", str(root), "--json"])
    return response


def verify_composition(root, data, saved):
    """Recompute the timestamp and row map against the original CSV files."""
    enforce_limit(
        data.stat().st_size, MAX_CSV_BYTES, "Composed CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes", bound=True
    )
    digest = file_sha256(data)
    if digest != saved["derived_sha256"]:
        raise refusal(
            ValueError("Composition output hash differs"),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="recover",
            message="The composition output differs from its recorded digest.",
            details={"path": "data.csv"},
        )
    with data.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)

        def require_row(expected):
            if next(reader, None) != expected:
                raise refusal(
                    ValueError("Composition output row or timestamp differs from source"),
                    "RESULT_BINDING_MISMATCH",
                    variant="bound",
                    message="The composition evidence differs from its bound rows.",
                    details={"field": "composition", "check": "rows"},
                )

        verified = _compose(
            [source["path"] for source in saved["sources"]],
            saved.get("date_parts"),
            saved["timezone"],
            saved["timestamp_col"],
            require_row,
            timestamp_column=saved.get("timestamp_column"),
            sample_id=None if saved.get("source_entity") else saved.get("sample_id_col"),
            source_entity=saved.get("source_entity"),
            single_series=saved.get("single_series", False),
            timestamp_rule=saved.get("timestamp_rule"),
            value_readings_by_column=saved.get("value_readings"),
            verifying=True,
        )
        if next(reader, None) is not None:
            raise refusal(
                ValueError("Composition output has extra rows"),
                "RESULT_BINDING_MISMATCH",
                variant="bound",
                message="The composition evidence differs from its bound rows.",
                details={"field": "composition", "check": "rows"},
            )
    verified["derived_sha256"] = digest
    if verified != saved or file_sha256(data) != digest:
        raise refusal(
            ValueError("Composition source identity or row mapping differs"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The composition evidence differs from its bound mapping.",
            details={"field": "composition", "check": "mapping"},
        )
    return _response(verified, root)
