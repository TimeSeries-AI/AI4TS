"""Row-preserving UTC timestamp composition and independent lineage verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import re
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ...derived_sources import refuse_saved_result
from ...refusals import classified, count, refusal, refusal_details, require_record, require_typed, text
from ...tsa_cli_core import from_error
from ..contracts.csv_records import csv_header, csv_records
from ..contracts.entries import forward_failure
from ..contracts.limits import MAX_CSV_BYTES, MAX_DECLARATION_BYTES, MAX_SOURCE_CELLS, REDUCE_SOURCE, enforce_limit
from ..temporal import formats
from . import values as value_readings
from .duplicates import check_policy, keep_row
from .ingestion_plans import DATE_PARTS
from .registry import file_sha256

SCHEMA = "timeseries-date-part-composition-v1"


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
        stamp = formats.instants(value, utc=False)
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
    date_parts,
    zone_name,
    timestamp,
    timestamp_column,
    sample_id,
    source_entity,
    single_series,
    timestamp_rule,
    rows_are_time=False,
):
    """Shared option predicates, also applied to the original stored clock.

    ROWS_ARE_TIME declares that the sources have no clock: their rows are in time order at a regular interval.
    """
    columns = []
    if sum((date_parts is not None, timestamp_column is not None, bool(rows_are_time))) != 1:
        raise composition_problem(
            ValueError("Provide exactly one of --date-parts, --timestamp-column and --rows-are-time"), "clock"
        )
    if rows_are_time:
        if zone_name is not None or timestamp is not None or timestamp_rule is not None:
            raise composition_problem(
                ValueError(
                    "--rows-are-time declares that there is no clock: omit --timezone, --timestamp, "
                    "--timestamp-format and --epoch-unit"
                ),
                "clock",
            )
        if sum((sample_id is not None, source_entity is not None, bool(single_series))) > 1:
            raise composition_problem(
                ValueError(
                    "Composition needs one entity interpretation to keep observations on their timeline. "
                    "Use only one of --sample-id, --source-entity or --single-series."
                ),
                "entity",
            )
        return columns, None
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


def composition_duplicates(policy, timeline, rows_are_time):
    """Refuse a duplicate policy that has no timeline to apply to: it would drop rows of series nobody named."""
    check_policy(policy)
    if policy != "error" and (rows_are_time or not timeline):
        raise composition_problem(
            ValueError(
                "--duplicate-policy keeps one row for each time of a series. "
                + (
                    "Remove it: rows declared to stand in for time have no times to repeat."
                    if rows_are_time
                    else "Say which series the rows belong to: --sample-id COLUMN, --source-entity COLUMN or "
                    "--single-series."
                )
            ),
            "duplicate_policy",
        )


def unique_source(path, seen):
    if path in seen:
        raise composition_problem(ValueError(f"Duplicate source CSV: {path}"), "duplicate_source")
    seen.add(path)


def validate_composition_options(
    sources,
    date_parts,
    zone_name,
    timestamp,
    timestamp_column,
    sample_id,
    source_entity,
    single_series,
    timestamp_rule,
    rows_are_time=False,
    duplicate_policy="error",
):
    """Invocation preflight only; do not treat an unsafe source as a duplicate."""
    composition_duplicates(duplicate_policy, sample_id or source_entity or single_series, rows_are_time)
    composition_clock(
        date_parts,
        zone_name,
        timestamp,
        timestamp_column,
        sample_id,
        source_entity,
        single_series,
        timestamp_rule,
        rows_are_time,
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
    rows_are_time=False,
    duplicate_policy="error",
    _times=None,
):
    """Read the sources and EMIT each output row. _TIMES, a dict, collects the source rows of each entity and time."""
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
            date_parts,
            zone_name,
            timestamp,
            timestamp_column,
            sample_id,
            source_entity,
            single_series,
            timestamp_rule,
            rows_are_time,
        )
        composition_duplicates(duplicate_policy, sample_id or source_entity or single_series, rows_are_time)
    except ValueError as error:
        if getattr(error, "composition_check", None):
            raise composition_refusal(error, verifying=verifying)
        raise
    discarded, dropped, first = [], frozenset(), None
    if duplicate_policy != "error":
        # The last row of a time is known only after every source is read, so the rows are chosen in a first pass.
        times = {}
        first = _compose(
            sources,
            date_parts,
            zone_name,
            timestamp,
            lambda row: None,
            timestamp_column=timestamp_column,
            sample_id=sample_id,
            source_entity=source_entity,
            single_series=single_series,
            timestamp_rule=timestamp_rule,
            value_readings_by_column=value_readings_by_column,
            verifying=verifying,
            _times=times,
        )
        discarded = [item for rows in times.values() for item in keep_row(rows, duplicate_policy)[1]]
        dropped = frozenset(item["row"] for item in discarded)
    bindings, header, seen = [], None, set()
    seen_times = set()
    written = 0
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
        if not verifying:  # a new composition reads original sources; a recorded one is replayed as it was made
            refuse_saved_result(path, "original_source")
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
                if timestamp is not None and timestamp in header and timestamp != timestamp_column:
                    raise refusal(
                        ValueError("Output timestamp column already exists. Choose a new name with --timestamp"),
                        "OUTPUT_ROLE_OCCUPIED",
                        variant="naming",
                        details={"column": timestamp, "role": "timestamp"},
                        message="The output time column collides with a source column.",
                    )
                if rows_are_time:
                    output_header = header.copy()  # positions are the time: no column is added or rewritten
                elif timestamp_column is None:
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
                        missing=[sample_id] if sample_id not in header else (),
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
            start, output_start = total_rows, written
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
                    if rows_are_time:
                        value = None
                    elif timestamp_column is None:
                        value = formats.date_parts_instant(((part, row[i]) for part, i in indices), zone)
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
                        if _times is not None:
                            _times.setdefault(key, []).append(total_rows - 1)
                        elif total_rows - 1 in dropped:
                            continue
                        elif not rows_are_time and key in seen_times:
                            raise refusal(
                                ValueError(
                                    f"Duplicate composition timestamp {value} in entity {entity!r}. "
                                    "A timeline needs one row per instant. Keep one with --duplicate-policy, or resolve "
                                    "the listed observations in the source."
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
                written += 1
        if total_rows == start:
            raise refusal(
                ValueError(f"CSV must contain data: {path}"),
                "CSV_ROWS_MISSING",
                variant="rerun",
                details={"path": path.name, "row_count": 0},
                message="A composition input has no observations.",
            )
        # The rows chosen in the first pass belong to the bytes it read.
        if file_sha256(path) != digest or (first and first["sources"][len(bindings)]["sha256"] != digest):
            raise refusal(
                ValueError(f"Source changed during composition: {path}"),
                "SOURCE_CHANGED",
                variant="during_read",
                message="The source changed before the local read completed.",
                details={"check": "during_read", "stage": "composition"},
            )
        bindings.append(
            {"path": str(path), "sha256": digest, "rows": written - output_start, "output_start": output_start}
        )
    if not bindings:
        raise composition_refusal(
            composition_problem(ValueError("Provide at least one input CSV"), "source_count"), verifying=verifying
        )
    clock = (
        {"rows_are_time": True}
        if rows_are_time
        else {"date_parts": list(date_parts)}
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
    if duplicate_policy != "error":
        clock.update(duplicate_policy=duplicate_policy, discarded=discarded)
    return dict(
        schema=SCHEMA,
        status="success",
        sources=bindings,
        **clock,
        timezone=zone_name,
        timestamp_col=timestamp,
        rows=written,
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
    rows_are_time=False,
    duplicate_policy="error",
):
    """Write a new composition result with a compact, lossless row map and its recorded readings.

    SOURCES are original sources: a saved result's data.csv is refused, since composing it as raw data would lose the
    lineage and readings it records. ROWS_ARE_TIME declares, instead of a clock, that rows are in time order at a
    regular interval: the result records it, and the readings of a source without a clock, once.
    DUPLICATE_POLICY keep-first or keep-last keeps one complete row for each time of an entity, in the order of SOURCES
    and then of their rows, and records every other one in ``discarded``, counted across the sources from 0. ``rows``
    and ``output_start`` then describe the rows that were kept.
    """
    from ..temporal.artifacts import write_json

    if timestamp is None and not rows_are_time:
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
                rows_are_time=rows_are_time,
                duplicate_policy=duplicate_policy,
            )
        enforce_limit(data.stat().st_size, MAX_CSV_BYTES, "Composed CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes")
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
        if policy := result.get("duplicate_policy"):
            args.extend(("--duplicate-policy", policy))
        response["command"] = join([*args, "--output", str(root), "--json"])
    return response


def verify_composition(root, data, saved):
    """Recompute the timestamp and row map against the original CSV files."""

    def bindings(value):
        return isinstance(value, list) and all(isinstance(item, dict) and text(item.get("path")) for item in value)

    def optional(check):
        return lambda value: value is None or check(value)

    require_record(
        saved,
        {
            "sources": bindings,
            # Rows declared to stand in for time leave no clock to name.
            "timestamp_col": (lambda value: value is None) if saved.get("rows_are_time") is True else text,
            "rows": count,
            "derived_sha256": text,
            "timezone": optional(text),
        },
    )
    # The optional clock fields as the writer records them; the replay validates a timestamp rule itself.
    for key, check in (
        ("date_parts", lambda v: isinstance(v, list) and all(text(item) for item in v)),
        ("timestamp_column", text),
        ("sample_id_col", text),
        ("source_entity", text),
        ("single_series", lambda v: v is True),
        ("value_readings", lambda v: isinstance(v, dict)),
        ("rows_are_time", lambda v: v is True),
        ("duplicate_policy", text),
        ("discarded", lambda v: isinstance(v, list)),
    ):
        if saved.get(key) is not None:
            require_record(saved, {key: check})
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
            rows_are_time=saved.get("rows_are_time", False),
            duplicate_policy=saved.get("duplicate_policy", "error"),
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
    require_typed(saved, verified, "result")
    return _response(verified, root)
