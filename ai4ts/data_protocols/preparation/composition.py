"""UTC timestamp composition that keeps every source row, and independent lineage verification."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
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
from ..metadata.semantic_identity import producer_provenance, require_version
from ..temporal import formats
from ..temporal.sources import _duration, iso
from . import values as value_readings
from .duplicates import check_policy, keep_row
from .ingestion_plans import DATE_PARTS
from .registry import file_sha256

SCHEMA = "timeseries-composition-v1"
VERSION = "composition/1"
REPEATED_HOURS = ("in-order",)
DAY = 24 * 60 * 60 * 10**9  # in nanoseconds, like the step of a grid
ID_READINGS = ("number", "text")


def _stamp(raw, rule=None):
    """One source time as it is written: naive, or with its offset."""
    if rule is not None:
        try:
            return formats.parse([raw], rule).iloc[0]
        except (ValueError, TypeError, OverflowError) as error:
            raise refusal(
                ValueError(f"Timestamp {raw!r} does not fit {formats.describe(rule)}"),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "format"},
                message="The timestamp does not fit the declared representation.",
            ) from error
    try:
        value = raw.strip()
        if not re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ]|$)", value):
            raise ValueError
        return formats.instants(value, utc=False)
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


def _normalize_timestamp(raw, zone, rule=None):
    """The one UTC instant of a source time."""
    return _one(_to_utc(_stamp(raw, rule), raw, zone), raw, zone)


def _one(instants, raw, zone):
    if len(instants) > 1:
        raise refusal(
            ValueError(f"Ambiguous local time {raw!r}: the clock repeats this hour in {zone.key}"),
            "LOCAL_TIME_INVALID",
            variant="resolve_local_time",
            details={"check": "fold", "timezone": zone.key},
            message="The local timestamp is ambiguous.",
        )
    return instants[0]


def _repeated_hour_undeclared(raw, zone, column):
    from ..contracts.entries import Clarification, option

    return Clarification(
        f"The clock repeats the hour of {raw} in {zone.key}; declare which pass each row belongs to",
        reason="REPEATED_HOUR_UNDECLARED",
        why="A row placed in the wrong pass is one hour from its actual instant.",
        target="--repeated-hour",
        details={"time": raw, "timezone": zone.key, **({"column": column} if column else {})},
        choices=[
            option(
                "in-order",
                label="the rows of each series are in time order, also from one file to the next, so the second pass "
                "starts where the clock goes back",
                set={"repeated_hour": "in-order"},
            )
        ],
    )


class _Passes:
    """Which pass of a repeated hour each row belongs to, when the rows of its series are in time order.

    A time belongs to the first pass until the clock of its series goes back, then to the second. The clocks go on
    from one source to the next, because a file can end within that hour.
    """

    def __init__(self, counts):
        self.counts, self.clocks = counts, {}

    def choose(self, entity, instants):
        before, waiting = self.clocks.get(entity, (None, 0))
        chosen = instants[0]
        if len(instants) == 1:
            self.counts["assumed_first"] += waiting  # the clock of this series never went back in that hour
            waiting = 0
        elif before is None or before[1] < chosen[1]:
            if waiting and chosen[1] - before[1] >= instants[1][1] - chosen[1]:
                self.counts["assumed_first"] += waiting
                waiting = 0
            self.counts["first"] += 1
            waiting += 1
        elif before[1] < instants[1][1]:
            chosen, waiting = instants[1], 0
            self.counts["second"] += 1
        else:
            raise refusal(
                ValueError(
                    f"The time {chosen[0]} or {instants[1][0]} of entity {entity!r} follows {before[0]}: these rows are "
                    "not in time order, so --repeated-hour in-order cannot tell the two passes of this hour apart"
                ),
                "LOCAL_TIME_INVALID",
                variant="repeated_hour_order",
                details={"check": "repeated_hour_order"},
                message="Rows in a repeated hour are not in time order.",
            )
        self.clocks[entity] = (chosen, waiting)
        return chosen

    def close(self):
        self.counts["assumed_first"] += sum(waiting for _, waiting in self.clocks.values())


def _number_id(value):
    """A numeric identifier without the zeros that only its spelling adds: 0049 and 49.0 are 49. Others stay as they are."""
    found = re.fullmatch(r"0*([0-9]+)(?:\.0+)?", value.strip())
    return found[1] if found else value


def _spelling_undeclared(column, groups):
    from ..contracts.entries import Clarification, option

    shown = ["/".join(sorted(group)) for group in groups[:8]]
    return Clarification(
        f"Some identifiers in {column} are one number in several spellings ({', '.join(shown)}); "
        "declare whether they are one series",
        reason="ENTITY_SPELLING_UNDECLARED",
        why="One series read as two loses part of its history in each; two series read as one mix their values.",
        target="--sample-id-reading",
        details={"column": column, "spellings": shown, "spellings_total": len(groups)},
        choices=[
            option(
                "number",
                label="one series for each number, written without the extra zeros",
                set={"sample_id_reading": "number"},
            ),
            option("text", label="a series for each spelling", set={"sample_id_reading": "text"}),
        ],
    )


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
    """The UTC instants, as text, that a source time can be: two, the first pass first, in an hour the clock repeats.

    A date without a time of day needs no zone: it is a calendar day, written as midnight UTC.
    """
    if stamp.tzinfo is None:
        if zone is None and stamp == stamp.normalize():
            stamps = [stamp.tz_localize("UTC")]
        elif zone is None:
            raise _timezone_undeclared("Declare --timezone for naive timestamps")
        else:
            stamps = _localized(stamp, raw, zone)
    else:
        stamps = [stamp]
    return [at.tz_convert("UTC").as_unit("ns").isoformat().removesuffix("+00:00") + "Z" for at in stamps]


def _localized(stamp, raw, zone):
    try:
        return [stamp.tz_localize(zone, ambiguous="raise", nonexistent="raise")]
    except Exception as error:  # noqa: BLE001 - each pandas version raises its own time zone errors
        try:
            return [stamp.tz_localize(zone, ambiguous=first, nonexistent="raise") for first in (True, False)]
        except Exception:  # noqa: BLE001 - the hour is skipped, not repeated
            raise refusal(
                ValueError(f"Invalid or nonexistent local timestamp {raw!r}: {error}"),
                "LOCAL_TIME_INVALID",
                variant="skipped_hour",
                details={"check": "gap", "timezone": zone.key},
                message="The local timestamp cannot be resolved in the declared zone.",
            ) from error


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
    time_column=None,
):
    """Shared option predicates, also applied to the original stored clock.

    ROWS_ARE_TIME declares that the sources have no clock: their rows are in time order at a regular interval.
    """
    columns = []
    if sum((date_parts is not None, timestamp_column is not None, bool(rows_are_time))) != 1:
        raise composition_problem(
            ValueError("Provide exactly one of --date-parts, --timestamp-column and --rows-are-time"), "clock"
        )
    if time_column is not None and (timestamp_column is None or time_column in (timestamp_column, sample_id)):
        raise composition_problem(
            ValueError("Use --time-column for the time of day that belongs to the dates in --timestamp-column"), "clock"
        )
    if rows_are_time:
        if zone_name is not None or timestamp is not None or timestamp_rule is not None:
            raise composition_problem(
                ValueError(
                    "--rows-are-time declares that there is no clock: omit --timezone, --output-timestamp, "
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
            not 3 <= len(date_parts) <= len(DATE_PARTS)
            or not all(date_parts[:4])
            or len(set(columns)) != len(columns)
            or (len(date_parts) > 4 and not date_parts[-1])
        ):
            raise composition_problem(
                ValueError("Declare distinct year,month,day[,hour[,minute[,second]]] columns in that order"), "clock"
            )
        if not zone_name and len(date_parts) > 3:  # without an hour, each date is a calendar day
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


def composition_series(
    duplicate_policy, repeated_hour, frequency, sample_id_reading, timeline, sample_id, rows_are_time
):
    """Refuse an option about the times or names of series when no such series is declared."""
    check_policy(duplicate_policy)
    if repeated_hour not in (None, *REPEATED_HOURS):
        raise composition_problem(ValueError("Use --repeated-hour in-order"), "repeated_hour")
    if sample_id_reading not in (None, *ID_READINGS) or (sample_id_reading and sample_id is None):
        raise composition_problem(
            ValueError("Use --sample-id-reading number or text together with --sample-id COLUMN"), "sample_id_reading"
        )
    for declared, option, check in (
        (
            duplicate_policy != "error",
            "--duplicate-policy keeps one row for each time of a series.",
            "duplicate_policy",
        ),
        (repeated_hour is not None, "--repeated-hour follows the clock of each series.", "repeated_hour"),
        (frequency is not None, "--frequency adds the absent times of each series.", "frequency"),
    ):
        if declared and (rows_are_time or not timeline):
            raise composition_problem(
                ValueError(
                    f"{option} "
                    + (
                        "Remove it: rows declared to stand in for time have no times."
                        if rows_are_time
                        else "Say which series the rows belong to: --sample-id COLUMN, --source-entity COLUMN or "
                        "--single-series."
                    )
                ),
                check,
            )
    return None if frequency is None else _duration(frequency)


def _renames(rename):
    """RENAME, a mapping of OLD to NEW header names, checked."""
    rename = dict(rename or {})
    if not all(text(name) and name.strip() for pair in rename.items() for name in pair) or set(rename) & set(
        rename.values()
    ):
        raise composition_problem(
            ValueError("Give each --rename a header name and the different name to read it under"), "rename"
        )
    return rename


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
    repeated_hour=None,
    frequency=None,
    sample_id_reading=None,
    rename=None,
    time_column=None,
):
    """Invocation preflight only; do not treat an unsafe source as a duplicate."""
    timeline = sample_id or source_entity or single_series
    composition_series(
        duplicate_policy, repeated_hour, frequency, sample_id_reading, timeline, sample_id, rows_are_time
    )
    _renames(rename)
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
        time_column,
    )
    seen = set()
    for source in sources:
        path = Path(source).absolute()
        if path.is_symlink() or not path.is_file():
            return  # The original source guard owns this failure.
        unique_source(path.resolve(), seen)


def _unread_hours(header, row, time_column):
    """The likely cause of a repeated time: the time of day is in a column of its own."""
    hours = [name for name, cell in zip(header, row) if formats.time_of_day([cell])]
    if time_column is not None or not hours:
        return ""
    return f"If {hours[0]!r} holds the time of day, read it too with --time-column {hours[0]}. "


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
    repeated_hour=None,
    frequency=None,
    sample_id_reading=None,
    rename=None,
    time_column=None,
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
            time_column,
        )
        timeline = sample_id or source_entity or single_series
        step = composition_series(
            duplicate_policy, repeated_hour, frequency, sample_id_reading, timeline, sample_id, rows_are_time
        )
        rename = _renames(rename)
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
            time_column=time_column,
            sample_id=sample_id,
            source_entity=source_entity,
            single_series=single_series,
            timestamp_rule=timestamp_rule,
            value_readings_by_column=value_readings_by_column,
            verifying=verifying,
            repeated_hour=repeated_hour,
            sample_id_reading=sample_id_reading,
            rename=rename,
            _times=times,
        )
        discarded = [item for rows in times.values() for item in keep_row(rows, duplicate_policy)[1]]
        dropped = frozenset(item["row"] for item in discarded)
    bindings, header, seen = [], None, set()
    seen_times = set()
    instants = {}  # each distinct source time is read once: series usually share their times
    offsets = set()  # without a declared zone: whether the times carry their offsets or are calendar days
    passes = {"first": 0, "second": 0, "assumed_first": 0}
    clocks = _Passes(passes)
    identifiers, last, unread = {}, {}, set(rename)
    written = added = 0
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
            unread.difference_update(current)
            current = [rename.get(name, name) for name in current]
            if len(set(current)) != len(current):
                raise refusal(
                    ValueError(f"--rename gives two columns of {path} the same name"),
                    "OUTPUT_ROLE_OCCUPIED",
                    variant="naming",
                    details={"column": next(n for n in current if current.count(n) > 1), "role": "rename"},
                    message="A renamed column collides with another source column.",
                )
            order = None
            if header is None:
                header = current
                if timestamp is not None and timestamp in header and timestamp != timestamp_column:
                    raise refusal(
                        ValueError("Output timestamp column already exists. Choose a new name with --output-timestamp"),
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
                    for option, name in (("--timestamp-column", timestamp_column), ("--time-column", time_column)):
                        if name is not None and name not in header:
                            raise refusal(
                                ValueError(f"Set {option} to a source header; {name!r} is missing"),
                                "SOURCE_COLUMNS_MISSING",
                                variant="select_columns",
                                details={"check": "column_absent", "columns": [name], "columns_total": 1},
                                message="The declared timestamp column is absent.",
                            )
                    time_index = header.index(timestamp_column)
                    hour_index = None if time_column is None else header.index(time_column)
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
                if reserved := sorted(
                    set(readings) & {timestamp_column, time_column, sample_id, *(date_parts or ())} - {None}
                ):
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
                empty = [""] * len(output_header)
                time_at = None if rows_are_time else output_header.index(timestamp)
                entity_at = entity_index if source_entity is None else len(output_header) - 1
            elif set(current) != set(header):
                other = [name for name in current if name not in header]
                absent = [name for name in header if name not in current]
                raise refusal(
                    ValueError(
                        f"Composition inputs must have the same columns; only {path} has {other}, and it lacks {absent}"
                    ),
                    "COMPOSITION_HEADERS_MISMATCH",
                    variant="rename" if other and absent else "separate",
                    details={
                        "path": path.name,
                        "columns": other[:5],
                        "columns_total": len(other),
                        "expected_columns": absent[:5],
                        "expected_columns_total": len(absent),
                    },
                    message="Composition inputs differ in their columns.",
                )
            elif current != header:
                order = [current.index(name) for name in header]  # one name is one column, wherever the file puts it
            start, output_start = total_rows, written
            for row in csv_records(reader, len(header)):
                total_rows += 1
                if order:
                    row = [row[index] for index in order]
                enforce_limit(
                    (total_rows + added) * len(output_header),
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
                    entity = str(len(bindings) + 1) if source_entity is not None else None
                    if entity_index is not None:
                        entity = row[entity_index]
                        if entity not in identifiers:
                            identifiers[entity] = _number_id(entity)
                        if sample_id_reading == "number":
                            entity = row[entity_index] = identifiers[entity]
                    value = at = None
                    if not rows_are_time:
                        parted = timestamp_column is None
                        raw = tuple(row[index] for _, index in indices) if parted else row[time_index]
                        if time_column is not None:
                            if not row[hour_index].strip():  # the date alone would read as midnight
                                raise refusal(
                                    ValueError(f"The time of day in {time_column!r} is empty"),
                                    "TIMESTAMP_UNREADABLE",
                                    variant="repair_clock",
                                    details={"check": "format"},
                                    message="The timestamp does not fit the declared representation.",
                                )
                            raw = f"{raw.strip()} {row[hour_index].strip()}"
                        if raw not in instants:
                            if parted:
                                read = formats.date_parts_instants(zip((part for part, _ in indices), raw), zone)
                            else:
                                stamp = _stamp(raw, timestamp_rule)
                                read = _to_utc(stamp, raw, zone)
                                if zone is None:
                                    offsets.add(stamp.tzinfo is not None)
                                if len(offsets) > 1:
                                    raise refusal(
                                        ValueError("Mixed timezone-aware and naive timestamps are unsupported"),
                                        "LOCAL_TIME_INVALID",
                                        variant="resolve_local_time",
                                        details={"check": "mixed_awareness"},
                                        message="The source mixes offset-aware and naive timestamps.",
                                    )
                            if len(read) > 1 and repeated_hour is None:
                                shown = "-".join(raw) if parted else raw
                                if verifying:
                                    _one(read, shown, zone)
                                raise _repeated_hour_undeclared(shown, zone, timestamp_column)
                            timed = repeated_hour or step
                            instants[raw] = [(item, formats.instant(item).value if timed else None) for item in read]
                        found = instants[raw]
                        value, at = clocks.choose(entity, found) if repeated_hour else found[0]
                        if parted:
                            row.append(value)
                        else:
                            row[time_index] = value
                    if source_entity is not None:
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
                                    + _unread_hours(header, row, time_column)
                                    + "A timeline needs one row per instant. Keep one with --duplicate-policy, or resolve "
                                    "the listed observations in the source."
                                ),
                                "SOURCE_TIMESTAMP_MISMATCH",
                                variant="choice",
                                details={"entity": str(entity), "timestamp": str(value)},
                                message="The composition contains a duplicate entity-time key.",
                            )
                        seen_times.add(key)
                    if step and _times is None:
                        before = last.get(entity, at - step)
                        last[entity] = at
                        if at <= before or (at - before) % step:
                            raise refusal(
                                ValueError(
                                    f"The time {value} of entity {entity!r} "
                                    + (
                                        f"is before {iso(before)}, an earlier row"
                                        if at <= before
                                        else f"is not a whole number of steps of {frequency} after {iso(before)}"
                                    )
                                ),
                                "CLOCK_CADENCE_MISMATCH",
                                variant="compose_order" if at <= before else "compose_step",
                                details={
                                    "check": "order" if at <= before else "off_grid",
                                    "entity": str(entity),
                                    "expected_frequency": str(frequency),
                                },
                                message="The times of a series do not follow the declared step.",
                            )
                        absent = (at - before) // step - 1
                        added += absent
                        enforce_limit(
                            (total_rows + added) * len(output_header),
                            MAX_SOURCE_CELLS,
                            "Composition output",
                            "cells",
                            REDUCE_SOURCE,
                            budget="source_cells",
                        )
                        for number in range(1, absent + 1):
                            blank = empty.copy()
                            blank[time_at] = iso(before + number * step)
                            if entity_at is not None:
                                blank[entity_at] = entity
                            emit(blank)
                        written += absent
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
    clocks.close()
    if unread:
        raise refusal(
            ValueError(f"--rename names columns that no input has: {sorted(unread)}"),
            "SOURCE_COLUMNS_MISSING",
            variant="select_columns",
            details={"check": "column_absent", "columns": sorted(unread)[:5], "columns_total": len(unread)},
            message="The declared column names to replace are absent from every source.",
        )
    if sample_id is not None and sample_id_reading is None and not verifying:
        spelled = {}
        for name, number in identifiers.items():
            spelled.setdefault(number, []).append(name)
        if groups := [names for names in spelled.values() if len(names) > 1]:
            raise _spelling_undeclared(sample_id, groups)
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
    if time_column is not None:
        clock["time_column"] = time_column
    if timestamp_rule is not None:
        clock["timestamp_rule"] = timestamp_rule
    # A grid that does not go by whole days gives a time of day to a row that it adds.
    if not (added and step % DAY) and (offsets == {False} or (date_parts is not None and zone is None)):
        clock["calendar_days"] = True
    if readings:
        clock["value_readings"] = readings
    if duplicate_policy != "error":
        clock.update(duplicate_policy=duplicate_policy, discarded=discarded)
    if repeated_hour is not None:
        clock.update(repeated_hour=repeated_hour, repeated_hour_rows=passes)
    if step:
        clock.update(frequency=frequency, grid_added_rows=added)
    if sample_id_reading is not None:
        clock["sample_id_reading"] = sample_id_reading
    if rename:
        clock["renamed"] = rename
    return dict(
        schema=SCHEMA,
        status="success",
        sources=bindings,
        **clock,
        timezone=zone_name,
        output_timestamp=timestamp,
        rows=written,
    )


def compose_sources(
    sources,
    date_parts=None,
    timezone=None,
    output_timestamp=None,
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
    repeated_hour=None,
    frequency=None,
    sample_id_reading=None,
    rename=None,
    time_column=None,
):
    """Write a new composition result with a compact, lossless row map and its recorded readings.

    SOURCES are original sources: a saved result's data.csv is refused, since composing it as raw data would lose the
    lineage and readings it records. ROWS_ARE_TIME declares, instead of a clock, that rows are in time order at a
    regular interval: the result records it, and the readings of a source without a clock, once.
    DUPLICATE_POLICY keep-first or keep-last keeps one complete row for each time of an entity, in the order of SOURCES
    and then of their rows, and records every other one in ``discarded``, counted across the sources from 0. ``rows``
    and ``output_start`` then describe the rows that were kept.
    REPEATED_HOUR in-order declares that the rows of each entity are in time order, also from one source to the next,
    which tells the two passes of an hour that the clock repeats apart; ``repeated_hour_rows`` counts them, and as
    ``assumed_first`` those read as the first pass although the clock of their entity never went back. FREQUENCY, such as 1h, adds a row with
    empty cells for each time that an entity's rows skip at that step, and counts them in ``grid_added_rows``.
    TIME_COLUMN holds the time of day when TIMESTAMP_COLUMN holds only the date: both are read as one text, the date, a
    space and the time, which TIMESTAMP_RULE then describes.
    SAMPLE_ID_READING number reads 0049, 49 and 49.0 as one entity, and text as three. RENAME maps a header name to the
    name it is read under, which every other argument then uses; sources may order the same columns differently.
    """
    from ..temporal.artifacts import write_json

    if output_timestamp is None and not rows_are_time:
        output_timestamp = "timestamp" if timestamp_column is None else timestamp_column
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
                output_timestamp,
                csv.writer(stream).writerow,
                timestamp_column=timestamp_column,
                sample_id=sample_id,
                source_entity=source_entity,
                single_series=single_series,
                timestamp_rule=timestamp_rule,
                value_readings_by_column=value_readings_by_column,
                rows_are_time=rows_are_time,
                duplicate_policy=duplicate_policy,
                repeated_hour=repeated_hour,
                frequency=frequency,
                sample_id_reading=sample_id_reading,
                rename=rename,
                time_column=time_column,
            )
        enforce_limit(data.stat().st_size, MAX_CSV_BYTES, "Composed CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes")
        result.update(semantic_version=VERSION, producer=producer_provenance())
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
        if rule := result.get("timestamp_rule"):
            if "format" in rule:
                args.extend(("--timestamp-format", rule["format"]))
            else:
                args.extend(("--epoch-unit", rule["epoch_unit"]))
        for column, reading in result.get("value_readings", {}).items():
            args.extend(("--reading", column, json.dumps(reading)))
        if "time_column" in result:
            args.extend(("--time-column", result["time_column"]))
        for option, field in (
            ("--timezone", "timezone"),
            ("--output-timestamp", "output_timestamp"),
            ("--source-entity" if result.get("source_entity") else "--sample-id", "sample_id_col"),
        ):
            if result[field] is not None:
                args.extend((option, result[field]))
        if result.get("single_series"):
            args.append("--single-series")
        if policy := result.get("duplicate_policy"):
            args.extend(("--duplicate-policy", policy))
        for option, field in (
            ("--repeated-hour", "repeated_hour"),
            ("--frequency", "frequency"),
            ("--sample-id-reading", "sample_id_reading"),
        ):
            if field in result:
                args.extend((option, result[field]))
        for old, new in result.get("renamed", {}).items():
            args.extend(("--rename", old, new))
        response["command"] = join([*args, "--output", str(root), "--json"])
    return response


def verify_composition(root, data, saved):
    """Recompute the timestamp and row map against the original CSV files."""

    require_version(saved, (VERSION,), "Restore the original composition.")

    def bindings(value):
        return isinstance(value, list) and all(isinstance(item, dict) and text(item.get("path")) for item in value)

    def optional(check):
        return lambda value: value is None or check(value)

    require_record(
        saved,
        {
            "sources": bindings,
            # Rows declared to stand in for time leave no clock to name.
            "output_timestamp": (lambda value: value is None) if saved.get("rows_are_time") is True else text,
            "rows": count,
            "derived_sha256": text,
            "timezone": optional(text),
        },
    )
    # The optional clock fields as the writer records them; the replay validates a timestamp rule itself.
    for key, check in (
        ("date_parts", lambda v: isinstance(v, list) and all(text(item) for item in v)),
        ("timestamp_column", text),
        ("time_column", text),
        ("sample_id_col", text),
        ("source_entity", text),
        ("single_series", lambda v: v is True),
        ("value_readings", lambda v: isinstance(v, dict)),
        ("rows_are_time", lambda v: v is True),
        ("calendar_days", lambda v: v is True),
        ("duplicate_policy", text),
        ("discarded", lambda v: isinstance(v, list)),
        ("repeated_hour", text),
        ("frequency", text),
        ("sample_id_reading", text),
        ("renamed", lambda v: isinstance(v, dict)),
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
            saved["output_timestamp"],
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
            repeated_hour=saved.get("repeated_hour"),
            frequency=saved.get("frequency"),
            sample_id_reading=saved.get("sample_id_reading"),
            rename=saved.get("renamed"),
            time_column=saved.get("time_column"),
        )
        if next(reader, None) is not None:
            raise refusal(
                ValueError("Composition output has extra rows"),
                "RESULT_BINDING_MISMATCH",
                variant="bound",
                message="The composition evidence differs from its bound rows.",
                details={"field": "composition", "check": "rows"},
            )
    verified.update(semantic_version=VERSION, producer=saved["producer"], derived_sha256=digest)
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
