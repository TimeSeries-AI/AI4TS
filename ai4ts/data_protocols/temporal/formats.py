"""Read a timestamp column by one recorded rule, and infer candidate rules from its values."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import re
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]|$)")
EPOCH_UNITS = ("s", "ms", "us", "ns")
COMPOSE = "ai4ts-cli data compose"
# Epoch candidates must land in this window in exactly one unit; the units' windows do not overlap.
_WINDOW = (pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2100-01-01", tz="UTC"))
_DATES = [
    *(f"%Y{sep}%m{sep}%d" for sep in "/."),
    *(f"%d{sep}%m{sep}%Y" for sep in "/.-"),
    *(f"%m{sep}%d{sep}%Y" for sep in "/.-"),
    *("%d-%b-%Y", "%d %b %Y", "%b %d %Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y"),
]
_TIMES = ("", " %H:%M", " %H:%M:%S", "T%H:%M:%S")
FORMATS = [date + time for date, time in product(_DATES, _TIMES)]
INTEGER = re.compile(r"[+-]?[0-9]+")
COMPACT = {"%Y%m%d%H%M%S": 14, "%Y%m%d%H%M": 12, "%Y%m%d": 8}  # digits each compact format needs


# A time of day in a column of its own, beside a column of dates.
_HOURS = {
    fmt: re.compile(rf"(?:[01]?\d|2[0-3]):[0-5]\d{tail}") for fmt, tail in (("%H:%M", ""), ("%H:%M:%S", r":[0-5]\d"))
}


# Every parse of time text happens in this module, for user cells and for instants AI4TS itself wrote (A3). A guard
# test forbids pandas and standard-library time parsing anywhere else in the package.
EPOCH = pd.Timestamp("1970-01-01T00:00:00Z")
_PANDAS_2 = pd.__version__.startswith("2.")


def instants(values, *, utc=True, coerce=False):
    """ISO 8601 VALUES as instants: a Series, or one Timestamp for a scalar; in UTC when UTC is set.

    COERCE gives NaT for a value that does not parse, for diagnostics that report such rows; otherwise it raises.
    """
    options = {"format": "ISO8601", "utc": utc, "errors": "coerce" if coerce else "raise"}
    if utc and _PANDAS_2 and isinstance(values, pd.Series) and not pd.api.types.is_datetime64_any_dtype(values):
        offset = aware(values).to_numpy()
        if offset.any() and not offset.all():
            # pandas 2 gives a value without an offset the offset of the first value. Read apart, it is UTC.
            order = np.argsort(np.concatenate([np.flatnonzero(offset), np.flatnonzero(~offset)]))
            return pd.concat([pd.to_datetime(values[mask], **options) for mask in (offset, ~offset)]).iloc[order]
    return pd.to_datetime(values, **options)


def instant(value, *, utc=False):
    """One timestamp, such as a declared origin, a recorded label or a cell already checked to be ISO-shaped.

    It keeps its offset, or its naivety; with UTC set, a naive value is UTC and an aware one is converted.
    """
    stamp = pd.Timestamp(value)
    if not utc or pd.isna(stamp):
        return stamp
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def nanos(values):
    """ISO 8601 VALUES as UTC nanoseconds since the epoch; a missing value is NaT's integer."""
    return pd.DatetimeIndex(instants(values)).as_unit("ns").asi8


def from_nanos(value):
    """The UTC instant VALUE nanoseconds after the epoch."""
    return pd.Timestamp(value, unit="ns", tz="UTC")


def time_index(values, *, unit=None):
    """Instants already read, such as a strict column, as an index; in UNIT, such as "ns", when the caller needs one.

    The native resolution keeps dates outside the nanosecond range readable.
    """
    index = pd.DatetimeIndex(values)
    return index.as_unit(unit) if unit else index


def _fits(values, fmt):
    return pd.to_datetime(values, format=fmt, errors="coerce", utc=True).notna().all()


def _epoch_units(values):
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.isna().any() or not (numbers == numbers.round()).all():
        return []
    low, high = (stamp.value for stamp in _WINDOW)
    scale = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}
    first, last = float(numbers.min()), float(numbers.max())  # float: ms * 1e9 overflows int64 silently
    return [unit for unit in EPOCH_UNITS if low <= first * scale[unit] and last * scale[unit] < high]


def candidate_rules(raw):
    """Rules every non-empty value fits: ISO, explicit formats, or Unix epoch units. Ambiguity returns several."""
    values = raw[raw.ne("")].astype(str).str.strip()
    if values.empty:
        return []
    if values.str.match(ISO).all() and _fits(values, "ISO8601"):
        return [{"format": "ISO8601"}]
    if values.str.fullmatch(r"\d+").all():
        rules = [
            {"format": fmt}
            for fmt, digits in COMPACT.items()
            if values.str.len().eq(digits).all() and _fits(values, fmt)
        ]
        return rules + [{"epoch_unit": unit} for unit in _epoch_units(values)]
    return [{"format": fmt} for fmt in FORMATS if _fits(values, fmt)]


def time_of_day(values):
    """The format of the times of day in VALUES, such as 14:00, or None when they are something else."""
    texts = pd.Series(values, dtype=str)
    first = str(texts.iloc[0]).strip() if len(texts) else ""  # most columns end here, without reading every value
    return next(
        (
            fmt
            for fmt, shape in _HOURS.items()
            if shape.fullmatch(first) and texts.str.strip().str.fullmatch(shape).all()
        ),
        None,
    )


def joined_clock(dates, times):
    """DATES and TIMES of the same rows as the text of one clock, as compose reads --time-column."""
    return pd.Series(dates, dtype=str).str.strip() + " " + pd.Series(times, dtype=str).str.strip()


def split_clock(raw, entity=None):
    """(date column, time column, rules of the joined text) of a clock that RAW keeps in two columns, else None.

    Only when a date, within ENTITY where that is known, comes with several times: otherwise each date is one time.
    """
    hours = {name: fmt for name in raw if (fmt := time_of_day(raw[name]))}
    if len(hours) != 1:
        return None
    (hour, fmt), found = next(iter(hours.items())), []
    for name in raw:
        values = raw[name].str.strip()
        if name == hour or not values.str.contains(r"\d").all():
            continue
        if calendar_days(values):
            tails = values.str[10:].unique()  # a spreadsheet may write each date with midnight
            rules = [{"format": "%Y-%m-%d" + tails[0]}] if len(tails) == 1 else []
        else:
            rules = [rule for rule in candidate_rules(values) if "%H" not in rule.get("format", "%H")]
        if rules:
            found.append((name, hour, [{"format": f"{rule['format']} {fmt}"} for rule in rules]))
    if len(found) != 1:
        return None
    keys = [found[0][0], *([entity] if entity in raw else [])]
    return found[0] if raw.groupby(keys)[hour].nunique().max() > 1 else None


def valid_rule(rule):
    """A clock reading is exactly one nonempty strftime format or one epoch unit."""
    if not isinstance(rule, dict) or len(rule) != 1:
        return False
    if "format" in rule:
        return isinstance(rule["format"], str) and bool(rule["format"].strip())
    return isinstance(rule.get("epoch_unit"), str) and rule["epoch_unit"] in EPOCH_UNITS


def describe(rule):
    return f"--epoch-unit {rule['epoch_unit']}" if "epoch_unit" in rule else f"--timestamp-format '{rule['format']}'"


def parse(raw, rule):
    """Parse every value with one rule. A value that does not fit raises instead of being guessed."""
    values = pd.Series(raw, dtype=str).str.strip()
    if "epoch_unit" in rule:
        numbers = pd.to_numeric(values, errors="raise")
        if not (numbers == numbers.round()).all():
            raise refusal(
                ValueError(f"Unix timestamps in {rule['epoch_unit']} must be whole numbers."),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "epoch"},
                message="The declared epoch reading requires whole numbers.",
            )
        return pd.to_datetime(numbers.astype("int64"), unit=rule["epoch_unit"], utc=True)
    fmt = rule.get("format", "ISO8601")
    if fmt == "ISO8601" and not values.str.match(ISO).all():
        raise refusal(
            ValueError("Timestamps are not ISO 8601 dates and times."),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock",
            details={"check": "format"},
            message="The source timestamps do not match ISO 8601.",
        )
    return pd.to_datetime(values, format=fmt, errors="raise")


# The fix of a clock refusal names the command whose declarations read the clock: compose, reshape plan, or a
# merge source's entry in --sources.
CLOCK_REPAIR = {"compose": "repair_clock", "reshape plan": "reshape_plan", "merge plan": "source_entry"}


def declaring_hint(raw, column, run="compose", source=None):
    """Name where the reading of a non-ISO clock COLUMN is declared for the command RUN."""
    if run == "merge plan":
        return f"Declare its reading with timestamp_format or epoch_unit in the --sources entry of source {source!r}."
    if run == "reshape plan":
        return "Declare its reading with --timestamp-format or --epoch-unit on ai4ts-cli data reshape plan."
    return normalising_hint(raw, column)


def stray_values(raw, column):
    """(mask, sentence) of the values in a clock that are no times, such as the name of a total line; else (None, "").

    Where no value is ISO 8601, only one without a digit is certainly no time in any format.
    """
    texts = raw.astype(str).str.strip()
    readable = texts.str.match(ISO)
    stray = ~readable if readable.any() else ~texts.str.contains(r"\d")
    if not stray.any() or stray.all():
        return None, ""
    row = int(stray.to_numpy().argmax())
    # A value with digits can be a time in another form.
    unlike = texts[stray].str.contains(r"\d").any()
    said = f"are not written like the others, such as {texts[~stray].iloc[0][:40]!r}" if unlike else "are not times"
    return stray, (
        f"{stray.sum()} of {len(raw)} values in {column!r} {said}. The first is {str(raw.iloc[row])[:60]!r} in "
        f"data row {row + 1}."
    )


def normalising_hint(raw, column):
    """Name the command that records how to read a non-ISO timestamp column."""
    rules = candidate_rules(pd.Series(raw).astype(str))
    command = f"`{COMPOSE} --timestamp-column {column}"
    if len(rules) == 1:
        return f"Normalize it with {command} {describe(rules[0])}`."
    if rules:
        return f"Confirm its reading with {command}` and one of: {', '.join(describe(rule) for rule in rules)}."
    return f"Normalize it with {command} --timestamp-format FORMAT`."


# An ISO date and time, apart by T or spaces, extended or basic and down to the hour alone, followed by an offset
# (Z, +08, +0800 or +08:00): such a timestamp names its own instant.
_DAY = r"\d{4}-\d{2}-\d{2}(?:[T ]00(?::?00(?::?00(?:\.0+)?)?)?)?"
_OFFSET = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:T|\s+)\d{2}(?::?\d{2}(?::?\d{2}(?:[.,]\d+)?)?)?\s*(?:Z|[+-]\d{2}(?::?\d{2})?)$",
    re.IGNORECASE,
)


def aware(values):
    """Whether each ISO timestamp in VALUES carries its offset."""
    return pd.Series(values).astype(str).str.strip().str.contains(_OFFSET)


def written_offsets(values):
    """The UTC offset each ISO 8601 value in VALUES was written with; zero for a naive value, which is read as UTC."""
    series = pd.Series(values).astype(str).str.strip()
    return series.map(lambda value: pd.Timedelta(instant(value).utcoffset() or 0))


def calendar_days(values):
    """Whether no ISO time in VALUES has a time of day: then they are calendar days, which no time zone can move."""
    series = pd.Series(values).dropna().astype(str).str.strip()
    return bool(len(series)) and bool(series.str.fullmatch(_DAY).all())


def check_zone(timezone):
    """Refuse a declared zone name that no clock follows."""
    from zoneinfo import ZoneInfo

    if timezone is not None and timezone != "UTC":
        try:
            ZoneInfo(str(timezone))
        except (ValueError, KeyError, OSError) as error:
            raise refusal(
                ValueError(f"--timezone {timezone!r} is not an IANA time zone."),
                "TIMEZONE_INVALID",
                variant="rerun",
                details={"option": "--timezone", "timezone": str(timezone)},
                message="The explicitly supplied timezone is unsupported.",
            ) from error


def utc_clock(raw, column, timezone, *, command):
    """Let COMMAND read the ISO clock RAW as UTC: a naive clock with times of day only once TIMEZONE declares it UTC.

    Offsets decide the instants of an aware clock, whatever zone is declared. Time zones of naive clocks are read
    by compose alone: a naive clock in another zone is composed in it first, and the composition is planned through
    --result.
    """
    from ..contracts.entries import Clarification, option

    check_zone(timezone)
    values = pd.Series(raw).dropna().astype(str).str.strip()
    values = values[values.str.match(ISO)]
    offsets = aware(values)
    if offsets.any() and not offsets.all():
        raise refusal(
            ValueError("Mixed timezone-aware and naive timestamps are unsupported"),
            "LOCAL_TIME_INVALID",
            variant="resolve_local_time",
            details={"check": "mixed_awareness", "column": str(column)},
            message="The source mixes offset-aware and naive timestamps.",
        )
    days = calendar_days(values)
    if timezone not in (None, "UTC") and days:
        raise refusal(
            ValueError(f"The dates in {column!r} have no time of day, so no time zone applies to them."),
            "TIMEZONE_INVALID",
            variant="calendar_days",
            details={"option": "--timezone", "timezone": str(timezone)},
            message="A time zone is declared for dates without a time of day.",
        )
    if timezone not in (None, "UTC") and len(values) and not offsets.any():
        raise refusal(
            ValueError(
                f"{command} reads a naive clock only as UTC. Compose the source with --timezone {timezone}, then plan "
                "the composition with --result."
            ),
            "TIMEZONE_INVALID",
            variant="compose_first",
            details={"option": "--timezone", "timezone": str(timezone)},
            message="This command reads naive timestamps only as UTC.",
        )
    if timezone is None and len(values) and not offsets.any() and not days:
        raise Clarification(
            f"Timestamps in {column!r} are naive. Declare --timezone UTC if they are UTC; for another zone, compose "
            "the source with that --timezone and plan the composition with --result.",
            reason="TIMEZONE_UNDECLARED",
            why="Naive timestamps become instants only in a declared time zone.",
            target="--timezone",
            details={"column": str(column)},
            choices=[
                option("utc", label="The timestamps are UTC", set={"timezone": "UTC"}),
                option(
                    "zone",
                    label="They are local times in another zone: compose them in it, then plan the composition",
                    run="compose",
                    supply="timezone",
                    value_type="timezone",
                ),
            ],
        )


def strict(raw, column):
    """Read a source timestamp column that must already be ISO 8601, as UTC; otherwise name the normalising command."""
    values = pd.Series(raw)
    readable = not pd.api.types.is_numeric_dtype(values) and values.astype(str).str.strip().str.match(ISO).all()
    try:
        if not readable:
            raise ValueError
        return instants(values.astype(str).str.strip())
    except ValueError as error:
        stray, text = stray_values(values, column)
        if stray is None or not values[~stray].astype(str).str.strip().str.match(ISO).all():
            text += (
                f"{' ' if text else ''}Timestamps in {column!r} are not ISO 8601, and reading them by guess can swap days "
                f"and months or misread Unix time. {normalising_hint(values if stray is None else values[~stray], column)}"
            )
        raise refusal(
            ValueError(text),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock" if stray is None else "not_times",
            details={"check": "format", "column": str(column)},
            message="The source timestamps cannot be read without an explicit representation.",
        ) from error


def _rule_args(rule):
    return {"epoch_unit": rule["epoch_unit"]} if "epoch_unit" in rule else {"timestamp_format": rule["format"]}


def _declared(rule):
    """A rule as the fields of a --sources entry."""
    return {"epoch_unit": rule["epoch_unit"]} if "epoch_unit" in rule else {"timestamp_format": rule["format"]}


def question(name, raw, rules, *, run="compose", source=None, time_column=None):
    """The question that records how the non-ISO clock NAME is read, answered by the command RUN.

    Returns the display text and the structured question. Every reader asks it in these words. compose reads any
    column as the clock, so its answer names the column; reshape plan's clock is its --timestamp role; merge plan
    reads it from SOURCE's entry in --sources, which the user edits, so its choices run nothing. With TIME_COLUMN,
    which holds the time of day beside the dates in NAME, RAW and RULES are those of the joined clock.
    """
    import json

    from ..contracts import entries

    compose, merge = run == "compose", run == "merge plan"
    target = {"timestamp_column": name} if compose else {}
    if time_column is not None:
        target["time_column"] = time_column
    details = {"column": name, **({"source": source} if merge else {})}
    if merge:
        where = f"Declare {{}} for source {source!r} in --sources, with `timezone` for local times."
        label = lambda rule: json.dumps(_declared(rule))  # noqa: E731 - the JSON a user writes into --sources
        action = lambda rule: {}  # noqa: E731
    else:
        command = f"{COMPOSE} --timestamp-column {name}" if compose else f"ai4ts-cli data {run}"
        if time_column is not None:
            command += f" --time-column {time_column}"
        where = f"Record their reading with `{command} {{}}`, adding --timezone for local times."
        label = describe
        action = lambda rule: {"run": run, "set": {**target, **_rule_args(rule)}}  # noqa: E731
    not_clock = (
        [entries.option("not_a_clock", label="It is not a clock: declare it as a measurement")] if compose else []
    )
    of = f"{name!r}" + (f" of source {source!r}" if merge else "")
    if len(rules) == 1 and "format" in rules[0]:
        text = (
            f"Timestamps in {of} are not ISO 8601. "
            if time_column is None
            else f"The time of a row is split: its date is in {of}, its time of day in {time_column!r}. "
        ) + where.format(label(rules[0]))
        return text, entries.ask(
            "TIMESTAMP_FORMAT_UNDECLARED",
            text,
            "Timestamps are never read by guess; the recorded reading decides every observation's time.",
            target="--sources" if merge else name,
            details=details,
            choices=[entries.option(rules[0], label=label(rules[0]), **action(rules[0])), *not_clock],
        )
    present = raw[raw.ne("")]
    readings, options = [], []
    for rule in rules:
        stamps = parse(present, rule)
        readings.append(f"{label(rule)} ({stamps.min()} to {stamps.max()})")
        options.append(
            entries.option(rule, label=label(rule), evidence=f"{stamps.min()} to {stamps.max()}", **action(rule))
        )
    confirm = (
        f"Declare one for source {source!r} in --sources."
        if merge
        else f"Confirm one with `{command}`"
        + ("; if it is not a clock, declare it as a measurement." if compose else ".")
    )
    text = f"How should {of} be read as time? It fits {'; '.join(readings)}. " + confirm
    return text, entries.ask(
        "TIMESTAMP_FORMAT_AMBIGUOUS",
        text,
        "Each reading gives different times, and the readings cannot be told apart from the values.",
        target="--sources" if merge else name,
        details=details,
        choices=[*options, *not_clock],
    )


def iso_clock(raw, rule, *, run="compose", source=None):
    """ISO text of the clock RAW read by its recorded RULE.

    Without a rule, a non-ISO clock with candidate readings is asked about (answered by RUN), never guessed; other
    text is returned for the strict ISO reader to refuse with its normalising hint.
    """
    from ..contracts.entries import Clarification

    if rule is None:
        present = raw[raw.astype(str).str.strip().ne("")].astype(str)
        if not present.str.strip().str.match(ISO).all() and (rules := candidate_rules(present)):
            text, item = question(str(raw.name), present, rules, run=run, source=source)
            raise Clarification(text, questions=[item])
        return raw
    try:
        stamps = parse(raw, rule)
    except ValueError as error:
        check = (getattr(error, "details", None) or {}).get("check", "format")
        of = f"{raw.name!r}" + (f" of source {source!r}" if source else "")
        raise refusal(
            ValueError(f"Timestamps in {of} do not fit the declared reading {describe(rule)}: {error}"),
            "TIMESTAMP_UNREADABLE",
            variant=CLOCK_REPAIR.get(run, "repair_clock"),
            details={"check": check, "column": str(raw.name), **({"source": source} if source else {})},
            message="The source timestamps do not match the declared reading.",
        ) from error
    return pd.Series([stamp.isoformat() for stamp in stamps], index=raw.index, name=raw.name)


def date_parts_instants(values, zone):
    """One row's date parts, (part, text) pairs, read as a wall time in ZONE, or in UTC: its UTC instants, ISO with Z.

    There are two, the first pass first, when the clock repeats that hour. A part that is not an integer, an impossible
    date, and a wall time that the clock skips are refused.
    """
    zone, parts = zone or timezone.utc, {}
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
    instants = [first.astimezone(timezone.utc)]
    if first.utcoffset() != second.utcoffset():
        instants.append(second.astimezone(timezone.utc))
        if any(t.astimezone(zone).replace(tzinfo=None) != wall_time for t in instants):
            raise refusal(
                ValueError(f"Nonexistent local time {wall_time} in {zone.key}"),
                "LOCAL_TIME_INVALID",
                variant="skipped_hour",
                details={"check": "gap", "timezone": zone.key},
                message="The local timestamp does not exist.",
            )
    return [t.isoformat(timespec="seconds").removesuffix("+00:00") + "Z" for t in instants]
