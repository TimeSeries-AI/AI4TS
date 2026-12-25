"""Account for CSV columns and expose choices that change the time-series interpretation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import re
from itertools import combinations, pairwise
from pathlib import Path

import pandas as pd

from ai4ts.refusals import refusal

from ..contracts import entries
from ..contracts.constants import CLAF_TARGET_SYMBOL, COL_NAME_SAMPLE_ID, COL_NAME_TIMESTAMP, RESERVED_COLUMNS
from ..contracts.limits import MAX_SOURCE_SAMPLE_CELL_BYTES, MAX_SOURCE_SAMPLE_ROWS
from ..preparation import values as value_readings
from ..temporal import formats
from . import column_hints as hints

DATE_PARTS = {
    "year": (1, 9999),
    "month": (1, 12),
    "day": (1, 31),
    "hour": (0, 23),
    "minute": (0, 59),
    "second": (0, 59),
}
COMPOSE_TIME_COMMAND = "ai4ts-cli data compose"
TEMPORAL_TASKS = {"forecasting", "imputation", "anomaly_detection"}
_MONTHS = r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"


LABEL_TASKS = {"classification", "anomaly_detection"}
# A name hint that, with consecutive row numbers as structure, marks a record index. The name alone decides nothing.
_INDEX_NAMES = re.compile(r"(?i)^(no|nr|num|number|idx|index|id|row|rownum|row_?id|record|seq|#|unnamed: ?0)$")
DEFAULT_REASONS = {
    "Numeric values are eligible measurements.",
    "Consecutive integers from 0 or 1. If they number the records, this is not a measurement.",
    hints.FLAG_REASON,
    hints.COUNTER_REASON,
    "Constant text.",
    "Text requires a structural or declared role.",
}


def _row_index(values, sources, added=False):
    """Consecutive integers from 0 or 1 in row order, restarting in each composed source: a record index.

    With ADDED, a composition added rows for absent times: their cells are empty, and the count skips them.
    """
    numbers = pd.to_numeric(values, errors="coerce")
    read = numbers.dropna() if added else numbers
    if read.isna().any() or len(read) < 3 or not (read == read.round()).all():
        return False
    spans = [(s["output_start"], s["rows"]) for s in sources] if len(sources) > 1 else [(0, len(numbers))]
    for start, rows in spans:
        part = numbers.iloc[start : start + rows]
        part = (part.dropna() if added else part).to_numpy()
        if len(part) and not (part[0] in (0, 1) and (part[1:] - part[:-1] == 1).all()):
            return False
    return True


def _time_like(values):
    """Text that looks like a time value in an undeclared format: a hint, never a role."""
    text = values[values.ne("")]
    if text.empty or text.nunique() < max(2, len(text) // 2):
        return False
    # Two date separators, a clock time or a month name; a single separator is just a decimal number.
    dated = text.str.contains(r"\d{1,4}-\d{1,2}-\d{1,4}|\d{1,4}/\d{1,2}/\d{1,4}|\d{1,4}\.\d{1,2}\.\d{1,4}")
    dated |= text.str.contains(r"\b\d{1,2}:\d{2}\b")
    shaped = text.str.contains(r"\d") & (dated | text.str.contains(_MONTHS))
    return shaped.mean() >= 0.9


def _clock(values):
    if not values.str.match(r"^\d{4}-\d{2}-\d{2}(?:[T ]|$)").all():
        return None
    clock = formats.instants(values, coerce=True)
    return clock if clock.notna().all() else None


def _sample_value(value):
    data = value.encode("utf-8")
    if len(data) <= MAX_SOURCE_SAMPLE_CELL_BYTES:
        return value
    return data[: MAX_SOURCE_SAMPLE_CELL_BYTES - 3].decode("utf-8", errors="ignore") + "…"


def _range(values, start, end):
    return values.notna().all() and pd.api.types.is_integer_dtype(values) and values.between(start, end).all()


def _segments(clock, sources):
    if clock is None or len(sources) < 2:
        return False
    spans = sorted(
        (part.min(), part.max())
        for source in sources
        if len(part := clock.iloc[source["output_start"] : source["output_start"] + source["rows"]])
    )
    return len(spans) == len(sources) and all(left[1] < right[0] for left, right in pairwise(spans))


def _long_layouts(raw, clock, numeric, distinct):
    # Both keys must recur across instants. A value that simply numbers rows contributes no layout evidence.
    keys = [
        name
        for name in raw
        if 1 < distinct[name] < len(raw)
        and raw[name].ne("").all()
        and pd.DataFrame({"time": clock, "key": raw[name]}).duplicated().any()
        and pd.DataFrame({"time": clock, "key": raw[name]}).drop_duplicates()["key"].duplicated().any()
    ]
    return [
        {"key_columns": [left, right], "value_columns": values}
        for left, right in combinations(keys, 2)
        if (values := [name for name in numeric if name not in (left, right)])
        and not pd.DataFrame({"time": clock, "left": raw[left], "right": raw[right]}).duplicated().any()
    ]


def _result_rules(csv_path, roles, composition):
    """Readings the result at CSV_PATH already applied to its data, once a caller has verified that result."""
    from ...derived_sources import input_result
    from ..preparation.composition import SCHEMA

    try:
        found = input_result(csv_path)
    except (OSError, ValueError):
        return {}  # its readers refuse a receipt that cannot be read
    if found is None:
        return {}
    saved = found[1]
    if saved.get("schema") == "timeseries-entity-selection-v1" and not saved.get("roles"):
        return value_readings.result_readings(roles.get("feature_cols"), composition or saved)
    if saved.get("schema") == SCHEMA:
        return value_readings.result_readings(roles.get("feature_cols"), composition or saved)
    features = roles.get("feature_cols") or (saved.get("roles") or {}).get("feature_cols")
    return value_readings.result_readings(features)


def account_columns(
    csv_path,
    frame=None,
    *,
    roles=None,
    composition=None,
    task=None,
    row_order=False,
    planning=False,
    run="compose",
    readings=None,
    result=False,
    rows_are_time=False,
    categorical_inputs=None,
    duplicate_policy=None,
):
    """Describe literal CSV evidence, optional confirmed roles and verified composition row ranges.

    RUN is the command whose declarations answer a reading question: compose, or reshape plan for a long table.
    READINGS are the ones that command already declares, ``{"timestamp_rule": rule, "value_rules": {column: rule}}``;
    a reading already declared is not asked again.
    ROW_ORDER is True when the caller's split policy is row_order: for a source without a clock, that policy declares
    that rows stand in for time. Declared roles are not asked about.
    ROWS_ARE_TIME is True when the caller, or the composition it reads, declared that rows stand in for time.
    PLANNING is True when the caller plans splits and windows for a temporal task: a clock it was not given is then
    asked about, since the plan would otherwise leave it unused.
    CATEGORICAL_INPUTS are the columns a forecasting plan declared as categorical covariates; None when the caller
    does not plan model inputs, which asks nothing about categorical text.
    RESULT is True only when the caller verified the result whose data CSV_PATH holds: the cells it read once are
    not asked about again. A receipt beside a CSV is not verification.
    DUPLICATE_POLICY is the caller's declared treatment of repeated times: rows of one series that repeat are settled
    by it, while a column that may separate several series is still asked about.
    """
    readings = readings or {}
    roles = roles if isinstance(roles, dict) else {}
    if result and (read := _result_rules(csv_path, roles, composition)):
        readings = dict(readings, value_rules={**read, **(readings.get("value_rules") or {})})
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if frame is None:
        frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    composition = composition or {}
    sources = composition.get("sources", [])
    added = bool(composition.get("grid_added_rows"))
    header = raw.columns.tolist()
    # An entity selection stands in for the composition here, and names its clock `timestamp_col`.
    declared_time = (
        roles.get("timestamp_col") or composition.get("output_timestamp") or composition.get("timestamp_col")
    )
    bound_entity = composition.get("sample_id_col")
    declared_entity = roles.get("sample_id_col") or bound_entity
    if composition.get("single_series") and declared_entity:
        raise refusal(
            ValueError(
                "The composition binds all rows to one timeline. Omit --sample-id here, "
                "or recompose with --sample-id to bind the intended entity column."
            ),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            message="The current sample_id_col differs from the verified declaration.",
            details={"check": "entity", "field": "sample_id_col"},
        )
    if bound_entity is not None and declared_entity != bound_entity:
        raise refusal(
            ValueError(
                f"The composition binds rows to {bound_entity!r} entities. "
                "Use that column or recompose with the intended --sample-id."
            ),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            message="The current sample_id_col differs from the verified declaration.",
            details={"check": "entity", "field": "sample_id_col"},
        )
    numeric = [name for name in header if pd.api.types.is_numeric_dtype(frame[name])]
    clocks = {name: value for name in header if (value := _clock(raw[name])) is not None}
    if declared_time in raw and declared_time not in clocks and raw[declared_time].str.match(formats.ISO).all():
        # pandas' ISO8601 parser also takes slashes; only ISO-shaped text is a clock without a recorded reading.
        parsed = formats.instants(raw[declared_time], coerce=True)
        if parsed.notna().all():
            clocks[declared_time] = parsed
    # A clock in two columns is asked about as one, unless the caller gave either column another role.
    given = {
        roles.get("label_col"),
        declared_entity,
        *(roles.get("feature_cols") or ()),
        *(roles.get("drop_columns") or ()),
    }
    split = formats.split_clock(raw, declared_entity) if run == "compose" and not rows_are_time else None
    if split and (given & {*split[:2]} or declared_time not in (None, split[0])):
        split = None
    if split:
        clocks.pop(split[0], None)
    timestamp = declared_time or (next(iter(clocks)) if len(clocks) == 1 else None)
    # Rows stand in for time only by declaration: the composition's, the caller's, or a row_order split of a source
    # that has no clock.
    positions = bool(rows_are_time or composition.get("rows_are_time") or (row_order and not clocks))
    clock = clocks.get(timestamp)
    keys = pd.DataFrame({"time": clock}) if clock is not None else None
    if keys is not None and roles.get("variable_col") in raw:
        keys["variable"] = raw[roles["variable_col"]]
    # When rows are declared to stand in for time, an unused clock's repeats ask nothing.
    repeated = keys is not None and not (positions and not declared_time) and keys.duplicated().any()
    distinct = raw.nunique()
    date_parts = [
        name for name in header if name.casefold() in DATE_PARTS and _range(frame[name], *DATE_PARTS[name.casefold()])
    ]
    declared_parts = [*composition.get("date_parts", ()), composition.get("time_column"), split and split[1]]
    date_parts = list(dict.fromkeys([*date_parts, *(name for name in declared_parts if name)]))
    by_part = {name.casefold(): name for name in date_parts}
    parts = [by_part[part] for part in DATE_PARTS if part in by_part]  # in the order that compose takes them
    wall_time, calendar_day = {"year", "month", "day", "hour"} <= set(by_part), set(by_part) == {"year", "month", "day"}
    declared_roles = {
        **{name: "feature_cols" for name in roles.get("feature_cols") or ()},
        **{name: "excluded" for name in roles.get("drop_columns") or ()},
        **{name: "retained" for name in roles.get("retain_columns") or ()},  # metadata a merge keeps as written
        **{
            name: key
            for key, name in (
                ("label_col", roles.get("label_col")),
                ("sample_id_col", declared_entity),
                ("timestamp_col", declared_time),
                ("variable_col", roles.get("variable_col")),
                ("value_col", roles.get("value_col")),
                ("unit_col", roles.get("unit_col")),
            )
            if name is not None
        },
    }
    # Non-ISO clocks are never read by guess: each gets its candidate readings and a question that records one.
    # Once the clock or the order is declared, only the declared clock is read as one.
    timestamp_rules = {
        name: rules
        for name in header
        if name not in clocks
        and name not in date_parts
        and (name == declared_time or not (declared_time or positions) and name not in declared_roles)
        and not (name == declared_time and readings.get("timestamp_rule"))
        and (rules := formats.candidate_rules(raw[name]))
        and rules != [{"format": "ISO8601"}]
    }
    if split:
        timestamp_rules = {split[0]: split[2]}
    # Cells are read by a declared rule when they are not plain numbers, or when a missing-value code hides among them.
    value_rules = {
        name: rules
        for name in header
        if name not in clocks
        and name not in timestamp_rules
        and name not in date_parts
        # Once features are declared, other columns are not measurements, so how to read them changes nothing.
        and (
            declared_roles.get(name) == "feature_cols"
            or (name not in declared_roles and not roles.get("feature_cols"))
            # An anomaly label is read as events, 1 or 0, so its reading is still open; class names need none.
            or (declared_roles.get(name) == "label_col" and task == "anomaly_detection")
        )
        and name not in (readings.get("value_rules") or {})
        and (rules := value_readings.candidate_rules(raw[name]))
    }
    consecutive = {name for name in header if name in numeric and _row_index(raw[name], sources, added)}
    row_indices = {name for name in consecutive if _INDEX_NAMES.match(name.strip())}
    declared_readings = readings.get("value_rules") or {}
    # A flag reads as exactly 0 and 1, by itself or by its one boolean reading, declared or candidate; gaps are allowed.
    booleans = {
        name: rule
        for name in header
        if (rule := value_readings.boolean_reading(value_rules.get(name) or [declared_readings.get(name) or {}]))
    }
    flags = {
        name
        for name in header
        if name not in row_indices
        and name not in clocks
        and (
            name in numeric
            and hints.is_flag(raw[name])
            or name in booleans
            and hints.is_flag(raw[name], booleans[name])
        )
    }
    # Counters are read in time order inside each entity: by the clock, or by position when rows are the time.
    counter_order = "time" if clock is not None else "rows" if positions else None
    groups = None
    if counter_order:
        entity = raw.get(declared_entity)
        groups = hints.time_groups(clock, entity, len(raw))
    defaults = set()
    columns, candidates = {}, []
    segments = _segments(clock, sources)
    for name in header:
        item = raw[name]
        varies = distinct[name] > 1 and item.ne("").all()
        separates = False
        pairs_unique = False
        if varies and name not in clocks and name not in date_parts:
            if repeated:
                pairs_unique = not keys.assign(entity=item).duplicated().any()
            if len(sources) > 1:
                first = []
                for source in sources:
                    start, count = source["output_start"], source["rows"]
                    values = item.iloc[start : start + count]
                    if values.nunique() != 1:
                        break
                    first.append(values.iloc[0])
                separates = len(set(first)) == len(sources)
        # Numbers that hardly repeat are a measurement or a counter: as series, most would hold a single row.
        groups_rows = name not in numeric or distinct[name] * 2 <= len(raw)
        if (pairs_unique and groups_rows or separates) and name not in declared_roles:
            candidates.append(name)
        evidence = {
            "dtype": str(frame[name].dtype),
            "distinct_values": int(distinct[name]),
            "empty_cells": int(item.eq("").sum()),
            "unique_with_timestamp": bool(pairs_unique),
            "constant_and_distinct_by_source": separates,
            "shared_across_nonoverlapping_sources": bool(segments and distinct[name] == 1 and item.ne("").all()),
        }
        structural = name in clocks or name in timestamp_rules or name in date_parts or name in candidates
        named = declared_roles.get(name) not in (None, "feature_cols", "excluded", "retained", "label_col")
        if not (structural or named) and name not in value_rules and name not in row_indices and name not in flags:
            if name not in numeric and not _time_like(item) and (levels := hints.categorical(item)):
                evidence["categorical"] = levels
            elif (
                name in numeric
                and groups is not None
                and (found := hints.counter(pd.to_numeric(item, errors="coerce"), groups, counter_order))
            ):
                evidence["non_decreasing"] = found
        if name in declared_roles:
            role, reason = declared_roles[name], "Role supplied by the caller or verified result."
        elif name in clocks:
            role, reason = "timestamp_col", "Every row contains a parseable timestamp."
        elif name in timestamp_rules:
            readings = ", ".join(formats.describe(rule) for rule in timestamp_rules[name])
            role, reason = "timestamp_col", f"Values fit a time reading ({readings}) that must be declared."
        elif name in date_parts:
            role, reason = "date_part", f"Integer values fit the date-part range. Use {COMPOSE_TIME_COMMAND}."
            if name not in numeric:
                reason = "Time of day of each row, whose date is in another column."
        elif name in candidates:
            role = "sample_id_col"
            reason = "One distinct value per source." if separates else "The column and timestamp together are unique."
        elif name in value_rules:
            if name in booleans:
                # Which cells are true is read from the vocabulary; whether the flag is a label is not.
                role, reason = "feature_cols", hints.boolean_reason(booleans[name])
                defaults.add(name)
            else:
                options = "; or ".join(value_readings.describe(rule) for rule in value_rules[name])
                role, reason = "feature_cols", f"Values need a declared reading ({options})."
        elif name in row_indices:
            role, reason = "excluded", "Consecutive row numbers: a record index, not a measurement."
        elif roles.get("feature_cols") is not None:
            role, reason = "excluded", "Outside the declared feature and special roles."
        elif name not in numeric and _time_like(item):
            role = "excluded"
            reason = (
                "Text that may be a clock in an undeclared format. If it is, declare its reading with "
                f"{COMPOSE_TIME_COMMAND} --timestamp-column {name} --timestamp-format FORMAT."
            )
        elif name in consecutive:
            role = "feature_cols"
            reason = "Consecutive integers from 0 or 1. If they number the records, this is not a measurement."
        elif name in flags:
            role, reason = "feature_cols", hints.FLAG_REASON
        elif "non_decreasing" in evidence:
            role, reason = "feature_cols", hints.COUNTER_REASON
        elif name in numeric:
            role, reason = "feature_cols", "Numeric values are eligible measurements."
        elif "categorical" in evidence:
            role, reason = "excluded", hints.categorical_reason(evidence["categorical"], clock is not None)
            defaults.add(name)
        else:
            reason = "Constant text." if distinct[name] == 1 else "Text requires a structural or declared role."
            role = "excluded"
        origin = (
            "declared"
            if name in declared_roles
            else "default"
            if reason in DEFAULT_REASONS or name in defaults
            else "structural"
        )
        columns[name] = {"role": role, "reason": reason, "origin": origin, "evidence": evidence}
    # A declared column never identifies the sources, so only undeclared ones can settle which series each is.
    source_entity = len(sources) > 1 and not any(
        item["evidence"]["constant_and_distinct_by_source"]
        for name, item in columns.items()
        if name not in declared_roles
    )
    layouts = (
        _long_layouts(raw, clock, numeric, distinct)
        if repeated and not declared_entity and not roles.get("variable_col")
        else []
    )
    for layout in layouts:
        for name in layout["key_columns"]:
            columns[name]["evidence"].pop("categorical", None)  # a layout key, not a categorical value
            if name not in declared_roles:
                columns[name].update(role="entity_or_variable", reason="Two recurring keys jointly distinguish rows.")
        for name in layout["value_columns"]:
            if name not in declared_roles and columns[name]["role"] in ("feature_cols", "sample_id_col"):
                columns[name].update(role="value_col", reason="Numeric value alongside two recurring keys.")

    questions, decisions = [], []
    # Repeated times may also be one series observed twice; a long table declares its policy on the reshape plan.
    one_series = [
        entries.option(
            policy.replace("-", "_"),
            label=f"One series: keep the {policy.removeprefix('keep-')} row of each time, with "
            f"{'' if run == 'reshape plan' else 'data compose --single-series '}--duplicate-policy {policy}",
            run=run,
            set={"duplicate_policy": policy, **({} if run == "reshape plan" else {"single_series": True})},
        )
        for policy in ("keep-first", "keep-last")
    ]

    def ask(reason, text, why, **fields):
        questions.append(text)
        decisions.append(entries.ask(reason, text, why, **fields))

    if not declared_time and not positions and len(clocks) > 1:
        ask(
            "CLOCK_AMBIGUOUS",
            f"Which timestamp defines the analysis clock among {', '.join(clocks)}? Set --timestamp.",
            "The clock orders every observation and decides the split and the windows.",
            target="--timestamp",
            details={"candidates": list(clocks)},
            choices=[
                entries.option(name, evidence=f"{values.min()} to {values.max()}", set={"timestamp": name})
                for name, values in clocks.items()
            ],
        )
    if not timestamp and not positions and wall_time:
        ask(
            "DATE_PARTS_UNDECLARED",
            f"Which clock do the date parts represent? Use {COMPOSE_TIME_COMMAND} with --date-parts and --timezone.",
            "Date parts become one timestamp only in a declared time zone; the zone shifts every observation.",
            target="--timezone",
            details={"columns": date_parts},
            answer={"run": "compose", "set": {"date_parts": ",".join(parts)}, "supply": "timezone",
                    "value_type": "timezone"},
        )  # fmt: skip
    for name, rules in timestamp_rules.items():
        if split:
            joined = formats.joined_clock(raw[name], raw[split[1]])
            text, decision = formats.question(name, joined, rules, run=run, time_column=split[1])
        else:
            text, decision = formats.question(name, raw[name], rules, run=run)
        questions.append(text)
        decisions.append(decision)
    unclocked = clock is None and not declared_time and not timestamp_rules and not wall_time
    # A plan never uses a clock it was not given: a column read as one is asked about first.
    unused = [timestamp] if planning and clock is not None and not declared_time else []
    if task in TEMPORAL_TASKS and unused and not positions:
        name = unused[0]
        ask(
            "CLOCK_UNDECLARED",
            f"{name} reads as a clock but was not declared for {task}. Declare it with `--timestamp {name}`, or "
            "declare that rows are in time order at a regular interval with `--rows-are-time`, which leaves it unused.",
            "Without a declared clock, positions stand in for time, and gaps or irregular sampling go undetected.",
            details={"task": task, "candidates": unused},
            choices=[
                entries.option(name, label=f"{name} is the clock", set={"timestamp": name}),
                entries.option(
                    "rows_are_time", label="Rows are in time order at a regular interval",
                    set={"rows_are_time": True},
                ),
            ],
        )  # fmt: skip
    elif task in TEMPORAL_TASKS and unclocked and not positions:
        maybe = [name for name, item in columns.items() if "may be a clock" in item["reason"]]
        ask(
            "CLOCK_UNDECLARED",
            f"No column was read as a clock for {task}. Name the time column and record its reading with "
            f"`{COMPOSE_TIME_COMMAND} --timestamp-column COLUMN`"
            + (f" (possible clocks: {', '.join(maybe)})" if maybe else "")
            + (f", or with `--date-parts {','.join(parts)}` if they are the date of each row" if calendar_day else "")
            + ", or declare that rows are in time order at a regular interval with `--rows-are-time`. Positions then "
            "stand in for time, and gaps, irregular sampling and calendar effects cannot be detected.",
            "Without a clock, positions stand in for time, and gaps or irregular sampling go undetected.",
            details={"task": task, "candidates": maybe},
            choices=[
                *(
                    [entries.option(
                        "date_parts", label=f"{', '.join(parts)} are the date of each row", run="compose",
                        set={"date_parts": ",".join(parts)},
                    )] if calendar_day else []
                ),
                *(entries.option(name, run="compose", set={"timestamp_column": name}) for name in maybe),
                entries.option(
                    "other_column", label="Another column is the clock", run="compose", supply="timestamp_column",
                    value_type="string",
                ),
                entries.option(
                    "rows_are_time", label="Rows are in time order at a regular interval",
                    set={"rows_are_time": True},
                ),
            ],
        )  # fmt: skip
    # A reading is recorded by compose, which needs the time this plan reads: the clock it found but was not given,
    # or the declaration that rows stand in for time.
    settings = {}
    if run == "compose" and not declared_time:
        if timestamp is not None:
            settings = {"timestamp_column": timestamp}
        elif positions:
            settings = {"rows_are_time": True}
    for name, rules in value_rules.items():
        text, decision = value_readings.question(name, raw[name], rules, run=run, settings=settings)
        questions.append(text)
        decisions.append(decision)
    # A text column is a model input only in forecasting, as a declared categorical covariate: asked there only,
    # unless declared features leave it out.
    if task == "forecasting" and categorical_inputs is not None:
        inferred = [name for name, item in columns.items() if item["role"] == "feature_cols"]
        features = roles.get("feature_cols")
        undecided = {
            name: levels["levels"]
            for name, item in columns.items()
            if (levels := item["evidence"].get("categorical"))
            and name not in categorical_inputs
            and (features is None or name in features)
            and declared_roles.get(name, "feature_cols") == "feature_cols"
        }
        # Every undecided column stays among the inputs of each answer, so answering one still asks about the others.
        inputs = list(features) if features is not None else [*inferred, *undecided]
        for name, levels in undecided.items():
            text, decision = hints.categorical_question(name, levels, inputs=inputs)
            questions.append(text)
            decisions.append(decision)
    # Declared features settle which columns are inputs, and a declared column is never asked about as a label;
    # the account keeps each flag's hint.
    if task in LABEL_TASKS and not roles.get("label_col") and not roles.get("feature_cols"):
        inferred = {name for name, item in columns.items() if item["role"] == "feature_cols"}
        for name in sorted(flags - set(declared_roles)):
            # The answer keeps the asked column among the inputs, whatever role the account inferred for it.
            inputs = ",".join(column for column in header if column in inferred or column == name)
            ask(
                "LABEL_ROLE_AMBIGUOUS",
                f"Is {name!r} the label or event flag, or an input? Using a label as an input leaks it into the "
                "model. Declare it as the label, or confirm it as an input feature.",
                "A label used as an input leaks the answer into the model.",
                target=name,
                details={"column": name},
                choices=[
                    entries.option("label", label="The label or event flag", set={"label": name}),
                    entries.option("input", label="An input feature", set={"features": inputs}),
                ],
            )
    if layouts:
        alternatives = ", ".join("/".join(layout["key_columns"]) for layout in layouts)
        ask(
            "LAYOUT_KEYS_AMBIGUOUS",
            f"Which recurring key is the entity and which is the variable among {alternatives}? "
            "Use ai4ts-cli data reshape plan with --sample-id, --variable and --value.",
            "The entity key decides the series; the variable key decides the measurements of each series.",
            details={"layouts": layouts, "timestamp": timestamp},
            choices=[
                entries.option(
                    {"sample_id": entity, "variable": variable, "value": value},
                    label=f"{entity} is the entity, {variable} the variable, {value} the value",
                    run="reshape plan",
                    set={"sample_id": entity, "variable": variable, "value": value, "timestamp": timestamp},
                )
                for layout in layouts
                for entity, variable in (layout["key_columns"], layout["key_columns"][::-1])
                for value in layout["value_columns"]
            ],
        )
    elif (
        not declared_entity
        and repeated
        and not candidates
        and not source_entity
        and duplicate_policy in (None, "error")
    ):
        ask(
            "ENTITY_UNDECLARED",
            f"Timestamps in {timestamp!r} repeat. To keep observations on the right timeline, "
            "supply an entity column with --sample-id or resolve repeated observations in the source.",
            "Repeated timestamps mix observations of different series unless an entity separates them.",
            target="--sample-id",
            details={"timestamp": timestamp},
            choices=[
                entries.option(
                    "entity_column", label="A column identifies the series", supply="sample_id", value_type="string"
                ),
                *one_series,
                entries.option("resolve_in_source", label="Resolve the repeated observations in the source"),
            ],
        )
    if not declared_entity and not composition.get("single_series"):
        if not layouts and (len(candidates) > 1 or candidates and (repeated or len(sources) > 1)):
            ask(
                "ENTITY_AMBIGUOUS",
                f"Which column identifies the series among {', '.join(candidates)}? Set --sample-id to confirm "
                "entity boundaries."
                + (" For nonoverlapping segments of one series, recompose with --single-series." if segments else ""),
                "Series boundaries decide which rows form one history, and how the split treats each series.",
                target="--sample-id",
                details={"candidates": candidates},
                choices=[
                    *(entries.option(name, set={"sample_id": name}) for name in candidates),
                    *(
                        [entries.option("segments", label="The sources are segments of one series", run="compose",
                                        set={"single_series": True})]
                        if segments
                        else []
                    ),
                    # When most rows share their time, the table holds several series, and keeping one row would drop them.
                    *(one_series if repeated and keys.duplicated().sum() * 2 < len(raw) else []),
                ],
            )  # fmt: skip
        if source_entity:
            files = ", ".join(Path(source["path"]).name for source in sources[:3])
            if len(sources) > 3:
                files += f" and {len(sources) - 3} more"
            ask(
                "SOURCE_SEGMENTS_AMBIGUOUS" if segments else "SOURCE_IDENTITY_UNDECLARED",
                f"Do the sources ({files}) represent separate series"
                + (
                    " or time segments of one series? Recompose with --single-series for segments. "
                    if segments
                    else "? "
                )
                + "Recompose with --source-entity COLUMN to identify series by source file.",
                "Separate series keep separate histories; segments of one series form one timeline.",
                details={"sources": len(sources)},
                choices=[
                    *(
                        [entries.option("segments", label="Segments of one series", run="compose",
                                        set={"single_series": True})]
                        if segments
                        else []
                    ),
                    entries.option(
                        "separate", label="Separate series, identified by source file", run="compose",
                        supply="source_entity", value_type="string",
                    ),
                ],
            )  # fmt: skip
    # Infinity is read by convention, never asked about; the account counts it, and producers refuse it.
    infinite = value_readings.non_finite(raw)
    return {
        "header": header,
        "columns": columns,
        **({"non_finite": infinite} if infinite else {}),
        "sample_rows": [
            [_sample_value(value) for value in row]
            for row in raw.head(MAX_SOURCE_SAMPLE_ROWS).itertuples(index=False, name=None)
        ],
        "timestamp_candidates": list(clocks),
        "timestamp_rules": timestamp_rules,
        "value_rules": value_rules,
        "entity_candidates": candidates,
        "source_identity_candidate": source_entity,
        "nonoverlapping_source_ranges": segments,
        "long_layouts": layouts,
        "questions": questions,
        "decisions": decisions,
    }


def profile_roles(account, supplied):
    """Choose profile inputs from structural evidence and the labeled sample CSV convention."""
    columns = account["columns"]
    timestamp = supplied.get("timestamp_col")
    if timestamp is None and len(account["timestamp_candidates"]) == 1:
        timestamp = account["timestamp_candidates"][0]
    labels = [name for name in columns if CLAF_TARGET_SYMBOL in name]
    label = labels[0] if labels else None
    entity = supplied.get("sample_id_col")
    if entity is None and label and COL_NAME_SAMPLE_ID in columns:
        evidence = columns[COL_NAME_SAMPLE_ID]["evidence"]
        if evidence["distinct_values"] > 1 and evidence["empty_cells"] == 0:
            entity = COL_NAME_SAMPLE_ID
    reserved = RESERVED_COLUMNS | {entity, timestamp, label}
    return {
        "sample_id_col": entity,
        "timestamp_col": timestamp,
        "label_col": label,
        "feature_cols": [
            name for name, item in columns.items() if name not in reserved and item["role"] == "feature_cols"
        ],
    }


def protocol_profile_roles(frame, hints, categorical):
    """Preserve the declared CSV protocol conventions for existing Python profile callers."""
    sample_id = hints.get("sample_id_col", COL_NAME_SAMPLE_ID if COL_NAME_SAMPLE_ID in frame else None)
    timestamp = hints.get("timestamp_col", COL_NAME_TIMESTAMP if COL_NAME_TIMESTAMP in frame else None)
    label = next((name for name in frame if CLAF_TARGET_SYMBOL in name), None)
    reserved = RESERVED_COLUMNS | {sample_id, timestamp, label}
    return {
        "sample_id_col": sample_id,
        "timestamp_col": timestamp,
        "label_col": label,
        "feature_cols": [
            name
            for name in frame
            if name not in reserved and (name in categorical or pd.api.types.is_numeric_dtype(frame[name]))
        ],
    }
