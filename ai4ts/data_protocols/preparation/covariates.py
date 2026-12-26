"""Raw-scale entity-time forecasting frames with explicit covariate evidence."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import io
import re
import shutil
import warnings
from decimal import Decimal
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick

from ai4ts import decisions
from ai4ts.refusals import refusal

from ..contracts.limits import MAX_CSV_BYTES, MAX_SOURCE_CELLS, enforce_limit
from ..metadata.feature_semantics import resolve_covariates
from ..temporal import formats
from ..temporal.artifacts import write_json
from . import values as value_readings
from .ingestion_plans import inspect_csv
from .registry import file_sha256
from .scaling import state_sha256

_SINGLE_ENTITY_ID = "0"


_CALENDAR_ALIASES = {"ME": "M", "QE": "Q", "YE": "A", "YS": "AS"}


_TICK_ALIASES = {"H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns"}


def _names(columns):
    return all(isinstance(column, str) and column.strip() for column in columns) and len(set(columns)) == len(columns)


def _frame_columns(frame, name):
    if not isinstance(frame, pd.DataFrame) or not _names(frame.columns):
        raise refusal(
            ValueError(f"{name} must have unique nonempty column names"),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "header"},
            message="The supplied table lacks a valid unique header.",
        )
    return set(frame.columns)


def _normalize(frame, keys, numeric, name, single_series):
    id_col, time_col = keys
    frame = frame.reset_index(drop=True)
    if single_series:
        frame.insert(0, id_col, _SINGLE_ENTITY_ID)
    ids = frame[id_col]
    if not ids.astype(object).map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise refusal(
            ValueError(f"{name} identifiers must be nonempty strings"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": id_col},
            message="Source entity identifiers are missing or invalid.",
        )
    raw = frame[time_col]
    invalid = f"Invalid or missing {name.lower()} timestamp. Supply an absolute ISO 8601 date or datetime"
    if not pd.api.types.is_datetime64_any_dtype(raw):
        raw = raw.astype("string").str.strip()
        if pd.to_numeric(raw, errors="coerce").notna().any():
            raise refusal(
                ValueError(f"{name} numeric timestamps require upstream epoch conversion"),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "epoch", "column": time_col},
                message="Numeric source timestamps lack upstream epoch normalization.",
            )
        if not raw.str.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:$|[Tt ])", na=False).all():
            raise refusal(
                ValueError(invalid),
                "TIMESTAMP_UNREADABLE",
                variant="repair_clock",
                details={"check": "format", "column": time_col},
                message="The source timestamp representation is invalid.",
            )
    if formats.instants(raw, coerce=True).isna().any():
        raise refusal(
            ValueError(invalid),
            "TIMESTAMP_UNREADABLE",
            variant="repair_clock",
            details={"check": "format", "column": time_col},
            message="A source timestamp is missing or cannot be parsed.",
        )
    # pandas < 3 reads offset-free values with the first value's UTC offset under format="ISO8601";
    # "mixed" parses each validated value on its own, so offset-free values are UTC in every pandas version.
    times = formats.instants(raw)
    frame[id_col], frame[time_col] = ids.astype("string").array, times.array
    if frame.duplicated(keys).any():
        raise refusal(
            ValueError(f"Duplicate {name.lower()} timestamps within an entity"),
            "SOURCE_TIMESTAMP_MISMATCH",
            variant="choice",
            details={"column": time_col},
            message="The source has duplicate timestamps within an entity.",
        )
    for column in frame.columns.difference(keys):
        values = frame[column].replace("", np.nan)
        if column in numeric:
            numbers = value_readings.plain_numbers(frame[column])
            if numbers is None:
                raise refusal(
                    ValueError(f"{name} column {column!r} must be real numeric or missing"),
                    "ARRAY_VALUES_INVALID",
                    variant="recover",
                    details={"check": "numeric", "column": column},
                    message="A measurement is neither real numeric nor missing.",
                )
            values = frame[column].where(~np.isnan(numbers), np.nan)  # present cells keep their source text
            if np.isinf(numbers).any():
                raise refusal(
                    ValueError(f"{name} column {column!r} contains infinite values"),
                    "ARRAY_VALUES_INVALID",
                    variant="recover",
                    details={"check": "finite", "column": column},
                    message="A measurement contains infinity.",
                )
        frame[column] = values
    return frame.sort_values(keys, ignore_index=True)


def _parse_offset(frequency):
    if not isinstance(frequency, str):
        raise refusal(
            TypeError("Frequency must be a string"),
            "FREQUENCY_INVALID",
            variant="rerun",
            details={"field": "frequency"},
            message="The frequency declaration is not a string.",
        )
    frequency = frequency.strip()
    try:
        return to_offset(frequency)
    except ValueError:
        # pandas releases before 2.2 use the older anchored aliases.
        match = re.fullmatch(r"([+-]?[0-9]*)(ME|QE|YE|YS)(-[A-Z]{3})?", frequency)
        if match:
            count, rule, anchor = match.groups()
            return to_offset(f"{count}{_CALENDAR_ALIASES[rule]}{anchor or ''}")
        return to_offset(pd.Timedelta(frequency))


def _frequency_alias(offset):
    if isinstance(offset, Tick):
        duration = pd.Timedelta(offset)
        days, remainder = divmod(duration, pd.Timedelta(days=1))
        if not remainder:
            return f"{days}D"
        tick = to_offset(duration)
        return f"{tick.n}{_TICK_ALIASES.get(tick.rule_code, tick.rule_code)}"
    rule, separator, anchor = offset.rule_code.partition("-")
    modern = {legacy: alias for alias, legacy in _CALENDAR_ALIASES.items()}
    count = str(offset.n) if offset.n != 1 else ""
    return f"{count}{modern.get(rule, rule)}{separator}{anchor}"


def _cadence(context, id_col, time_col, frequency):
    groups = context.groupby(id_col, sort=False)[time_col]
    cadence_error = "History must have one regular cadence across all entities"
    if frequency is not None:
        try:
            offset = _parse_offset(frequency)
        except (TypeError, ValueError, OverflowError) as error:
            raise refusal(
                ValueError("Invalid frequency. Supply a positive pandas offset alias or fixed duration"),
                "FREQUENCY_INVALID",
                variant="rerun",
                details={"field": "frequency"},
                message="The frequency declaration is unsupported.",
            ) from error
        if offset is None or offset.n < 1:
            raise refusal(
                ValueError("Frequency must be positive"),
                "FREQUENCY_INVALID",
                variant="rerun",
                details={"field": "frequency"},
                message="The frequency declaration is not positive.",
            )
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="A future version of pandas will return a BaseOffset object")
            inferred = {to_offset(pd.infer_freq(formats.time_index(times))) for _, times in groups if len(times) >= 3}
        if None in inferred or len(inferred) > 1:
            raise refusal(
                ValueError(cadence_error),
                "CLOCK_CADENCE_MISMATCH",
                variant="choice",
                details={"check": "inferred_cadence", "column": time_col},
                message="History has incompatible inferred cadences.",
            )
        if inferred:
            offset = inferred.pop()
        else:
            intervals = groups.diff().dropna()
            if intervals.empty:
                raise refusal(
                    ValueError("Supply a frequency when history has no within-entity intervals"),
                    "FREQUENCY_REQUIRED",
                    variant="rerun",
                    details={"interval_count": 0},
                    message="History lacks within-entity intervals.",
                )
            # Two observations establish an interval, but cannot identify a calendar rule.
            offset = to_offset(intervals.iloc[0])
    if isinstance(offset, Tick):
        regular = groups.diff().dropna().eq(pd.Timedelta(offset)).all()
    else:
        try:
            regular = all(
                offset.is_on_offset(current) if pd.isna(previous) else current == previous + offset
                for previous, current in zip(groups.shift(), context[time_col])
            )
        except (ValueError, OverflowError) as error:
            raise refusal(
                ValueError(cadence_error),
                "CLOCK_CADENCE_MISMATCH",
                variant="choice",
                details={"check": "offset", "column": time_col},
                message="The observed times do not support the declared calendar offset.",
            ) from error
    if not regular:
        raise refusal(
            ValueError(cadence_error),
            "CLOCK_CADENCE_MISMATCH",
            variant="choice",
            details={"check": "cadence", "column": time_col},
            message="History does not have one regular cadence across entities.",
        )
    return offset


def _validate_static(context, id_col, roles):
    entities = context[id_col] if id_col else np.zeros(len(context), dtype=int)
    for column, declaration in roles.items():
        if declaration["role"] != "static":
            continue
        values = context[column]
        if declaration["kind"] == "numeric":
            values = values.astype("string").map(Decimal, na_action="ignore")
        counts = values.groupby(entities, sort=False).nunique()
        conflicts = counts.index[counts.gt(1)]
        if len(conflicts):
            raise refusal(
                ValueError(f"Static covariate {column!r} must be constant within entity {conflicts[0]!r}"),
                "STATIC_COVARIATE_CHANGED",
                variant="choice",
                details={"column": column, "entity": str(conflicts[0])},
                message="A declared static covariate varies within an entity.",
            )


def valid_horizon(value):
    return type(value) is int and value >= 1


def _about_future(question, own):
    """QUESTION as asked of the --future table: an identity of its own, and answers that compose that file.

    OWN holds the full questions the future's account asked apart from the history's, which may ask the same column
    with another reading.
    """

    def routed(action):
        return {**action, "input": "future"} if action and "run" in action else action

    whole = own.get(decisions.identity(question)) or question
    choices = [
        decisions.option(
            item["value"], label=item.get("label"), evidence=item.get("evidence"), **(routed(item.get("action")) or {})
        )
        for item in whole.get("choices", ())
    ]
    return decisions.ask(
        whole["reason"],
        whole["question"],
        whole["why"],
        target=whole.get("target"),
        details={**whole.get("details", {}), "source": "--future"},
        choices=choices,
        answer=routed(whole.get("answer")),
    )


def _ask_open_readings(accounts, timestamp_col, numeric):
    """Ask the open readings of the clock and the numeric columns of each table the export reads.

    ACCOUNTS holds each table's option, its column account and the full questions it asked. data compose records each
    reading, on the table the question names.
    """
    from ..contracts.entries import READING_QUESTIONS, Clarification

    asked = decisions.merge(
        [
            _about_future(decision, own) if option == "--future" else decision
            for option, account, own in accounts
            for decision in account["decisions"]
            if decision["reason"] in READING_QUESTIONS
            and decision.get("details", {}).get("column") in {timestamp_col, *numeric}
        ]
    )
    if asked:
        routes = (
            "Record each reading with ai4ts-cli data compose on the table it names, and pass that composition's "
            "data.csv in the table's place."
        )
        raise Clarification(" ".join([*(item["question"] for item in asked), routes]), questions=asked)


def _check_future_columns(future, history_columns, target_features, future_columns):
    """Refuse a future table that holds a target, a column absent from history, or columns other than FUTURE_COLUMNS."""
    actual = _frame_columns(future, "Future")
    if actual.intersection(target_features):
        raise refusal(
            ValueError("Future cannot contain target columns"),
            "HELDOUT_READING_UNSAFE",
            variant="draft",
            details={},
        )
    missing = [column for column in future_columns if column not in actual]
    if missing:
        raise refusal(
            ValueError(f"Missing future columns: {missing}"),
            "SOURCE_COLUMNS_MISSING",
            variant="select_columns",
            details={
                "check": "column_absent",
                "columns": [str(name) for name in missing[:5]],
                "columns_total": len(missing),
            },
            message="Required future columns are absent.",
        )
    if actual - history_columns:
        raise refusal(
            ValueError(f"Future contains columns absent from history: {sorted(actual - history_columns)}"),
            "FUTURE_TABLE_MISMATCH",
            variant="leave_out",
            details={
                "check": "columns",
                "columns": [str(name) for name in sorted(actual - history_columns)[:5]],
                "columns_total": len(actual - history_columns),
            },
            message="The future table contains undeclared columns.",
        )
    if actual.difference(future_columns):
        raise refusal(
            ValueError("Future may contain only the timestamp, any declared identifier and known covariates"),
            "HELDOUT_READING_UNSAFE",
            variant="draft",
            details={},
        )


def _prepare_frames(
    history,
    future,
    sample_id_col,
    timestamp_col,
    feature_columns,
    target_features,
    n_pred_steps,
    covariates,
    frequency,
    accounts=(),
    *,
    read_future=None,
):
    """Validate the history and future tables; READ_FUTURE reads a checked future's cells before they are parsed."""
    single_series = sample_id_col is None
    source_keys = [timestamp_col] if single_series else [sample_id_col, timestamp_col]
    if not _names(source_keys):
        raise refusal(
            ValueError("Specify distinct entity and timestamp columns"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "source_keys"},
            message="The entity and time roles are not distinct valid names.",
        )
    if (
        not isinstance(feature_columns, list)
        or not _names(feature_columns)
        or set(source_keys).intersection(feature_columns)
    ):
        raise refusal(
            ValueError("Selected features must be unique and exclude the identifier and timestamp"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "features"},
            message="The selected features conflict with source roles or each other.",
        )
    if (
        not isinstance(target_features, list)
        or not target_features
        or not _names(target_features)
        or not set(target_features).issubset(feature_columns)
    ):
        raise refusal(
            ValueError("Select a nonempty ordered target subset of the features"),
            "COLUMN_ROLES_INVALID",
            variant="rerun",
            details={"check": "targets"},
            message="The target declaration is not an ordered feature subset.",
        )
    if not valid_horizon(n_pred_steps):
        details = {"field": "n_pred_steps", "minimum": 1}
        if type(n_pred_steps) is int:
            details["actual"] = n_pred_steps
        raise refusal(
            ValueError("n_pred_steps must be a positive integer"),
            "CONTEXT_LENGTH_INVALID",
            variant="rerun",
            details=details,
        )
    history_columns = _frame_columns(history, "History")
    if history.empty:
        raise refusal(
            ValueError("History must be nonempty"),
            "CSV_ROWS_MISSING",
            variant="rerun",
            details={"row_count": 0},
            message="The history contains no observations.",
        )
    context_columns = source_keys + feature_columns
    missing = [column for column in context_columns if column not in history_columns]
    if missing:
        raise refusal(
            ValueError(f"Missing history columns: {missing}"),
            "SOURCE_COLUMNS_MISSING",
            variant="select_columns",
            details={
                "check": "column_absent",
                "columns": [str(name) for name in missing[:5]],
                "columns_total": len(missing),
            },
            message="Required history columns are absent.",
        )

    if single_series:
        sample_id_col = "item_id"
        while sample_id_col in history_columns:
            sample_id_col += "_"
    keys = [sample_id_col, timestamp_col]
    roles = resolve_covariates(covariates, feature_columns, target_features)
    known = [column for column, item in roles.items() if item["role"] == "known"]
    numeric = set(target_features) | {column for column, item in roles.items() if item["kind"] == "numeric"}
    _ask_open_readings(accounts, timestamp_col, numeric)
    context = _normalize(history[context_columns], keys, numeric, "History", single_series)
    _validate_static(context, sample_id_col, roles)
    offset = _cadence(context, sample_id_col, timestamp_col, frequency)
    origins = context.groupby(sample_id_col, sort=False)[timestamp_col].last()
    future_columns = source_keys + known
    if future is None and known:
        raise refusal(
            ValueError("A future table is required for declared known covariates"),
            "FUTURE_COVARIATES_MISSING",
            variant="rerun",
            details={"columns": [str(name) for name in known[:5]], "columns_total": len(known)},
            message="Required known covariates have no future table.",
        )
    supplied_future = future is not None
    if supplied_future:
        _check_future_columns(future, history_columns, target_features, future_columns)
        if read_future is not None:
            future = read_future(future)
        future = _normalize(future[future_columns], keys, numeric, "Future", single_series)
        sizes = future.groupby(sample_id_col, sort=False).size()
        if single_series:
            sizes = sizes.reindex(origins.index, fill_value=0)
        missing, extra = origins.index.difference(sizes.index), sizes.index.difference(origins.index)
        if len(missing) or len(extra):
            found = [
                f"{len(names)} {kind} ({', '.join(str(name)[:40] for name in names[:3])}{', ...' if len(names) > 3 else ''})"
                for kind, names in (("missing", missing), ("extra", extra))
                if len(names)
            ]
            raise refusal(
                ValueError(
                    f"Future must cover the same entities as history, which has {len(origins)}: {' and '.join(found)}"
                ),
                "FUTURE_TABLE_MISMATCH",
                variant="replace_table" if len(missing) else "leave_out",
                details={
                    "check": "entities",
                    "missing_entities": [str(name)[:128] for name in missing[:20]],
                    "missing_entities_total": len(missing),
                    "extra_entities": [str(name)[:128] for name in extra[:20]],
                    "extra_entities_total": len(extra),
                },
                message="The future entity set differs from history.",
            )
        if len(uneven := sizes[sizes.ne(n_pred_steps)]):
            per, where = ("", "it") if single_series else (" per entity", str(uneven.index[0])[:40])
            raise refusal(
                ValueError(f"Future must have exactly {n_pred_steps} rows{per}, and {where} has {uneven.iloc[0]}"),
                "FUTURE_TABLE_MISMATCH",
                variant="replace_table",
                details={
                    "check": "horizon",
                    "expected_rows": n_pred_steps,
                    "actual_rows": int(uneven.iloc[0]),
                    **({} if single_series else {"entity": str(uneven.index[0])[:128]}),
                },
                message="The future row count differs from the horizon.",
            )
    else:
        enforce_limit(
            len(origins) * n_pred_steps * len(keys),
            MAX_SOURCE_CELLS,
            "Generated future grid",
            "cells",
            "Use a shorter forecast horizon or process smaller groups of entities",
            budget="source_cells",
        )
        future = origins.index.repeat(n_pred_steps).to_frame(index=False)

    try:
        positions = future.groupby(sample_id_col, sort=False).cumcount()
        last_timestamps = future[sample_id_col].map(origins)
        if isinstance(offset, Tick):
            offsets = pd.timedelta_range(start=pd.Timedelta(offset), periods=n_pred_steps, freq=offset)
            expected = last_timestamps + offsets.take(positions.to_numpy())
        else:
            expected = pd.Series(
                (last + (position + 1) * offset for last, position in zip(last_timestamps, positions)),
                index=future.index,
                dtype=origins.dtype,
            )
    except (ValueError, OverflowError) as error:
        raise refusal(
            ValueError("The forecast horizon exceeds the supported timestamp range"),
            "FREQUENCY_INVALID",
            variant="rerun",
            details={"field": "forecast_horizon"},
            message="The forecast grid exceeds the supported timestamp range.",
        ) from error
    if not supplied_future:
        future[timestamp_col] = expected
    elif (off := future[timestamp_col].ne(expected).to_numpy()).any():
        row = off.argmax()
        entity, given, due = str(future[sample_id_col].iloc[row]), future[timestamp_col].iloc[row], expected.iloc[row]
        where = "" if single_series else f" for {entity[:40]}"
        raise refusal(
            ValueError(
                f"Future timestamps must continue each entity's history grid: {due.isoformat()} is due{where}, and the "
                f"table has {given.isoformat()}"
            ),
            "CLOCK_CADENCE_MISMATCH",
            variant="future_grid",
            details={
                "check": "future_grid",
                "column": timestamp_col,
                **({} if single_series else {"entity": entity[:128]}),
                "expected_time": due.isoformat(),
                "actual_time": given.isoformat(),
            },
            message="Future timestamps do not continue the history grid.",
        )
    return context, future, roles, offset


def validate_future_covariates(
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    *,
    sample_id_col: str | None = None,
    timestamp_col: str,
    feature_columns: list[str],
    target_features: list[str],
    n_pred_steps: int,
    covariates: dict | None = None,
    frequency: str | None = None,
) -> pd.DataFrame:
    """Return a validated future grid ordered by entity and UTC timestamp."""
    _, future, _, _ = _prepare_frames(
        history,
        future,
        sample_id_col,
        timestamp_col,
        feature_columns,
        target_features,
        n_pred_steps,
        covariates,
        frequency,
    )
    return future


def _recorded_entity(path, sample_id_col):
    """SAMPLE_ID_COL, or the entity the saved result at PATH records when the caller declares none."""
    from ...derived_sources import input_result

    if sample_id_col is not None or (found := input_result(path)) is None:
        return sample_id_col
    saved = found[1]
    return (saved.get("roles") or {}).get("sample_id_col") or saved.get("sample_id_col")


def _handed_over(path, roles):
    """The verified context of the saved result whose data.csv PATH is, or None for an original source."""
    from ...derived_sources import input_result, result_option
    from ..temporal.time_basis import _derived

    if (found := input_result(path)) is None:
        return None
    root, saved = found
    if Path(path).absolute() != root / "data.csv":
        raise refusal(
            ValueError(f"{path} holds the data of the saved result in {root} under another name."),
            "RESULT_INPUT_UNSUPPORTED",
            variant="result_copy",
            details={"path": str(root), "schema": saved["schema"]},
        )
    return _derived(path, roles, **{result_option(saved): str(root)})


def _read_csv(path, roles=None, context=None, readings=None):
    """The table at PATH, its digest and its column account for ROLES.

    CONTEXT is the verified result the table is the data of: the readings it recorded are not asked again. READINGS
    are readings already declared for the table, as ``inspect_csv`` takes them.
    """
    facts = inspect_csv(
        path,
        _roles=roles,
        _composition=(context or {}).get("composition"),
        _result=context is not None,
        _readings=readings,
    )
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_CSV_BYTES + 1)
    if hashlib.sha256(raw).hexdigest() != facts["sha256"] or file_sha256(path) != facts["sha256"]:
        raise refusal(
            ValueError("Source changed while reading forecasting frames"),
            "SOURCE_CHANGED",
            variant="during_read",
            message="The source changed before the local read completed.",
            details={"check": "during_read", "stage": "forecast_frames"},
        )
    frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig", engine="python")
    return frame, facts["sha256"], facts["column_account"]


def _reading_open(path, columns):
    return refusal(
        ValueError(
            f"The future table {path} needs a reading of {', '.join(map(repr, columns))} that the history did not "
            "record. Compose it with ai4ts-cli data compose, declaring that reading, and pass the composition's "
            "data.csv as the future table."
        ),
        "FUTURE_TABLE_MISMATCH",
        variant="reading_open",
        details={"check": "reading", "columns": [str(name) for name in columns[:5]], "columns_total": len(columns)},
        message="The future table needs a reading the history did not record.",
    )


def _read_by(cells, rule):
    """CELLS as RULE reads them, or None when a cell does not fit it."""
    try:
        return [value_readings.apply(cell, rule) for cell in cells]
    except ValueError:
        return None


def _planned_composition(history_csv, reference):
    """The receipt of the composition HISTORY_CSV is the data of, or None when it is no composition.

    REFERENCE is the history plan's verified binding of its result (``temporal_result``): the receipt and the data are
    read only with the bytes the plan verified, so a finished analysis does not replay the original sources. Without
    one, a composition's own data.csv is verified by replay.
    """
    from ...derived_sources import _bound_receipt, input_result
    from .composition import SCHEMA

    def recorded(saved):
        return saved.get("schema") == SCHEMA or (
            saved.get("schema") == "timeseries-entity-selection-v1" and "sources" in saved
        )

    if reference is None:
        found = input_result(history_csv)
        if found is None or not recorded(found[1]):
            return None
        return _handed_over(history_csv, None)["composition"]
    saved = _bound_receipt(history_csv, reference)
    return saved if recorded(saved) else None


def _inherited_readings(history_clock, known, composition):
    """The zone, clock rule and value rules an original future table inherits from its history (A1).

    A composed history gives the zone and clock rule it recorded, and its readings of the KNOWN covariates; the clock
    rule is kept only where it reads the future (``_read_future``). Otherwise naive future times are read as the
    history read its own: as UTC only when the history's clock, the cells HISTORY_CLOCK returns, is naive.
    """
    if composition is not None:
        rules = {name: item for name, item in (composition.get("value_readings") or {}).items() if name in known}
        return composition.get("timezone"), composition.get("timestamp_rule"), rules
    return (None if formats.aware(history_clock()).any() else "UTC"), None, {}


def _reads_clock(cells, rule):
    """Whether RULE reads every written cell of CELLS, each on its own, as the inherited clock is applied.

    Any epoch unit parses whole numbers, so a recorded unit gives way to a competing candidate reading of the cells,
    such as another unit: those cells stay open. Whole numbers no reading proposes, such as dates outside the
    candidates' window or signed and decimal spellings, keep the recorded unit. The column is parsed at once first;
    cells written with different offsets parse only one by one.
    """
    if cells is None:
        return False
    written = cells[cells.str.strip().ne("")]
    if "epoch_unit" in rule and (candidates := formats.candidate_rules(written)) and rule not in candidates:
        return False
    try:
        formats.parse(written, rule)
        return True
    except (ValueError, TypeError, OverflowError):
        pass
    try:
        for cell in written:
            formats.parse([cell], rule)
    except (ValueError, TypeError, OverflowError):
        return False
    return True


def _read_future(future_csv, roles, context, rule):
    """FUTURE_CSV as admitted and accounted, with the inherited clock RULE where it reads every written clock cell.

    The table is read once with RULE, within the source bounds. A rule that does not fit is not inherited: the table
    is read again without it, so its clock is read, or asked about, as written. Returns the frame, its digest, its
    account, the questions its read collected, and the clock rule kept.
    """
    with decisions.collecting() as own:
        frame, sha256, account = _read_csv(future_csv, roles, context, {"timestamp_rule": rule} if rule else None)
    if rule is not None and not _reads_clock(frame.get(roles["timestamp_col"]), rule):
        rule = None
        with decisions.collecting() as own:
            frame, sha256, account = _read_csv(future_csv, roles, context)
    return frame, sha256, account, own, rule


def _still_open(frame, account, numeric, rules):
    """The columns whose reading ACCOUNT asked about and no inherited rule in RULES answers.

    A recorded reading answers the question about one of the NUMERIC columns only when it reads the cells as one of
    the question's candidate readings does, so a code the history never saw stays open.
    """
    from ..contracts.entries import READING_QUESTIONS

    asked = {
        item.get("details", {}).get("column") for item in account["decisions"] if item["reason"] in READING_QUESTIONS
    }
    for name in set(numeric).intersection(asked, rules):
        inherited = _read_by(frame[name], rules[name])
        if inherited is not None and inherited in [
            _read_by(frame[name], candidate) for candidate in value_readings.candidate_rules(frame[name])
        ]:
            asked.discard(name)
    return asked


def _apply_inherited(frame, future_csv, clock, zone, rule, rules):
    """FRAME with its clock in UTC and the inherited value RULES applied; a cell they do not read stays open."""
    from zoneinfo import ZoneInfo

    from .composition import _normalize_timestamp

    zone = ZoneInfo(zone) if zone else None
    for name, how in [
        (clock, lambda cell: _normalize_timestamp(cell, zone, rule) if cell.strip() else cell),  # empty: grid check
        *((name, lambda cell, item=item: value_readings.apply(cell, item)) for name, item in rules.items()),
    ]:
        if name in frame:
            try:
                frame[name] = frame[name].map(how)
            except ValueError as error:
                raise _reading_open(future_csv, [name]) from error
    return frame


def read_live_future(history_csv, future_csv, *, columns, keys, targets, known, numeric, plan=None):
    """The live future table at FUTURE_CSV, as text, read with the readings the history at HISTORY_CSV recorded (A1).

    COLUMNS are the history's columns; KEYS the entity column (or None) and the clock; KNOWN the known covariates, of
    which NUMERIC are read as numbers. PLAN is the history's verified plan, whose result binding authenticates a
    composed history's receipt. A saved result given as the future is verified and read as it recorded. An original
    future inherits a composed history's clock reading, and reads naive times as the history read its own: in the
    composition's zone, or as UTC when the history's clock is naive. A covariate's recorded reading answers the
    future's question about that column only when it reads the future's cells as one of the question's candidate
    readings does, so a code the history never saw stays open. A table whose columns are refused keeps that refusal;
    otherwise an open reading is refused, never asked: the future is composed first and handed over as its result.
    Returns the frame, with an original future's clock in UTC, and the future's digest.
    """
    sample_id_col, clock = keys
    roles = {"sample_id_col": sample_id_col, "timestamp_col": clock, "feature_cols": list(known)}
    context = _handed_over(future_csv, roles if known else None)
    reference = (plan or {}).get("temporal_result")
    # The history its plan verified is checked whatever the future is; its readings apply to an original future only.
    composition = _planned_composition(history_csv, reference) if context is None or reference else None
    zone = rule = None
    rules = {}
    if context is None:

        def history_clock():
            return pd.read_csv(history_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig", usecols=[clock])[
                clock
            ]

        zone, rule, rules = _inherited_readings(history_clock, known, composition)
    # Its questions are refused below, never asked: no caller of the live future answers a question.
    frame, sha256, account, _, rule = _read_future(future_csv, roles, context, rule)
    _check_future_columns(frame, columns, targets, [name for name in keys if name] + list(known))
    asked = _still_open(frame, account, numeric, rules)
    if open_columns := [name for name in (clock, *numeric) if name in asked]:
        raise _reading_open(future_csv, open_columns)
    if context is not None:
        return frame, sha256
    return _apply_inherited(frame, future_csv, clock, zone, rule, rules), sha256


def export_tsfm_frames(
    history_csv: str | Path,
    output: str | Path,
    *,
    sample_id_col: str | None = None,
    timestamp_col: str,
    feature_columns: list[str],
    target_features: list[str],
    n_pred_steps: int,
    covariates: dict | None = None,
    future_csv: str | Path | None = None,
    frequency: str | None = None,
) -> dict:
    """Write validated raw-scale context and future tables with a source-bound manifest."""
    from ..contracts.entries import READING_QUESTIONS

    # Saved results are handed over: verified, and read as they recorded their entity and values (A6).
    sample_id_col = _recorded_entity(history_csv, sample_id_col)
    keys = {"sample_id_col": sample_id_col, "timestamp_col": timestamp_col}
    history_roles = {**keys, "feature_cols": feature_columns}
    handed = _handed_over(history_csv, history_roles)
    history, source_sha, account = _read_csv(history_csv, history_roles, handed)
    accounts = [("--input", account, None)]
    future = future_sha = inherit = None
    if future_csv is not None:
        # The future holds the known covariates only: its result is checked against them, never against the targets.
        declared = covariates if isinstance(covariates, dict) else {}
        known = [name for name, item in declared.items() if isinstance(item, dict) and item.get("role") == "known"]
        future_roles = {**keys, "feature_cols": known}
        context = _handed_over(future_csv, future_roles if known else None)
        rule, rules = None, {}
        if context is None:  # an original future reads as the history recorded, as the live future does
            zone, rule, rules = _inherited_readings(
                lambda: history.get(timestamp_col, pd.Series(dtype=str)), known, (handed or {}).get("composition")
            )
        # The future's own questions are collected apart from the history's about the same columns.
        future, future_sha, account, own, rule = _read_future(future_csv, future_roles, context, rule)
        if context is None:
            numeric = [name for name in known if declared[name].get("kind") == "numeric"]
            # An inherited reading is not asked again; what stays open is asked, and composes the future table.
            asked = _still_open(future, account, numeric, rules)
            account = {
                **account,
                "decisions": [
                    item
                    for item in account["decisions"]
                    if item["reason"] not in READING_QUESTIONS or item.get("details", {}).get("column") in asked
                ],
            }
            # Applied once the tables' columns and their open readings have been checked, as without inheritance.
            inherit = partial(
                _apply_inherited, future_csv=future_csv, clock=timestamp_col, zone=zone, rule=rule, rules=rules
            )
        accounts.append(("--future", account, own))
    context, future, roles, offset = _prepare_frames(
        history,
        future,
        sample_id_col,
        timestamp_col,
        feature_columns,
        target_features,
        n_pred_steps,
        covariates,
        frequency,
        accounts,
        read_future=inherit,
    )
    consequences = [
        {"dropped_rows": 0},
        {"unselected_context_columns": [column for column in history if column not in context]},
        {"ordering": "entity_and_utc_timestamp"},
    ]
    if future_csv is None:
        consequences.append({"generated_future_rows": len(future)})
    entity_col = context.columns[0]
    if sample_id_col is None:
        consequences.append({"generated_entity_id": {"column": entity_col, "value": _SINGLE_ENTITY_ID}})
    manifest = {
        "schema": "ai4ts-tsfm-frames-v1",
        "status": "success",
        "sample_id_col": entity_col,
        "timestamp_col": timestamp_col,
        "feature_columns": feature_columns,
        "target_features": target_features,
        "covariates": roles,
        "covariates_sha256": state_sha256(roles),
        "n_pred_steps": n_pred_steps,
        "frequency": _frequency_alias(offset),
        "time_basis": "regular_timestamp",
        "timezone": "UTC",
        "source_sha256": source_sha,
        "future_source_sha256": future_sha,
        "consequences": consequences,
    }
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    try:
        context.to_csv(root / "context.csv", index=False, mode="x")
        future.to_csv(root / "future.csv", index=False, mode="x")
        manifest["files"] = {name: file_sha256(root / name) for name in ("context.csv", "future.csv")}
        write_json(root / "manifest.json", manifest)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return manifest
