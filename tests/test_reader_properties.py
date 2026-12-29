"""Property tests over the readers' input classes and the default bootstrap block.

Each property checks a reader against an independent oracle: pandas' own CSV and ISO 8601 readers, Python's float
grammar, or the block rule computed afresh. The CI profile is deterministic and keeps no example database, so every
run checks the same examples. Set ``AI4TS_HYPOTHESIS_PROFILE=explore`` to search more widely; each counterexample
found becomes a named case here or in the reader conformance catalogue.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import io
import os
import tempfile
from datetime import datetime
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from ai4ts.data_protocols.preparation import values
from ai4ts.data_protocols.temporal import formats
from ai4ts.evaluation.bootstrap import MIN_BLOCKS, bootstrap_settings, cube_root, default_block

settings.register_profile("ci", derandomize=True, database=None, max_examples=200, deadline=None)
settings.register_profile("explore", database=None, max_examples=5000, deadline=None)
settings.load_profile(os.environ.get("AI4TS_HYPOTHESIS_PROFILE", "ci"))

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=4),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3),
    max_leaves=8,
)
SEPARATORS = st.sampled_from([",", ".", "'", "_", "/", " ", " ", " ", " ", "-", "+"])
RULES = st.fixed_dictionaries(
    {},
    optional={
        "missing": st.lists(st.text(min_size=1, max_size=5).filter(str.strip), max_size=3),
        "thousands": SEPARATORS,
        "decimal": SEPARATORS,
    },
)
NON_FINITE = ["inf", "-inf", "+inf", "Infinity", "-Infinity", "INF", "1e309", "-1e309", "2E400"]
CELLS = st.one_of(
    st.text(max_size=12),
    st.floats(allow_nan=True, allow_infinity=True).map(repr),
    st.integers().map(str),
    st.sampled_from([*NON_FINITE, "NAN", "nan", "1_000", "1 234", "1,234.5", "-999", "1e308", "", "  "]),
)


def typed(error, reason):
    return isinstance(error, ValueError) and getattr(error, "reason", None) == reason


def is_float(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


@given(JSON)
@example({"missing": "-999"})
@example({"thousands": " ", "decimal": " "})
def test_any_declared_reading_is_valid_or_a_typed_refusal(declared):
    try:
        values.validate(declared)
    except ValueError as error:
        assert typed(error, "VALUE_READING_INVALID"), error


@given(RULES, CELLS)
def test_a_cell_reads_as_a_number_missing_or_a_typed_refusal(rule, cell):
    try:
        rule = values.validate(rule)
    except ValueError:
        return  # declarations are covered above
    try:
        read = values.apply(cell, rule)
    except ValueError as error:
        assert typed(error, "MEASUREMENT_UNREADABLE"), error
        return
    assert read == "" or is_float(read), (cell, rule, read)


@given(
    st.integers(min_value=0, max_value=10**12),
    st.text(alphabet="0123456789", min_size=1, max_size=6),
    st.sampled_from([(",", "."), (".", ","), (" ", ","), (" ", ","), ("'", "."), (" ", ",")]),
    st.booleans(),
)
def test_a_separated_number_reads_back_to_its_value(whole, fraction, separators, negative):
    thousands, decimal = separators
    grouped = f"{whole:,}".replace(",", thousands)
    text = ("-" if negative else "") + grouped + decimal + fraction
    read = values.apply(text, values.validate({"thousands": thousands, "decimal": decimal}))
    assert float(read) == float(("-" if negative else "") + f"{whole}.{fraction}")


@given(st.lists(CELLS, min_size=1, max_size=40))
@example(["inf"] * 5 + ["1"])
@example(["1e309"] * 3 + ["2"])
def test_candidate_readings_never_fail_on_a_column(cells):
    values.candidate_rules(pd.Series(cells, dtype=str))


@pytest.mark.skipif(pd.__version__.startswith("2."), reason="pandas 2 reads a number beyond the float range as text")
@given(st.lists(st.sampled_from([*NON_FINITE, "1", "-2.5", "1e308", "NaN", "", "NA"]), min_size=1, max_size=30))
@example(["1e309", "1"])
def test_non_finite_cells_are_those_pandas_reads_as_infinite(cells):
    """The count a column account reports is what a plan's numeric reading of the same CSV finds infinite."""
    read = pd.read_csv(io.StringIO("v\n" + "".join(f'"{cell}"\n' for cell in cells)), skip_blank_lines=False)["v"]
    expected = int(np.isinf(pd.to_numeric(read, errors="coerce").to_numpy(dtype=float)).sum())
    frame = pd.DataFrame({"v": cells, "note": [*cells[:-1], "text"]})
    assert values.non_finite(frame).get("v", 0) == expected
    assert "note" not in values.non_finite(frame)


TIMES = st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2099, 12, 31))


@given(TIMES, st.sampled_from(formats.FORMATS))
def test_a_declared_clock_format_reads_its_own_output_back(moment, fmt):
    moment = moment.replace(
        microsecond=0,
        second=moment.second if "%S" in fmt else 0,
        minute=moment.minute if "%M" in fmt else 0,
        hour=moment.hour if "%H" in fmt else 0,
    )
    (read,) = formats.parse([moment.strftime(fmt)], {"format": fmt})
    assert read == pd.Timestamp(moment)


@given(JSON)
def test_any_clock_rule_is_judged_without_failing(rule):
    assert formats.valid_rule(rule) in (True, False)


ISO_TIMES = st.sampled_from(
    ["", "T%H", "T%H%M", "T%H%M%S", "T%H:%M", " %H:%M", "  %H:%M:%S", "\t%H:%M", "T%H:%M:%S", "T%H:%M:%S.%f"]
)
OFFSETS = st.sampled_from(["", "Z", "z", "+00:00", "-05:30", "+0800", "+08", " +01:00", "-0000"])


@given(TIMES, ISO_TIMES, OFFSETS)
@example(datetime(2024, 1, 1, 1), "T%H", "Z")
@example(datetime(2024, 1, 1, 1), "T%H%M%S", "+08:00")
@example(datetime(2024, 1, 1, 1), "  %H:%M:%S", "Z")
def test_a_timestamp_is_aware_exactly_when_a_reader_reads_an_offset(moment, time, offset):
    """The strict ISO reader decides where it reads the text; the wider reader analyze plan replays with, elsewhere."""
    text = moment.strftime("%Y-%m-%d" + time) + (offset if time else "")
    try:
        aware = pd.to_datetime(pd.Series([text]), format="ISO8601").dt.tz is not None
    except ValueError:
        try:
            aware = pd.Timestamp(text).tzinfo is not None
        except ValueError:
            assume(False)  # not a timestamp the plans read
    assert bool(formats.aware([text])[0]) == aware, text


@given(st.integers(min_value=1, max_value=10**9))
def test_the_cube_root_is_exact(n):
    k = cube_root(n)
    assert k**3 >= n and (k == 1 or (k - 1) ** 3 < n)


def oracle_block(span, floor, season, stride):
    """The default block computed afresh: the positions that cover the larger of FLOOR and the least k with k**3 steps
    or more in the span, in whole SEASONs when 20 such blocks fit."""
    k = 1
    while k**3 < span * stride:
        k += 1
    base = max(floor, k)
    if season and season > 1:
        rounded = ceil(ceil(base / season) * season / stride)
        if span // rounded >= MIN_BLOCKS:
            return rounded
    return ceil(base / stride)


@given(
    st.integers(min_value=1, max_value=10**6),
    st.integers(min_value=1, max_value=10**3),
    st.none() | st.integers(min_value=1, max_value=10**3),
    st.integers(min_value=1, max_value=100),
)
@example(27, 1, None, 1)
@example(1752, 24, 24, 1)
@example(560, 24, 168, 6)
@example(559, 24, 168, 6)
def test_the_default_block_is_the_rule_and_gives_no_interval_below_20_blocks(span, floor, season, stride):
    length, rule = default_block(span, floor, season, stride)
    assert length == oracle_block(span, floor, season, stride)
    spaced = {} if stride == 1 else {"stride": stride}
    assert rule == {"origin": "default", "span": span * stride, "floor": floor, "season": season, **spaced}
    settings = bootstrap_settings(span, length, 10, 0, rule=rule)
    assert settings["block_count"] == span // length
    assert (settings["scheme"] is None) == ("reason" in settings) == (span // length < MIN_BLOCKS)


# Column hints (A4): a counter or a categorical column is a hint, so it must never fire on what it cannot be.
from ai4ts.data_protocols.profiling import column_hints  # noqa: E402

STEPS = st.integers(min_value=1, max_value=50)


@given(st.integers(min_value=-1000, max_value=1000), STEPS, st.integers(min_value=8, max_value=200))
def test_equal_rises_are_never_a_counter(start, step, length):
    """An index, a clock part or a cyclic counter rises by one step: never a counter hint."""
    series = pd.Series([start + step * i for i in range(length)], dtype=float)
    assert column_hints.counter(series, [np.arange(length)], "time") is None
    period = max(2, length // 3)
    cyclic = pd.Series([start + step * (i % period) for i in range(length)], dtype=float)
    assert column_hints.counter(cyclic, [np.arange(length)], "time") is None


@given(
    st.lists(st.floats(min_value=0.5, max_value=20, allow_nan=False), min_size=8, max_size=120),
    st.integers(min_value=3, max_value=100),
    st.floats(min_value=0.1, max_value=0.9),
)
def test_a_fall_that_is_neither_a_reset_nor_a_correction_is_never_a_counter(rises, at, share):
    """A level that falls by more than ten typical rises, and stays far above its floor, is not a counter."""
    # One early jump keeps the fall far above the floor: by construction it is neither a reset nor a correction.
    levels = 1000.0 + np.cumsum([0.0, 1000.0, *rises])
    at = min(at, len(levels) - 2)
    typical = max(rises)  # no smaller than the median rise, with or without the jump
    levels[at + 1 :] -= 10 * typical * (1 + share) + levels[at + 1] - levels[at]
    assert levels[at] - levels[at + 1] > 10 * typical and levels[at + 1] > levels.min() + 10 * typical
    assert column_hints.counter(pd.Series(levels), [np.arange(len(levels))], "time") is None


@given(st.integers(min_value=10, max_value=200), st.integers(min_value=0, max_value=3))
def test_too_many_levels_are_never_categorical(rows, extra):
    """Free text and identifiers have more than one level in five rows: no categorical hint."""
    levels = rows // column_hints.MIN_RECURRENCE + 1 + extra
    cells = pd.Series([f"v{i % levels}" for i in range(rows)])
    assume(cells.nunique() > rows // column_hints.MIN_RECURRENCE)
    assert column_hints.categorical(cells) is None


CELL_TEXT = st.sampled_from(["1.5", "2", "-3", "", "NaN", "4,5", "-999", "yes", "no", "TRUE", "n"])


@given(st.lists(CELL_TEXT, min_size=10, max_size=120))
def test_a_column_the_value_reader_reads_is_never_categorical_in_the_account(cells):
    """Cells the value reader turns into numbers or booleans are asked about as readings, never hinted as text."""
    assume(values.candidate_rules(pd.Series(cells)) or values.plain_numbers(cells) is not None)
    frame = pd.DataFrame({"time": [f"2024-01-01T{i % 24:02d}:{i // 24:02d}:00Z" for i in range(len(cells))]})
    frame["x"] = cells
    from ai4ts.data_protocols.profiling.column_account import account_columns

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cells.csv"
        frame.to_csv(path, index=False)
        account = account_columns(path, task="forecasting")
    assert "categorical" not in account["columns"]["x"]["evidence"]
