"""Property tests over the readers' input classes and the default bootstrap block.

The CI profile is deterministic and keeps no example database, so every run checks the same examples. Set
``AI4TS_HYPOTHESIS_PROFILE=explore`` to search more widely; each counterexample found becomes a named case here or in
the reader conformance catalogue.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import math
import os
from datetime import datetime

import pandas as pd
from hypothesis import example, given, settings
from hypothesis import strategies as st

from ai4ts.data_protocols.preparation import values
from ai4ts.data_protocols.temporal import formats
from ai4ts.evaluation.bootstrap import MIN_BLOCKS, _cube_root, default_block

settings.register_profile("ci", derandomize=True, database=None, max_examples=200, deadline=None)
settings.register_profile("explore", database=None, max_examples=5000, deadline=None)
settings.load_profile(os.environ.get("AI4TS_HYPOTHESIS_PROFILE", "ci"))

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=4),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3),
    max_leaves=8,
)
SEPARATORS = st.sampled_from([",", ".", "'", "_", "/", " ", "\u00a0", "\u202f", "\u2009", "-", "+"])
RULES = st.fixed_dictionaries(
    {},
    optional={
        "missing": st.lists(st.text(min_size=1, max_size=5).filter(str.strip), max_size=3),
        "thousands": SEPARATORS,
        "decimal": SEPARATORS,
    },
)
CELLS = st.one_of(
    st.text(max_size=12),
    st.floats(allow_nan=True, allow_infinity=True).map(repr),
    st.integers().map(str),
    st.sampled_from(["inf", "-Infinity", "NAN", "nan", "1_000", "1 234", "1,234.5", "-999", "", "  "]),
)


def typed(error, reason):
    return isinstance(error, ValueError) and getattr(error, "reason", None) == reason


@given(JSON)
@example({"missing": "-999"})
@example({"thousands": " ", "decimal": " "})
def test_any_declared_reading_is_valid_or_a_typed_refusal(declared):
    try:
        values.validate(declared)
    except ValueError as error:
        assert typed(error, "VALUE_READING_INVALID"), error


@given(RULES, CELLS)
def test_a_cell_reads_as_a_plain_number_missing_or_a_typed_refusal(rule, cell):
    try:
        rule = values.validate(rule)
    except ValueError:
        return  # declarations are covered above
    try:
        read = values.apply(cell, rule)
    except ValueError as error:
        assert typed(error, "MEASUREMENT_UNREADABLE"), error
        return
    assert read == "" or values._PLAIN.match(read), (cell, rule, read)


@given(
    st.integers(min_value=0, max_value=10**12),
    st.text(alphabet="0123456789", min_size=1, max_size=6),
    st.sampled_from([(",", "."), (".", ","), (" ", ","), ("\u00a0", ","), ("'", "."), ("\u202f", ",")]),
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


@given(st.lists(st.sampled_from(["1", "-2.5", "inf", "-inf", "Infinity", "NaN", "", "NA"]), min_size=1, max_size=30))
def test_infinite_cells_are_counted_only_in_columns_read_as_numbers(cells):
    frame = pd.DataFrame({"v": cells, "note": [*cells[:-1], "text"]})
    counts = values.non_finite(frame)
    infinite = sum(cell.lower().lstrip("+-") in ("inf", "infinity") for cell in cells)
    assert counts.get("v", 0) == infinite
    assert "note" not in counts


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


OFFSETS = st.sampled_from(["", "Z", "z", "+00:00", "-05:30", "+0800", "+08", " +01:00"])


@given(TIMES, st.sampled_from(["%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"]), OFFSETS)
def test_a_timestamp_is_aware_exactly_when_pandas_reads_an_offset(moment, fmt, offset):
    text = moment.strftime(fmt) + ("" if fmt == "%Y-%m-%d" else offset)
    assert bool(formats.aware([text])[0]) == (pd.Timestamp(text).tzinfo is not None), text


@given(st.integers(min_value=1, max_value=10**9))
def test_the_cube_root_is_exact(n):
    k = _cube_root(n)
    assert k**3 >= n and (k == 1 or (k - 1) ** 3 < n)


@given(
    st.integers(min_value=1, max_value=10**7),
    st.integers(min_value=1, max_value=10**4),
    st.none() | st.integers(min_value=1, max_value=10**4),
)
@example(27, 1, None)
@example(1752, 24, 24)
def test_the_default_block_keeps_the_dependence_and_whole_seasons(span, floor, season):
    length, rule = default_block(span, floor, season)
    assert length >= floor and length >= _cube_root(span)
    assert rule == {"origin": "default", "span": span, "floor": floor, "season": season}
    base = max(floor, _cube_root(span))
    if length != base:
        assert season and length % season == 0 and length - base < season and span // length >= MIN_BLOCKS
    assert math.ceil(span ** (1 / 3)) - 1 <= _cube_root(span) <= math.ceil(span ** (1 / 3)) + 1
