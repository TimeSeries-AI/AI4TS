"""Structural hints the column account gives without deciding a role: flags, categorical text and counters.

A hint changes a default column's reason and adds one evidence key. It never changes a role, and only a flag or a
categorical column in forecasting is asked about (A4, A5).
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pandas as pd

from ..contracts import entries
from ..preparation import values as value_readings

FLAG_REASON = "Two values, 0 and 1: a label or event flag, or an input."
COUNTER_REASON = (
    "Never decreases except at resets: a cumulative counter or a trend. "
    "If it accumulates, data temporal plan --increments adds its increments."
)
# The most levels a categorical candidate may have, and the fewest times each level recurs on average.
MAX_LEVELS = 50
MIN_RECURRENCE = 5
# Counter evidence: enough steps to see an order, and the bounds of a reset, a correction and their frequency.
MIN_COUNTER_VALUES = 8
RESET_RISES = 10
MIN_RESET_SEGMENT = 8
CATEGORICAL_COVARIATE = {"role": "past", "kind": "categorical"}


def present(raw):
    """The cells of RAW (text) that are not one of the standard missing spellings, stripped."""
    cells = raw.astype(str).str.strip()
    return cells[~cells.isin(value_readings.STANDARD_MISSING)]


def is_flag(raw, rule=None):
    """Whether the column's present cells are exactly 0 and 1, after RULE when one reads them; gaps are allowed."""
    cells = present(raw)
    if rule is not None:
        try:
            cells = cells.map(lambda cell: value_readings.apply(cell, rule))
        except ValueError:
            return False
        cells = cells[cells.ne("")]
    return len(cells) > 0 and set(cells) == {"0", "1"}


def boolean_reason(rule):
    """The default reason of a boolean text column, naming the spellings that read as true and false."""
    spellings = ", ".join([*rule["boolean"]["true"], *rule["boolean"]["false"]])
    return (
        f"Two values read as true and false ({spellings}): a label or event flag, or an input. "
        "Its reading must be declared."
    )


def categorical(raw):
    """Evidence that text RAW holds repeated labels: its levels and the mean run of one value in row order, or None.

    Every level recurs on average at least MIN_RECURRENCE times; free text and identifiers have too many levels.
    """
    cells = present(raw)
    levels = cells.nunique()
    if levels < 2 or levels > min(MAX_LEVELS, len(cells) // MIN_RECURRENCE):
        return None
    runs = int((cells != cells.shift()).sum())
    return {"levels": int(levels), "mean_run": round(len(cells) / runs, 1)}


def categorical_reason(evidence, clocked):
    """The default reason of a categorical candidate. Without a clock, long runs may be stacked series instead."""
    lead = f"Text with {evidence['levels']} repeated values: a categorical input, a label or metadata"
    if not clocked and evidence["mean_run"] >= 10:
        lead += ", or, held in long runs, the entity of stacked series"
    return lead + ". Declare it to use it."


def _counter(values):
    """(resets, corrections) when VALUES, in time order, never decrease except at resets and small corrections."""
    if len(values) < MIN_COUNTER_VALUES or len(np.unique(values)) < 3:
        return None
    steps = np.diff(values)
    rises = steps[steps > 0]
    if len(rises) < 3 or np.allclose(rises, rises[0]):
        return None  # equal rises: an index, a clock part or a cyclic counter
    rise, floor = float(np.median(rises)), float(values.min())
    falls = np.flatnonzero(steps < 0)
    resets = [
        i for i in falls if values[i + 1] <= floor + RESET_RISES * rise and steps[i] <= -0.5 * (values[i] - floor)
    ]
    corrections = [i for i in falls if i not in resets and -steps[i] <= RESET_RISES * rise]
    if len(resets) + len(corrections) < len(falls) or len(corrections) > max(2, 0.02 * len(steps)):
        return None
    if resets and np.median(np.diff([-1, *resets, len(values) - 1])) < MIN_RESET_SEGMENT:
        return None
    return len(resets), len(corrections)


def counter(numbers, groups, order):
    """Evidence that NUMBERS never decrease except at rare resets and small corrections, in each group's ORDER.

    GROUPS holds the row positions of each entity, each already in time order. ORDER says what orders them:
    ``time`` for a clock, ``rows`` for positions declared to stand in for time. None when any group falls otherwise.
    """
    resets = corrections = 0
    seen = False
    for rows in groups:
        values = numbers.iloc[rows].dropna().to_numpy(dtype=float)
        if len(values) < MIN_COUNTER_VALUES:
            continue
        found = _counter(values)
        if found is None:
            return None
        seen = True
        resets, corrections = resets + found[0], corrections + found[1]
    return {"resets": resets, "corrections": corrections, "order": order} if seen else None


def time_groups(clock, entity, rows):
    """Row positions of each entity in time order, or in row order when CLOCK is None; None when time repeats."""
    frame = pd.DataFrame({"entity": entity.to_numpy() if entity is not None else 0}, index=range(rows))
    if clock is not None:
        frame["time"] = clock.to_numpy()
        if frame.duplicated(["entity", "time"]).any():
            return None
        frame = frame.sort_values(["entity", "time"], kind="stable")
    return [group.index.to_numpy() for _, group in frame.groupby("entity", sort=False)]


def reducer_text(counters):
    """The words REDUCERS_UNDECLARED adds for each counter among the selected features."""
    return " ".join(f"{name} never decreases: last keeps its level; sum adds its levels." for name in counters)


def categorical_question(name, levels, *, inputs):
    """CATEGORICAL_INPUT_UNDECLARED for column NAME in forecasting: its display text and structured question.

    INPUTS are the feature columns the plan uses with NAME among them: the declared features, or the inferred ones
    and every text column still undecided.
    """
    others = [column for column in inputs if column != name]
    rule = json.dumps(CATEGORICAL_COVARIATE, sort_keys=True)
    # Each choice states the whole input list: the answer's command carries neither choice's settings.
    past = {"features": ",".join(inputs), "covariate": [name, rule]}
    leave = {"set": {"features": ",".join(others)}} if others else {"supply": "features", "value_type": "string"}
    text = (
        f"Is {name!r} a categorical input (a covariate), or left out? Its {levels} repeated text values are an "
        "input only as a declared categorical covariate, which AI4TS target-encodes on training rows. A known-future "
        f"or static covariate needs evidence: declare it yourself with --covariate {name} RULE."
    )
    return text, entries.ask(
        "CATEGORICAL_INPUT_UNDECLARED",
        text,
        "A text column is an input only by declaration; as an input it changes what the model sees.",
        target=name,
        details={"column": name, "levels": levels},
        choices=[
            entries.option("past_input", label="A past categorical input", set=past),
            entries.option("leave_out", label="Leave it out", **leave),
        ],
    )
