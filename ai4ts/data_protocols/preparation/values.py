"""Read a column's cells by one recorded rule, and infer candidate rules from the cells themselves."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import math
import re

import pandas as pd

from ...refusals import refusal

BOOLEAN_PAIRS = (("yes", "no"), ("true", "false"), ("y", "n"), ("t", "f"), ("on", "off"))
# One side of the vocabulary: a spelling of any pair reads with that side, so mixed spellings keep their polarity.
BOOLEAN_TRUE = frozenset(true for true, _ in BOOLEAN_PAIRS)
BOOLEAN_FALSE = frozenset(false for _, false in BOOLEAN_PAIRS)
# Simplest first: a reading that converts every cell like an earlier one adds no choice and is dropped.
SEPARATED = ({"thousands": ",", "decimal": "."}, {"decimal": ","}, {"thousands": ".", "decimal": ","})
# Plain numbers are the spellings pandas reads as floats, infinities included (refused later as non-finite). Its
# nan spellings are STANDARD_MISSING; any other spelling of nan is a token to ask about.
_PLAIN = re.compile(r"^[+-]?((\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|inf|infinity)$", re.IGNORECASE)
# A thousands separator may be a grouping space (1 234); a decimal separator may not.
GROUPING_SPACES = (" ", "\u00a0", "\u2009", "\u202f")
RULE_KEYS = {"missing", "thousands", "decimal", "boolean"}
# pandas reads these as missing by default, and so does every AI4TS reader; they need no declaration.
STANDARD_MISSING = {
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
}


def _number(text, thousands=None, decimal="."):
    """Rewrite one separated number as a plain decimal string, or return None when it does not fit."""
    group = rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+" if thousands else None
    whole = rf"(?:{group}|\d+)" if group else r"\d+"
    match = re.fullmatch(rf"([+-]?)({whole})(?:{re.escape(decimal)}(\d+))?", text)
    if match is None:
        return None
    digits = match[2].replace(thousands, "") if thousands else match[2]
    return match[1] + digits + (f".{match[3]}" if match[3] else "")


def _sentinels(present):
    """Repeated values far outside the bulk that look like codes (all nines, or -999 and below)."""
    numbers = present.astype(float)
    finite = numbers[numbers.abs() != float("inf")]  # infinities are refused as non-finite, never codes
    median = finite.median()
    spread = (finite - median).abs().median() or finite.std() or 1.0
    counts = finite.value_counts()
    coded = [
        value
        for value, count in counts.items()
        if count >= 3
        and abs(value - median) > 10 * spread
        and value == int(value)
        and (str(int(abs(value))).strip("9") == "" or value <= -999)
    ]
    return sorted(present[numbers.isin(coded)].unique().tolist())


def candidate_rules(raw):
    """Every reading under which all non-empty cells become numbers, booleans or declared missing values."""
    stripped = raw.astype(str).str.strip()
    present = stripped[~stripped.isin(STANDARD_MISSING)]
    if present.empty:
        return []
    plain = present.str.match(_PLAIN)
    if plain.all():
        codes = _sentinels(present)
        return [{"missing": codes}] if codes else []
    lowered = set(present.str.lower())
    # Every spelling on one side of the vocabulary, both sides present: one reading lists every spelling as written.
    # A word mixed with 1/0, or outside the vocabulary (open/closed), has no polarity to read.
    if lowered <= BOOLEAN_TRUE | BOOLEAN_FALSE and lowered & BOOLEAN_TRUE and lowered & BOOLEAN_FALSE:
        values = present.unique().tolist()
        return [
            {
                "boolean": {
                    "true": sorted(v for v in values if v.lower() in BOOLEAN_TRUE),
                    "false": sorted(v for v in values if v.lower() in BOOLEAN_FALSE),
                }
            }
        ]
    rules, seen = [], []
    for rule in SEPARATED:
        converted = present.map(lambda text, rule=rule: _number(text, rule.get("thousands"), rule["decimal"]))
        tokens = sorted(present[converted.isna()].unique().tolist())
        usable = converted.notna().mean() >= 0.5 and len(tokens) <= 3 and all(_token(token) for token in tokens)
        if usable and not plain[converted.notna()].all() and converted.tolist() not in seen:
            seen.append(converted.tolist())
            rules.append({**rule, **({"missing": tokens} if tokens else {})})
    if not rules:
        tokens = sorted(present[~plain].unique().tolist())
        if plain.mean() >= 0.5 and len(tokens) <= 3 and all(_token(token) for token in tokens):
            rules.append({"missing": tokens})
    return rules


def _token(text):
    return len(text) <= 4 and not any(character.isdigit() for character in text)


def validate(rule):
    if not isinstance(rule, dict) or not rule or set(rule) - RULE_KEYS:
        raise refusal(
            ValueError(f"A value reading uses only {', '.join(sorted(RULE_KEYS))}; got {rule!r}"),
            "VALUE_READING_INVALID",
            variant="recover",
            details={"field": "reading", "allowed": sorted(RULE_KEYS), "allowed_total": len(RULE_KEYS)},
            message="The measurement reading declaration is invalid.",
        )

    def strings(value, empty=False):
        return (
            isinstance(value, list)
            and (empty or bool(value))
            and all(isinstance(item, str) and item.strip() for item in value)
        )

    def separator(value, spaces=()):
        return (
            isinstance(value, str)
            and len(value) == 1
            and not value.isalnum()
            and (not value.isspace() or value in spaces)
        )

    boolean = rule.get("boolean", {"true": ["1"], "false": ["0"]})
    wrong = [
        field
        for field, fits in (
            # An empty list declares that the column has no codes: its -999 cells are real values.
            ("missing", "missing" not in rule or strings(rule["missing"], empty=True)),
            ("thousands", "thousands" not in rule or separator(rule["thousands"], GROUPING_SPACES)),
            ("decimal", "decimal" not in rule or separator(rule["decimal"])),
            (
                "boolean",
                isinstance(boolean, dict)
                and set(boolean) == {"true", "false"}
                and strings(boolean["true"])
                and strings(boolean["false"])
                and not set(boolean["true"]) & set(boolean["false"]),
            ),
        )
        if not fits
    ]
    if not wrong and "thousands" in rule and rule["thousands"] == rule.get("decimal", "."):
        wrong = ["thousands"]
    if wrong:
        # A string where a list belongs would be matched by substring: "9" would read as the missing "-999".
        raise refusal(
            ValueError(
                f"Value reading field {wrong[0]!r} is malformed: missing is a list of codes, thousands and decimal are"
                " single separator characters, boolean maps true and false to distinct lists of labels."
            ),
            "VALUE_READING_INVALID",
            variant="recover",
            details={"field": wrong[0]},
            message="The measurement reading declaration is invalid.",
        )
    if "boolean" in rule and set(rule) - {"boolean", "missing"}:
        raise refusal(
            ValueError("A boolean reading cannot also declare number separators"),
            "VALUE_READING_INVALID",
            variant="recover",
            details={"field": "boolean"},
            message="Boolean and numeric separator readings conflict.",
        )
    return rule


def apply(cell, rule):
    """Read one cell by its column's rule. A cell that does not fit raises instead of being guessed."""
    text = cell.strip()
    if text in STANDARD_MISSING or text in rule.get("missing", ()):
        return ""
    if "boolean" in rule:
        for label, value in (("true", "1"), ("false", "0")):
            if text in rule["boolean"][label]:
                return value
        raise refusal(
            ValueError(f"{cell!r} is neither a declared true nor false value"),
            "MEASUREMENT_UNREADABLE",
            variant="recover",
            details={"reading": "boolean"},
            message="The cell does not match the declared boolean reading.",
        )
    if "thousands" in rule or "decimal" in rule:
        number = _number(text, rule.get("thousands"), rule.get("decimal", "."))
        if number is None:
            raise refusal(
                ValueError(f"{cell!r} does not fit the declared number separators"),
                "MEASUREMENT_UNREADABLE",
                variant="recover",
                details={"reading": "number_separators"},
                message="The cell does not match the declared numeric separators.",
            )
        return number
    if not _PLAIN.match(text):
        raise refusal(
            ValueError(f"{cell!r} is neither a number nor a declared missing value"),
            "MEASUREMENT_UNREADABLE",
            variant="recover",
            details={"reading": "number_or_missing"},
            message="The cell does not match the declared number or missing-value reading.",
        )
    return text


def plain_numbers(cells):
    """CELLS, raw text, read by convention alone: floats, with the standard missing spellings as NaN.

    Infinity is a number by convention. None when any other cell needs a declared reading, such as a separator,
    a boolean word or a token.
    """
    text = pd.Series(cells, dtype=object).map(str).str.strip()  # a NaN, None or <NA> cell spells a standard missing
    missing = text.isin(STANDARD_MISSING)
    if not text[~missing].str.match(_PLAIN).all():
        return None
    return text.where(~missing, "nan").map(float).to_numpy(dtype=float)


def _written_numbers(cells):
    """Which CELLS, stripped text, are numbers as some reading writes them: plain, or with separators."""

    def number(text):
        return bool(_PLAIN.match(text)) or any(
            _number(text, thousands, rule["decimal"]) is not None
            for rule in SEPARATED
            for thousands in (rule.get("thousands"), *GROUPING_SPACES)
        )

    return cells.isin([text for text in cells.unique() if number(text)])


def any_number(cells):
    """Whether any of CELLS, raw text, is written as a number: a column without one is text, not a measurement."""
    return bool(_written_numbers(cells.astype(str).str.strip()).any())


def _infinite(present):
    """Which PRESENT plain-number cells are not finite: an infinity, or a magnitude beyond a float."""
    return present.map(lambda text: math.isinf(float(text))).astype(bool)


def non_finite(frame, exclude=()):
    """Non-finite cells of each column of FRAME (raw text) that reads as numbers: every other cell a number or missing.

    Infinity is read by convention and is never a question. A column that holds other text is not a measurement
    read as numbers, so a token there is left to the reading questions.
    """
    counts = {}
    for name in frame.columns:
        if name in exclude:
            continue
        cells = frame[name].astype(str).str.strip()
        present = cells[~cells.isin(STANDARD_MISSING)]
        if len(present) and present.str.match(_PLAIN).all() and (count := int(_infinite(present).sum())):
            counts[str(name)] = count
    return counts


def _spellings(cells):
    """The distinct spellings of CELLS that fit a refusal's details, and how many there are."""
    distinct = sorted(set(cells))
    return {"spellings": [text for text in distinct if len(text) <= 64][:8], "spellings_total": len(distinct)}


def refuse_words(column, cells):
    """Refuse COLUMN when some of its CELLS are numbers and others are words: a measurement with a reading open.

    A column without any number is text, which the caller answers.
    """
    cells = pd.Series(cells, dtype=object).dropna().astype(str).str.strip()
    cells = cells[~cells.isin(STANDARD_MISSING)]
    numbers = _written_numbers(cells)
    if not numbers.any() or numbers.all():
        return
    raise refusal(
        ValueError(f"Feature {column!r} holds numbers and {int((~numbers).sum())} cells that are not numbers."),
        "ARRAY_VALUES_INVALID",
        variant="words",
        details={
            "check": "numeric",
            "column": str(column),
            "count": int((~numbers).sum()),
            **_spellings(cells[~numbers]),
        },
        message="A declared numeric feature holds numbers and words.",
    )


def refuse_non_finite(column, cells, *, source=None):
    """Refuse the measurement COLUMN whose CELLS, as written, read as infinite or overflowing numbers.

    The caller finds the cells by their read values, after any declared reading. Their distinct spellings are
    listed while they fit the details. A merge SOURCE declares its readings in its own --sources entry.
    """
    cells = pd.Series(cells, dtype=object).astype(str).str.strip()
    found = _spellings(cells)
    listed = len(found["spellings"]) == found["spellings_total"]
    variant = "non_finite_source" if source else "non_finite" if listed else "non_finite_unlisted"
    raise refusal(
        ValueError(
            f"Measurement column {column!r}{f' of source {source!r}' if source else ''} holds {len(cells)} infinite "
            "or overflowing values."
        ),
        "ARRAY_VALUES_INVALID",
        variant=variant,
        details={
            "check": "finite",
            "column": str(column),
            **({"source": str(source)} if source else {}),
            "count": len(cells),
            **found,
        },
        message="A measurement column holds infinite or overflowing values.",
    )


def result_readings(features, composition=None):
    """Readings of a verified result's measurement cells: read once upstream, they are plain numbers or empty.

    A composition read only the columns it records readings for; every other result read all of its FEATURES.
    With FEATURES None (an account without declared features), every column a composition read is kept.
    """
    read = (composition.get("value_readings") or {}) if composition else (features or ())
    return {name: {"missing": []} for name in read if features is None or name in features}


def describe(rule):
    parts = []
    if "thousands" in rule or "decimal" in rule:
        parts.append(f"thousands {rule.get('thousands', 'none')!r}, decimal {rule.get('decimal', '.')!r}")
    if "boolean" in rule:
        parts.append(f"true {rule['boolean']['true']}, false {rule['boolean']['false']}")
    if rule.get("missing"):
        parts.append(f"missing {rule['missing']}")
    return "; ".join(parts)


def evidence(raw, rule):
    """How many cells become missing, and the value range the reading gives."""
    cells = raw.astype(str).map(lambda cell: apply(cell, rule))
    numbers = pd.to_numeric(cells[cells.ne("")], errors="raise")
    missing = int(cells.eq("").sum() - raw.astype(str).str.strip().eq("").sum())
    return f"{missing} cells become missing; values {numbers.min():g} to {numbers.max():g}"


# The command that takes a recorded reading, by the command name answers use (cli/answers.py).
READING_COMMANDS = {"compose": "ai4ts-cli data compose", "reshape plan": "ai4ts-cli data reshape plan"}


def boolean_reading(rules):
    """The one boolean reading among RULES, the candidates or declarations of one column, or None."""
    found = [rule for rule in rules if "boolean" in rule]
    return found[0] if len(found) == 1 and len(rules) == 1 else None


def question(name, raw, rules, *, run="compose", source=None, settings=None):
    """The question that records how measurement column NAME is read, answered by the command RUN.

    Returns the display text and the structured question. Every reader asks it in these words. merge plan reads it
    from SOURCE's ``readings`` in --sources, which the user edits, so its choices run nothing. SETTINGS are other
    declarations RUN needs to record the reading, such as the clock a plan found but was not given.
    """
    from ..contracts import entries

    merge = run == "merge plan"
    readings = [f"{describe(rule)} ({evidence(raw, rule)})" for rule in rules]
    of = f"{name!r}" + (f" of source {source!r}" if merge else "")
    lead = f"Values in {of} need a declared reading: " if len(rules) == 1 else f"How should {of} be read? It fits "
    where = (
        f"Declare it in the `readings` of source {source!r} in --sources (JSON: column to reading)."
        if merge
        else f"Record it in a readings file (JSON: column to reading) for `{READING_COMMANDS[run]} --readings FILE`."
    )
    choices = [
        entries.option(
            rule,
            label=json.dumps({name: rule}, sort_keys=True) if merge else describe(rule),
            evidence=evidence(raw, rule),
            **(
                {}
                if merge
                else {"run": run, "set": {**(settings or {}), "reading": [name, json.dumps(rule, sort_keys=True)]}}
            ),
        )
        for rule in rules
    ]
    why = "Cells are read by one recorded rule; the rule decides which cells are numbers and which are missing."
    text = lead + "; or ".join(readings) + ". " + where
    return text, entries.ask(
        "VALUE_READING_UNDECLARED",
        text,
        why,
        target="--sources" if merge else name,
        details={"column": name, **({"source": source} if merge else {})},
        choices=choices,
    )
