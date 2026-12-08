"""Read a column's cells by one recorded rule, and infer candidate rules from the cells themselves."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import re

import pandas as pd

from ...refusals import refusal

BOOLEAN_PAIRS = (("yes", "no"), ("true", "false"), ("y", "n"), ("t", "f"), ("on", "off"))
# Simplest first: a reading that converts every cell like an earlier one adds no choice and is dropped.
SEPARATED = ({"thousands": ",", "decimal": "."}, {"decimal": ","}, {"thousands": ".", "decimal": ","})
# Plain numbers include the non-finite spellings pandas reads as floats; they are values, not missing codes.
_PLAIN = re.compile(r"^[+-]?((\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|inf|infinity|nan)$", re.IGNORECASE)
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
    median = numbers.median()
    spread = (numbers - median).abs().median() or numbers.std() or 1.0
    counts = numbers.value_counts()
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
    for true, false in BOOLEAN_PAIRS:
        if lowered == {true, false}:
            values = present.unique().tolist()
            return [
                {
                    "boolean": {
                        "true": sorted(v for v in values if v.lower() == true),
                        "false": sorted(v for v in values if v.lower() == false),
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


def question(name, raw, rules, *, run="compose"):
    """The question that records how measurement column NAME is read, answered by the command RUN.

    Returns the display text and the structured question. Every reader asks it in these words.
    """
    from ..contracts import entries

    readings = [f"{describe(rule)} ({evidence(raw, rule)})" for rule in rules]
    lead = (
        f"Values in {name!r} need a declared reading: " if len(rules) == 1 else f"How should {name!r} be read? It fits "
    )
    text = (
        lead
        + "; or ".join(readings)
        + f". Record it in a readings file (JSON: column to reading) for `{READING_COMMANDS[run]} --readings FILE`."
    )
    choices = [
        entries.option(
            rule,
            label=describe(rule),
            evidence=evidence(raw, rule),
            run=run,
            set={"reading": [name, json.dumps(rule, sort_keys=True)]},
        )
        for rule in rules
    ]
    why = "Cells are read by one recorded rule; the rule decides which cells are numbers and which are missing."
    return text, entries.ask(
        "VALUE_READING_UNDECLARED", text, why, target=name, details={"column": name}, choices=choices
    )
