"""User decisions as tsa-cli/1 questions, shared by the library producers and the CLI (standard library only).

A producer asks with ``ask``, which returns the form a saved plan keeps. During one CLI invocation, ``collecting``
also keeps each full question, whose abstract actions the CLI turns into arguments of the invocation that asked.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from . import tsa_cli_core as core

ORIGIN = "ai4ts-cli"

# The full questions of one invocation, with the abstract actions that saved plans never keep (see ask).
_asked = ContextVar("ai4ts_asked_questions", default=None)


def identity(question):
    """Questions are the same when origin, reason and the typed facts in details agree; never by display text."""
    details = json.dumps(question.get("details") or {}, sort_keys=True, ensure_ascii=False, default=str)
    return question["origin"], question["reason"], details


def merge(questions):
    """One question per identity, in first-seen order; distinct choices of duplicates are kept."""
    merged = {}
    for item in questions:
        key = identity(item)
        if key not in merged:
            merged[key] = {**item, **({"choices": list(item["choices"])} if "choices" in item else {})}
            continue
        known = merged[key].setdefault("choices", [])
        values = [json.dumps(choice.get("value"), sort_keys=True, default=str) for choice in known]
        for choice in item.get("choices", ()):
            if json.dumps(choice.get("value"), sort_keys=True, default=str) not in values:
                known.append(choice)
    return list(merged.values())


@contextmanager
def collecting():
    """Collect the full questions that producers ask during one CLI invocation."""
    token = _asked.set({})
    try:
        yield _asked.get()
    finally:
        _asked.reset(token)


# Optional typed loci may be absent. These are the generic questions from
# the reviewed templates, without their unavailable optional clauses.
_GENERIC = {
    "CLOCK_AMBIGUOUS": "Which column defines the analysis clock?",
    "CATEGORICAL_INPUT_UNDECLARED": "Is the text column a categorical input (a covariate), or left out?",
    "CLOCK_UNDECLARED": "Which column defines the clock, or is observation order intended?",
    "DATE_PARTS_UNDECLARED": "Which timezone applies to the date-part columns?",
    "ENTITY_AMBIGUOUS": "Which column identifies the series?",
    "ENTITY_UNDECLARED": "Which entity field separates the series with repeated timestamps?",
    "GRID_FREQUENCY_UNDECLARED": "What frequency and origin should define the regular grid?",
    "JOIN_UNDECLARED": "Should the sources be joined with a left join or an outer join?",
    "LABEL_ROLE_AMBIGUOUS": "Which column is a label/event flag rather than an input?",
    "LAYOUT_KEYS_AMBIGUOUS": "Which candidate layout assigns the entity and variable roles?",
    "METADATA_RETENTION_UNDECLARED": "Which metadata fields should be retained or excluded?",
    "REDUCERS_UNDECLARED": "Which reducer (mean, sum or last) applies to each selected feature?",
    "ROLES_UNDECLARED": "Which columns identify the entity/sample, clock, ordered features and label/targets?",
    "SOURCE_IDENTITY_UNDECLARED": "What entity does each source file represent?",
    "SOURCE_SEGMENTS_AMBIGUOUS": "Do the input files represent segments of one series or distinct entities?",
    "TIMESTAMP_FORMAT_AMBIGUOUS": "Which compatible reading of the timestamp column is correct?",
    "TIMESTAMP_FORMAT_UNDECLARED": "What format or epoch unit should be used to read the timestamp column?",
    "UNTRAINED_SERIES_UNDECLARED": "Some series have no complete training window. Test on them only, or leave them out?",
    "UNIT_AMBIGUOUS": "Do blank-unit records use the declared unit?",
    "VALUE_READING_UNDECLARED": "How should the measurement column be read, including missing values?",
    "VARIABLES_UNDECLARED": "Which measurement variables should be retained, in which order?",
}


def _question_fields(reason, text, why, target, details):
    """Render approved templates only for newly asked questions, using real loci.

    Keep the full actionable names in choices/answers; bounded previews never
    become option values. Missing or oversized optional loci use generic prose.
    """
    entry = core.load_registry(Path(__file__).with_name("reasons.json"))["reasons"].get(reason)
    if not entry or entry["form"] != "question":
        return text, why, details
    values = dict(details or {})
    for key, value in list(values.items()):
        prop = entry["details"]["properties"].get(key, {})
        if isinstance(value, list):
            kept = []
            for item in value[:20]:
                if key == "layouts" and isinstance(item, dict):
                    item = {**item, **{k + "_total": len(v) for k, v in item.items() if isinstance(v, list)}}
                if isinstance(item, str) and (
                    not item
                    or len(item) > prop.get("items", {}).get("maxLength", 256)
                    or len(item.encode("utf-8")) > 256
                ):
                    break
                if len(core.encode([*kept, item]).encode("utf-8")) > 768:
                    break
                kept.append(item)
            values[key] = kept
            values[key + "_total"] = len(value)
        elif (
            isinstance(value, str)
            and key in ("timestamp_column", "variable_column")
            and (len(value) > prop.get("maxLength", 512) or len(value.encode("utf-8")) > 512)
        ):
            # Never shorten an actionable name into another name.
            del values[key]
    if reason == "ROLES_UNDECLARED" and target == "--label":
        return (
            "Which source column contains the classification label?",
            "Each independent sample must have its actual target separate from measurement features.",
            values,
        )
    template = entry["question"]
    fields = {}
    for key, value in values.items():
        if value is None or value == []:
            continue
        if isinstance(value, list):
            if key == "layouts":
                shown = ", ".join("/".join(item["key_columns"]) for item in value)
            else:
                shown = ", ".join(str(item) for item in value)
            if values[key + "_total"] > len(value):
                shown += f" and {values[key + '_total'] - len(value)} more"
            fields[key] = shown
        elif key == "sources" and isinstance(value, int):
            fields[key] = f"({value} files)"
        else:
            fields[key] = str(value)
    try:
        rendered = template.format(**fields)
    except KeyError:
        rendered = _GENERIC.get(reason, text)
    if reason == "REDUCERS_UNDECLARED" and values.get("counters"):
        # A counter's level and its sum differ in kind: the evidence goes with the question, column by column.
        rendered += "".join(
            f" {name} never decreases: last keeps its level; sum adds its levels." for name in values["counters"]
        )
    if len(rendered.encode("utf-8")) > 1024:
        rendered = _GENERIC.get(reason, text)
    return rendered, entry["why"], values


def ask(reason, text, why, *, target=None, details=None, choices=(), answer=None):
    """A user decision, returned in the form a saved plan keeps.

    The full question also records how an answer is applied, in terms of command parameters rather than one
    invocation's arguments: a choice's ``action`` is ``{"set": {param: value}}`` on the asking command, or
    ``{"run": "compose" | "reshape plan", "set": {...}}`` for another command, optionally with
    ``"supply": param, "value_type": type`` for a value only the user knows; ``answer`` is
    ``{"supply": param, "value_type": type}``, optionally with ``run`` and ``set``. The CLI turns these into
    arguments of the invocation that asked; saved plans keep neither.
    """
    text, why, details = _question_fields(reason, text, why, target, details)
    full = core.question(
        ORIGIN, reason, text, why, target=target, details=details, choices=list(choices), answer=answer
    )
    if (seen := _asked.get()) is not None:
        seen.setdefault(identity(full), full)
    return core.stored(questions=[full])["questions"][0]


def option(value, *, label=None, evidence=None, **action):
    """A choice; its keyword arguments are the abstract action (see ask)."""
    item = core.choice(value, label=label, evidence=evidence)
    if action:
        item["action"] = action
    return item


def full(question):
    """The full form of a question asked in this invocation, or None."""
    return (_asked.get() or {}).get(identity(question))
