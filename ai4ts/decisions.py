"""User decisions as tsa-cli/1 questions, shared by the library producers and the CLI (standard library only).

A producer asks with ``ask``, which returns the form a saved plan keeps. During one CLI invocation, ``collecting``
also keeps each full question, whose abstract actions the CLI turns into arguments of the invocation that asked.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import contextmanager
from contextvars import ContextVar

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


def ask(reason, text, why, *, target=None, details=None, choices=(), answer=None):
    """A user decision, returned in the form a saved plan keeps.

    The full question also records how an answer is applied, in terms of command parameters rather than one
    invocation's arguments: a choice's ``action`` is ``{"set": {param: value}}`` on the asking command, or
    ``{"run": "compose" | "reshape plan", "set": {...}}`` for another command, optionally with
    ``"supply": param, "value_type": type`` for a value only the user knows; ``answer`` is
    ``{"supply": param, "value_type": type}``, optionally with ``run`` and ``set``. The CLI turns these into
    arguments of the invocation that asked; saved plans keep neither.
    """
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
