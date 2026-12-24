"""Structured entries for plans and previews that are not ready (tsa-cli/1, saved-plan rule).

A plan that is not ready keeps ``errors`` and ``unresolved`` as text, and gains ``diagnostics`` and ``questions``
only when it is first created. Code never adds, removes or normalizes keys of a stored or embedded plan.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ... import tsa_cli_core as core
from ...decisions import ORIGIN, ask, identity, merge, option  # noqa: F401 - the producers' entry point
from ...refusals import refusal
from .fingerprints import content_sha256


class Clarification(ValueError):
    """A scientific declaration is missing, rather than an invalid source. It carries its questions."""

    def __init__(self, message, *, reason=None, why=None, target=None, details=None, choices=(), answer=None,
                 questions=None):  # fmt: skip
        super().__init__(message)
        if questions is None:
            if not reason or not why:
                raise TypeError("A clarification states its reason and why the answer matters.")
            questions = [ask(reason, message, why, target=target, details=details, choices=choices, answer=answer)]
        self.questions = list(questions)


class Questions:
    """The clarifications of steps that do not depend on each other, so that the user is asked once."""

    def __init__(self):
        self.open = []

    def read(self, step, *args, **kwargs):
        """The result of STEP, or None when it asks."""
        try:
            return step(*args, **kwargs)
        except Clarification as error:
            self.open.append(error)

    def settle(self):
        """Raise what is open as one clarification."""
        if self.open:
            raise Clarification(
                " ".join(map(str, self.open)), questions=[item for error in self.open for item in error.questions]
            )


def require(plan, reason, text, why, **fields):
    """Record an open decision on a new plan: its text in ``unresolved`` and its question in ``questions``."""
    plan["unresolved"].append(text)
    plan.setdefault("questions", []).append(ask(reason, text, why, **fields))


def pending(plan, texts, questions):
    """Record decisions that another producer asked, such as the column account's."""
    plan["unresolved"].extend(texts)
    if questions:
        plan.setdefault("questions", []).extend(questions)


def asked(error):
    """The structured key that a new plan waiting for ``error``'s answers stores."""
    return {"questions": error.questions} if error.questions else {}


class PlanBlocked(ValueError):
    """A nested plan was blocked; its first structured entry stays the diagnostic of the outer refusal."""

    def __init__(self, plan):
        super().__init__("; ".join(plan["errors"]))
        entries = plan.get("diagnostics") or ()
        self.diagnostic = entries[0] if entries else None


def entry(error):
    """The structured key that a new plan blocked by ``error`` stores."""
    return core.stored([core.from_error(error, ORIGIN)])


def verifier_entry(error):
    """A live verifier's first refusal, not a diagnosis inferred from saved prose."""
    if core.carries_contract(error):
        item = core.from_error(error, ORIGIN)
    else:
        item = core.diagnostic(ORIGIN, "INTERNAL", str(error) or type(error).__name__)
    return {"diagnostics": [item]}


def forward_failure(error, result):
    """Carry the actual first verifier refusal across the worker boundary."""
    item = next((item for item in result.get("diagnostics", ()) if item.get("severity") == "error"), None)
    if item is None:
        item = core.diagnostic(ORIGIN, "INTERNAL", str(error))
    # Preserve the library attributes used by in-process consumers as well as the full cause.
    for key in (
        "origin",
        "category",
        "reason",
        "target",
        "protects",
        "fix",
        "requires_approval",
        "fix_commands",
        "details",
    ):
        if key in item:
            setattr(error, key, item[key])
    error.diagnostic_message = item["message"]
    error.diagnostic = item
    return error


def blocked(value, error):
    """Mark a new plan or preview blocked by ``error``, with its text and its structured entry."""
    value.update(status="blocked", errors=[str(error)], **entry(error))


READING_QUESTIONS = (
    "VALUE_READING_UNDECLARED",
    "TIMESTAMP_FORMAT_UNDECLARED",
    "TIMESTAMP_FORMAT_AMBIGUOUS",
    "TIMEZONE_UNDECLARED",
)


def _unchanged(recorded, path):
    from ..preparation.registry import file_sha256

    try:
        return file_sha256(path) == recorded
    except (OSError, TypeError):  # a missing or undeclared file is not the bound one
        return False


def refuse_replay(rebuilt, kind, plan, files):
    """Refuse a ready PLAN whose replay REBUILT differs, by the cause the replay itself states, when it states one.

    A replay blocked by a bound input's own state (a parent receipt now invalid) keeps that cause and its recovery.
    A replay of the unchanged plan and FILES, ``(recorded sha256, path)`` pairs, that now asks a question, such as
    how to read a column, means the plan was made before its planner asked: restoring them changes nothing, so the
    recovery is to plan again and answer. A changed plan or file keeps the caller's own refusal, whose recovery is to
    restore them.
    """
    cause = next(iter(rebuilt.get("diagnostics") or ()), None)
    if rebuilt.get("status") == "blocked" and cause and cause.get("category") == "STATE":
        raise forward_failure(ValueError("; ".join(rebuilt.get("errors") or ()) or cause["message"]), rebuilt)
    questions = rebuilt.get("questions") or ()
    if rebuilt.get("status") != "needs_clarification" or not questions:
        return
    sealed = plan.get("sha256") == content_sha256({key: item for key, item in plan.items() if key != "sha256"})
    if not sealed or not all(_unchanged(recorded, path) for recorded, path in files):
        return
    open_readings = [item for item in questions if item.get("reason") in READING_QUESTIONS]
    if not open_readings:
        asked = questions[0].get("reason")
        if asked == "CLOCK_UNDECLARED":
            # Before rows had to be declared as time, an explicit split policy stood in for that declaration.
            raise refusal(
                ValueError(
                    f"This {kind} plan was made before rows had to be declared to stand in for time; plan again "
                    "with --rows-are-time if rows are in time order at a regular interval, or name the clock."
                ),
                "PLAN_CHANGED",
                variant="time_open",
                message=f"The {kind} plan predates the declaration that rows stand in for time.",
                details={"plan_kind": kind, "path": "plan.json", "check": "question", "question": asked},
            )
        raise refusal(
            ValueError(
                f"This {kind} plan was made before its planner asked {asked}; "
                f"plan again with the {kind} command and answer that question."
            ),
            "PLAN_CHANGED",
            variant="question_open",
            message=f"The {kind} plan predates a question its replay now asks.",
            details={"plan_kind": kind, "path": "plan.json", "check": "question", "question": asked},
        )
    named = {
        key: value for key, value in (open_readings[0].get("details") or {}).items() if key in ("column", "source")
    }
    raise refusal(
        ValueError(
            f"This {kind} plan was made before its reader asked how to read {named.get('column', 'a column')!r}; "
            f"plan again with the {kind} command and answer that question."
        ),
        "PLAN_CHANGED",
        variant="reading_open",
        message=f"The {kind} plan predates a reading question its replay now asks.",
        details={"plan_kind": kind, "path": "plan.json", "check": "reading", **named},
    )


class PlanNotReady(ValueError):
    """A saved plan that is not ready was given to a command that consumes plans (PLAN_NOT_READY, STATE)."""

    def __init__(self, plan, kind):
        super().__init__(f"The {kind} plan is {plan.get('status')}, not ready: it cannot be used.")
        # A plan consumer cannot prove that an arbitrary saved plan was never confirmed.
        refusal(self, "PLAN_NOT_READY", variant="bound_or_unknown", details=open_entries(plan))


def _within(items, budget=1536):
    """Whole items, at most 20, while they fit the details budget in UTF-8 bytes; the plan keeps them all."""
    kept = []
    for item in items[:20]:
        if len(core.encode([*kept, item]).encode("utf-8")) > budget:
            break
        kept.append(item)
    return kept


def open_entries(plan):
    """The open entries of a plan that is not ready; a legacy plan's texts are display only and never parsed."""
    entries = [*(plan.get("diagnostics") or ()), *(plan.get("questions") or ())]
    shown = [
        {"form": "question" if "question" in item else "diagnostic"}
        | {key: item[key] for key in ("origin", "category", "reason", "target", "details") if key in item}
        for item in entries
    ]
    details = {"status": plan.get("status"), "open": _within(shown), "open_total": len(entries)}
    if isinstance(plan.get("sha256"), str):
        details["plan_sha256"] = plan["sha256"]  # the plan's own seal: its full entries are in that plan
    if not entries:
        texts = [str(text) for text in (*(plan.get("errors") or ()), *(plan.get("unresolved") or ()))]
        details.update(texts=_within(texts), texts_total=len(texts))
    return details
