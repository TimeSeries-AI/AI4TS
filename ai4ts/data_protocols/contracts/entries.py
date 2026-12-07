"""Structured entries for plans and previews that are not ready (tsa-cli/1, saved-plan rule).

A plan that is not ready keeps ``errors`` and ``unresolved`` as text, and gains ``diagnostics`` and ``questions``
only when it is first created. Code never adds, removes or normalizes keys of a stored or embedded plan.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ... import tsa_cli_core as core
from ...decisions import ORIGIN, ask, identity, merge, option  # noqa: F401 - the producers' entry point
from ...refusals import refusal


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
