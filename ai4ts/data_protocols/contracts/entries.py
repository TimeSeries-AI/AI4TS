"""Structured entries for plans and previews that are not ready (tsa-cli/1, saved-plan rule).

A plan that is not ready keeps ``errors`` and ``unresolved`` as text, and gains ``diagnostics`` and ``questions``
only when it is first created. Code never adds, removes or normalizes keys of a stored or embedded plan.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ... import tsa_cli_core as core
from ...decisions import ORIGIN, ask, identity, merge, option  # noqa: F401 - the producers' entry point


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


def blocked(value, error):
    """Mark a new plan or preview blocked by ``error``, with its text and its structured entry."""
    value.update(status="blocked", errors=[str(error)], **entry(error))
