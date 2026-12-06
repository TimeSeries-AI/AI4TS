"""Structured entries for plans and previews that are not ready (tsa-cli/1, saved-plan rule).

A plan that is not ready keeps ``errors`` and ``unresolved`` as text, and gains ``diagnostics`` and ``questions``
only when it is first created. Code never adds, removes or normalizes keys of a stored or embedded plan.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ... import tsa_cli_core as core

ORIGIN = "ai4ts-cli"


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
