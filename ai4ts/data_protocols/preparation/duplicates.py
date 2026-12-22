"""One rule for source rows that repeat a time, or a measurement of it: which one stays, and how the rest are recorded."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ...refusals import stated

POLICIES = ("error", "keep-first", "keep-last")


def check_policy(policy):
    if policy not in POLICIES:
        raise stated(
            ValueError("Unsupported duplicate policy"),
            "Use --duplicate-policy error, keep-first or keep-last according to the confirmed duplicate policy.",
            requires_approval=False,
        )


def keep_row(rows, policy):
    """The one of ROWS that POLICY keeps, and the record of each other one. ROWS repeat one key, in source order.

    A complete row stays as it is: values of two rows are never combined.
    """
    kept = rows[-1] if policy == "keep-last" else rows[0]
    return kept, [{"row": row, "retained": kept, "reason": "unselected-duplicate"} for row in rows if row != kept]
