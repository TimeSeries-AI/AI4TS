"""Shared invocation-only resource validation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..refusals import refusal


def validate_worker_seconds(seconds, operation):
    """Direct CLI options are invocation errors, not library declarations."""
    import math

    from ai4ts.data_protocols.temporal.artifacts import valid_timeout

    if not valid_timeout(seconds, operation):
        maximum = 60 if operation == "run" else 30
        raise refusal(
            click.UsageError(f"Budget must be in (0,{maximum}] seconds"),
            "RESOURCE_OPTIONS_INVALID",
            variant="rerun",
            details={
                "option": "--seconds",
                "actual": seconds if math.isfinite(seconds) else str(seconds),
                "minimum": 0,
                "maximum": maximum,
            },
        )
