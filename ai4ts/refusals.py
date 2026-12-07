"""State a refusal's recovery where it is raised (tsa-cli/1 fix), keeping the exception's type (standard library only)."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from . import tsa_cli_core as core


def refusal_details(reason, details):
    """Bound optional echoes against the installed registry without cutting values."""
    return core.bounded_refusal_details(core.load_registry(Path(__file__).with_name("reasons.json")), reason, details)


def refusal(error, reason, *, variant=None, details=None, message=None):
    """State a registered producer refusal while preserving its exception type."""
    return core.registered_error(
        error,
        core.load_registry(Path(__file__).with_name("reasons.json")),
        reason,
        variant=variant,
        details=refusal_details(reason, details),
        message=message,
    )


def classified(error, category):
    """State the category of a refusal outside the reason coverage set."""
    error.category = category
    return error


def stated(error, fix, *, requires_approval=True, category=None):
    """ERROR with its fix; approval is required until the fix is reviewed for its reason (round 7b).

    CATEGORY states the category when the exception's type would fall back to INTERNAL, which carries no fix.
    """
    error.fix = fix
    error.requires_approval = requires_approval
    if category:
        error.category = category
    return error


def shown(error):
    """An error with its fix, for display."""
    text = str(error).rstrip()
    fix = getattr(error, "fix", None)
    return f"{text.rstrip('. ')}. {fix}" if fix else text


def require_binding(condition, message, check):
    """Refuse a recorded replay mismatch without changing the underlying exception."""
    if not condition:
        raise refusal(ValueError(message), "ANALYSIS_BINDING_MISMATCH", variant="restore", details={"check": check})
