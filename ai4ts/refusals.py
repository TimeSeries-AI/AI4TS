"""State a refusal's recovery where it is raised (tsa-cli/1 fix), keeping the exception's type (standard library only)."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from . import tsa_cli_core as core


def refusal_details(reason, details):
    """Bound optional echoes against the installed registry without cutting values."""
    return core.bounded_refusal_details(core.load_registry(Path(__file__).with_name("reasons.json")), reason, details)


def refusal(error, reason, *, variant=None, details=None, message=None, missing=()):
    """State a registered producer refusal while preserving its exception type."""
    if missing:
        details = {**details, "columns": sorted(map(str, missing))[:5], "columns_total": len(missing)}
    if reason in {"COLUMN_ROLES_INVALID", "SOURCE_COLUMNS_MISSING"} and details and details.get("columns"):
        names = ", ".join(repr(name) for name in details["columns"] if len(name) <= 128)
        message = f"{message or error} Missing ({details['columns_total']} total): {names or 'names too long'}."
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


def _difference(saved, expected, field):
    """The first FIELD path where values equal under == differ in JSON type (false and 0, 1.0 and 1), else None.

    A walk, not a serialization: verifiers call it for every lineage cell.
    """
    saved, expected = (
        item.item() if hasattr(item, "item") and not isinstance(item, (dict, list, str)) else item
        for item in (saved, expected)
    )  # a numpy scalar is the Python value it holds
    if isinstance(saved, dict) and isinstance(expected, dict):
        for key in saved:
            if key in expected and (found := _difference(saved[key], expected[key], f"{field}.{key}")):
                return found
        return None
    if isinstance(saved, list) and isinstance(expected, (list, tuple)):
        for index, (left, right) in enumerate(zip(saved, expected)):
            if found := _difference(left, right, f"{field}[{index}]"):
                return found
        return None
    if isinstance(saved, (bool, int, float)) or isinstance(expected, (bool, int, float)):
        return None if type(saved) is type(expected) else field
    return None


def require_typed(saved, expected, field, path="result.json"):
    """Refuse a saved value equal to EXPECTED only as a Python number (false == 0, 1.0 == 1): a malformed record.

    Used beside require_binding, which compares with ==; the details name the first field that differs.
    """
    if saved == expected and (found := _difference(saved, expected, field)):
        raise refusal(
            ValueError(f"The recorded {field} has the wrong JSON type"),
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": path, "field": found[:128], "check": "type"},
        )


def text(value):
    return isinstance(value, str)


def mapping(value):
    return isinstance(value, dict)


def sequence(value):
    return isinstance(value, list)


def count(value):
    return type(value) is int and value >= 0


def digests(value):
    return isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())


def require_record(record, fields, path="result.json"):
    """Refuse a saved record whose FIELDS (name: predicate) are missing or not of their recorded JSON type."""
    for field, valid in fields.items():
        if field not in record or not valid(record[field]):
            raise refusal(
                ValueError(f"The recorded {field} is missing or has the wrong type"),
                "ANALYSIS_RECORD_INVALID",
                variant="restore",
                details={"path": path, "field": field, "check": "type"},
            )
