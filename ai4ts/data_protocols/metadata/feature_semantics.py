"""Optional source-bound units, independent of numerical preprocessing."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import unicodedata

from ai4ts.refusals import refusal

from ..preparation.scaling import state_sha256


def _hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise refusal(
            ValueError("Invalid feature semantics source fingerprint"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded source semantics are invalid or inconsistent.",
            details={"check": "source"},
        )


def _is_label(value, limit):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value == value.strip()
        and len(value) <= limit
        and not any(unicodedata.category(c).startswith("C") for c in value)
    )


def _label(value, limit=64):
    if not _is_label(value, limit):
        raise refusal(
            ValueError("Unit labels must be nonempty, bounded, single-line strings"),
            "UNIT_DECLARATION_INVALID",
            variant="recover",
            details={"field": "label"},
            message=f"A unit label or its reference must be one line of 1 to {limit} characters.",
        )


def _unit_origin_valid(declaration):
    return isinstance(declaration, dict) and declaration.get("origin") in ("source", "user-confirmed")


def validate_feature_semantics(state, feature_columns=None, source_sha256=None):
    """Validate a portable description before reading its declared units.

    Parameters
    ----------
    state : dict
        Versioned ordered units and their source/declaration identities.
    feature_columns : list of str or None
        Expected feature order, when known.
    source_sha256 : str or None
        Expected prepared input source identity, when known.

    Returns
    -------
    dict
        The validated description, without modifying it.
    """
    if not isinstance(state, dict) or type(state.get("version")) is not int or state["version"] != 1:
        raise refusal(
            ValueError("Unsupported feature semantics"),
            "SOURCE_FORMAT_UNSUPPORTED",
            variant="rerun",
            details={"expected_format": "feature-semantics-v1"},
            message="The semantic declaration has an unsupported representation.",
        )
    features = state.get("feature_columns")
    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(f, str) or not f for f in features)
        or len(set(features)) != len(features)
        or (feature_columns is not None and features != list(feature_columns))
    ):
        raise refusal(
            ValueError("Feature semantics order mismatch"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded feature order semantics are invalid or inconsistent.",
            details={"check": "feature_order"},
        )
    _hash(state.get("source_sha256"))
    if source_sha256 is not None and state["source_sha256"] != source_sha256:
        raise refusal(
            ValueError("Feature semantics/source binding mismatch"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded source semantics are invalid or inconsistent.",
            details={"check": "source"},
        )
    units = state.get("units")
    if not isinstance(units, dict) or set(units) != set(features):
        raise refusal(
            ValueError("Feature semantics units must match selected features"),
            "UNIT_DECLARATION_INVALID",
            variant="recover",
            details={"field": "units"},
            message="The declared units do not match the selected feature set.",
        )
    for label in units.values():
        _label(label)
    declaration = state.get("declaration", {})
    if not _unit_origin_valid(declaration):
        raise refusal(
            ValueError("Units require source evidence or user confirmation"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded units semantics are invalid or inconsistent.",
            details={"check": "units"},
        )
    _hash(declaration.get("source_sha256"))
    if declaration.get("origin") == "source":
        _label(declaration.get("reference"), 256)
    elif "reference" in declaration:
        _label(declaration["reference"], 256)
    inherited = state.get("inherited_from_sha256")
    if inherited is not None:
        _hash(inherited)
    elif declaration["source_sha256"] != state["source_sha256"]:
        raise refusal(
            ValueError("Unit evidence belongs to another source"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded source semantics are invalid or inconsistent.",
            details={"check": "source"},
        )
    state_sha256(state)
    return state


def prepare_feature_semantics(feature_units, features, source_sha256, unit_state=None):
    """Bind optional declarations or saved training units to a prepared input.

    Parameters
    ----------
    feature_units : dict or None
        A feature-to-unit mapping confirms units explicitly. Source evidence
        instead uses ``units``, ``origin``, ``source_sha256`` and ``reference``.
    features : list of str
        Confirmed feature order.
    source_sha256 : str
        Current source fingerprint.
    unit_state : dict or None
        Saved training description to inherit or check against.

    Returns
    -------
    dict or None
        Bound semantic state, or None for legacy undeclared data.
    """
    _hash(source_sha256)
    if unit_state is not None:
        _validate_recorded_semantics(unit_state, features)
    if feature_units is None:
        if unit_state is None:
            return None
        result = copy.deepcopy(unit_state)
        result.update(source_sha256=source_sha256, inherited_from_sha256=state_sha256(unit_state))
        return _validate_recorded_semantics(result, features, source_sha256)
    if not isinstance(feature_units, dict):
        raise refusal(
            ValueError("feature_units must be a mapping"),
            "UNIT_DECLARATION_INVALID",
            variant="recover",
            details={"field": "feature_units"},
            message="The unit declaration is not a mapping.",
        )
    if isinstance(feature_units.get("units"), dict):
        if set(feature_units) - {"units", "origin", "source_sha256", "reference"}:
            raise refusal(
                ValueError("Unknown unit declaration fields"),
                "UNIT_DECLARATION_INVALID",
                variant="recover",
                details={"field": "declaration"},
                message="The unit declaration contains unknown fields.",
            )
        declared = feature_units["units"]
        declaration = {k: v for k, v in feature_units.items() if k != "units"}
        declaration.setdefault("origin", "user-confirmed")
        if declaration["origin"] == "source" and "source_sha256" not in declaration:
            raise refusal(
                ValueError("Source unit evidence requires its fingerprint"),
                "UNIT_EVIDENCE_MISSING",
                variant="choice",
                message="The source unit declaration has no source fingerprint.",
                details={"field": "source_sha256"},
            )
        declaration.setdefault("source_sha256", source_sha256)
    else:
        declared = feature_units
        declaration = {"origin": "user-confirmed", "source_sha256": source_sha256}
    if set(declared) - set(features):
        raise refusal(
            ValueError("Unit declaration names an unselected feature"),
            "UNIT_DECLARATION_INVALID",
            variant="recover",
            details={"field": "units"},
            message="The unit declaration refers to an unselected feature.",
        )
    for feature, label in declared.items():
        _label(label)
        if unit_state is not None and unit_state["units"][feature] not in ("unknown", label):
            raise refusal(
                ValueError("Explicit unit differs from the saved training unit"),
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                message="The recorded units semantics are invalid or inconsistent.",
                details={"check": "units"},
            )
    result = {
        "version": 1,
        "source_sha256": source_sha256,
        "feature_columns": list(features),
        "units": {f: declared.get(f, unit_state["units"][f] if unit_state else "unknown") for f in features},
        "declaration": declaration,
    }
    try:
        return validate_feature_semantics(result, features, source_sha256)
    except ValueError as error:
        if not _unit_origin_valid(declaration) and getattr(error, "reason", None) == "FEATURE_SEMANTICS_MISMATCH":
            raise refusal(
                error,
                "UNIT_EVIDENCE_MISSING",
                variant="choice",
                details={"field": "origin"},
                message="The unit declaration has no source or user confirmation.",
            )
        raise


def _validate_recorded_semantics(state, features=None, source_sha256=None):
    try:
        return validate_feature_semantics(state, features, source_sha256)
    except ValueError as error:
        if getattr(error, "reason", None) in {"UNIT_DECLARATION_INVALID", "SOURCE_FORMAT_UNSUPPORTED"}:
            raise refusal(
                error,
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                message="The recorded feature semantics are invalid or inconsistent.",
                details={"check": "units"},
            )
        raise


def validate_semantic_binding(state, digest, features=None, source_sha256=None):
    """Validate a description/hash pair; both absent denotes legacy data.

    Parameters
    ----------
    state : dict or None
        Optional semantic description.
    digest : str or None
        Its bound canonical identity.
    features : list of str or None
        Expected feature order.
    source_sha256 : str or None
        Expected input source identity.

    Returns
    -------
    dict or None
        Validated state, or None for a legacy input.
    """
    if state is None and digest is None:
        return None
    try:
        _validate_recorded_semantics(state, features, source_sha256)
    except ValueError as error:
        if getattr(error, "reason", None) != "FEATURE_SEMANTICS_MISMATCH":
            raise
        raise refusal(
            error,
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "feature_semantics", "check": error.details["check"]},
        )
    if state_sha256(state) != digest:
        raise refusal(
            ValueError("Feature semantics binding mismatch"),
            "DECLARATION_INVALID",
            variant="recover",
            message="The recorded units semantics are invalid or inconsistent.",
            details={"field": "feature_semantics", "check": "units"},
        )
    return state


def resolve_covariates(declaration, features, targets, *, saved=False):
    """Check a declaration against the selected non-target features and fill explicit defaults."""
    try:
        return _resolve_covariates(declaration, features, targets, saved=saved)
    except ValueError as error:
        if saved and getattr(error, "reason", None) == "COVARIATE_DECLARATION_INVALID":
            raise refusal(
                error,
                "FEATURE_SEMANTICS_MISMATCH",
                variant="restore_or_match",
                details={"check": "covariates"},
                message="The recorded covariate semantics are invalid or inconsistent.",
            )
        raise


def _resolve_covariates(declaration, features, targets, *, saved):
    columns = [column for column in features if column not in targets]
    if declaration is None and not saved:
        declaration = {}
    if not isinstance(declaration, dict):
        raise refusal(
            ValueError("Covariates must be a mapping"),
            "COVARIATE_DECLARATION_INVALID",
            variant="recover",
            details={"field": "covariates"},
            message="The covariate declaration is not a mapping.",
        )
    if set(declaration).difference(columns) or (saved and set(declaration) != set(columns)):
        raise refusal(
            ValueError("Covariates must name selected non-target features"),
            "COVARIATE_DECLARATION_INVALID",
            variant="recover",
            details={"field": "columns"},
            message="The covariate declaration does not match selected non-target features.",
        )

    resolved = {}
    for column in columns:
        default = {"role": "past", "kind": "numeric", "evidence": {"origin": "default"}}
        if column not in declaration or (saved and declaration[column] == default):
            resolved[column] = default
            continue
        item = declaration[column]
        if not isinstance(item, dict) or not {"role", "kind"}.issubset(item):
            raise refusal(
                ValueError(f"Covariate {column!r} requires role and kind"),
                "COVARIATE_DECLARATION_INVALID",
                variant="recover",
                details={"field": "role_kind", "column": str(column)},
                message="The covariate lacks its role and kind.",
            )
        if set(item) - {"role", "kind", "evidence"}:
            raise refusal(
                ValueError(f"Unknown covariate fields for {column!r}"),
                "COVARIATE_DECLARATION_INVALID",
                variant="recover",
                details={"field": "fields", "column": str(column)},
                message="The covariate declaration contains unknown fields.",
            )
        role, kind = item["role"], item["kind"]
        if role not in ("past", "known", "static"):
            raise refusal(
                ValueError(f"Invalid covariate role for {column!r}"),
                "COVARIATE_DECLARATION_INVALID",
                variant="recover",
                details={"field": "role", "column": str(column)},
                message="The covariate role is unsupported.",
            )
        if kind not in ("numeric", "categorical"):
            raise refusal(
                ValueError(f"Invalid covariate kind for {column!r}"),
                "COVARIATE_DECLARATION_INVALID",
                variant="recover",
                details={"field": "kind", "column": str(column)},
                message="The covariate kind is unsupported.",
            )
        resolved[column] = {"role": role, "kind": kind}
        if role != "past" or "evidence" in item:
            evidence = item.get("evidence")
            if (
                not isinstance(evidence, dict)
                or set(evidence) != {"origin", "reference"}
                or evidence["origin"] not in ("source", "user-confirmed")
            ):
                raise refusal(
                    ValueError(f"Covariate {column!r} requires source or user-confirmed evidence"),
                    "FEATURE_SEMANTICS_MISMATCH" if saved else "COVARIATE_EVIDENCE_MISSING",
                    variant="restore_or_match" if saved else "choice",
                    details={"check": "covariates"} if saved else {"field": "evidence"},
                    message="The covariate declaration has no source or user-confirmed evidence.",
                )
            reference = evidence["reference"]
            if not _is_label(reference, 256):
                rule = "The evidence reference of a covariate must be one line of 1 to 256 characters."
                if isinstance(reference, str):
                    rule += f" It has {len(reference)}."
                raise refusal(
                    ValueError(f"Covariate {column!r}: {rule}"),
                    "COVARIATE_DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "evidence_reference", "column": str(column)},
                    message=rule,
                )
            resolved[column]["evidence"] = evidence.copy()
    return resolved


def validate_covariate_binding(covariates, digest, features, targets):
    """Validate a stored complete covariate declaration and its canonical identity."""
    resolve_covariates(covariates, features, targets, saved=True)
    if state_sha256(covariates) != digest:
        raise refusal(
            ValueError("Forecast covariate binding mismatch"),
            "FEATURE_SEMANTICS_MISMATCH",
            variant="restore_or_match",
            message="The recorded covariates semantics are invalid or inconsistent.",
            details={"check": "covariates"},
        )
