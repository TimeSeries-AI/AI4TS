"""Run, inspect, and verify temporal preparation handoffs."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from pathlib import Path

from ai4ts.refusals import refusal

from ..contracts.entries import forward_failure
from ..preparation.registry import file_sha256
from .sources import ROLES, declaration


def run_temporal_preprocessing(csv_path, plan, output, timeout=60):
    """Execute a ready temporal plan into a new directory within its time budget.

    Parameters
    ----------
    csv_path : str or Path
        Source matching the ready plan.
    plan : dict
        Confirmed temporal plan.
    output : str or Path
        New directory; existing results are never overwritten.
    timeout : float
        Worker budget in (0, 60] seconds.

    Returns
    -------
    dict
        Execution status and real output paths.
    """
    from .artifacts import supervise

    return supervise("run", csv_path, plan, output, timeout)


def inspect_temporal_result(result, timeout=30):
    """Independently verify existing temporal data without a new preparation run.

    Parameters
    ----------
    result : str or Path
        Saved temporal result directory.
    timeout : float
        Read-only worker budget in (0, 30] seconds.

    Returns
    -------
    dict
        Verified saved facts and existing artifact paths.
    """
    from .artifacts import supervise

    return supervise("inspect", result, None, None, timeout)


def temporal_context(result, csv_path, roles=None):
    """Verify an explicit derived-source reference for downstream plan creation."""
    from ..preparation.composition import SCHEMA as DATE_PARTS_SCHEMA
    from . import artifacts as temporal_artifacts

    supplied = declaration(result) if isinstance(result, dict) else None
    root = Path(supplied["path"] if supplied else result).absolute()
    if root.is_symlink():
        raise refusal(
            ValueError("Temporal result symlinks are unsupported"),
            "RESULT_BINDING_MISMATCH" if supplied else "SOURCE_PATH_UNSAFE",
            variant="bound" if supplied else "rerun",
            details={"field": "temporal", "check": "symlink"} if supplied else {"path": root.name, "check": "symlink"},
            message="The selected temporal result is a symbolic link.",
        )
    result_path = root / "result.json"
    if result_path.is_symlink() or not result_path.is_file():
        raise refusal(
            ValueError("Missing or unsafe temporal result"),
            "RESULT_BINDING_MISMATCH" if supplied else "SOURCE_PATH_UNSAFE",
            variant="bound" if supplied else "rerun",
            details={"field": "temporal", "check": "file_kind"}
            if supplied
            else {"path": "result.json", "check": "file_kind"},
            message="The selected temporal result record is missing or unsafe.",
        )
    digest = file_sha256(result_path)
    if supplied and (
        set(supplied) != {"path", "result_sha256", "derived_sha256"} or supplied["result_sha256"] != digest
    ):
        raise refusal(
            ValueError("Temporal result reference changed"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The temporal evidence differs from its bound reference.",
            details={"field": "temporal", "check": "reference"},
        )
    # A supervised verifier/producer may validate a prior derived source without
    # spawning grandchildren that could outlive its own deadline.
    verified = temporal_artifacts._verify(root) if temporal_artifacts._IN_WORKER else inspect_temporal_result(root)
    if verified["status"] != "success":
        raise forward_failure(
            ValueError("Temporal result verification failed: " + verified.get("error", "unknown")), verified
        )
    if file_sha256(csv_path) != verified["derived_sha256"] or (
        supplied and supplied["derived_sha256"] != verified["derived_sha256"]
    ):
        raise refusal(
            ValueError("Temporal result is bound to a different derived CSV"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The temporal evidence differs from its bound input.",
            details={"field": "temporal", "check": "input"},
        )
    if file_sha256(result_path) != digest:
        raise refusal(
            ValueError("Temporal result changed while reading"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The temporal evidence differs from its bound read.",
            details={"field": "temporal", "check": "read"},
        )
    reference = {"path": str(root), "result_sha256": digest, "derived_sha256": verified["derived_sha256"]}
    from .entity_selection import SCHEMA as SELECTION_SCHEMA

    selection = verified.get("schema") == SELECTION_SCHEMA
    if selection:
        if Path(csv_path).absolute() != root / "data.csv" or Path(csv_path).is_symlink():
            raise refusal(
                ValueError("Use the original selection directory."),
                "RESULT_INPUT_UNSUPPORTED",
                variant="result_copy",
                details={"path": str(root), "schema": SELECTION_SCHEMA},
            )
        if roles is not None:
            for field in ("timestamp_col", "sample_id_col"):
                if roles.get(field) not in (None, verified[field]):
                    raise refusal(
                        ValueError("Roles differ from the entity selection."),
                        "PLAN_OVERRIDE_MISMATCH",
                        variant="inherit",
                        details={"field": field, "check": "roles"},
                    )
            roles = dict(roles, sample_id_col=verified["sample_id_col"], timestamp_col=verified["timestamp_col"])
    if verified.get("schema") == DATE_PARTS_SCHEMA or (selection and not verified.get("roles")):
        timestamp = verified["timestamp_col"] if selection else verified["output_timestamp"]
        if roles is not None:
            if set(roles) - set(ROLES):
                raise refusal(
                    ValueError("Unsupported derived roles"),
                    "COLUMN_ROLES_INVALID",
                    variant="rerun",
                    details={"check": "derived_roles"},
                    message="The supplied derived-role declaration is unsupported.",
                )
            if roles.get("timestamp_col") not in (None, timestamp):
                raise refusal(
                    ValueError("Timestamp role conflicts with verified date-part composition"),
                    "PLAN_OVERRIDE_MISMATCH",
                    variant="inherit",
                    message="The current timestamp_col differs from the verified declaration.",
                    details={"check": "timestamp", "field": "timestamp_col"},
                )
            roles = dict(roles, timestamp_col=timestamp)
        role_hints = {"timestamp_col": timestamp}
        if verified.get("sample_id_col") is not None:
            role_hints["sample_id_col"] = verified["sample_id_col"]
        return {
            "reference": reference,
            "roles": roles,
            "split": None,
            "feature_semantics": None,
            "role_hints": role_hints,
            "composition": verified,
        }

    bound_roles = verified["roles"]
    if roles is not None:
        if set(roles) - set(ROLES):
            raise refusal(
                ValueError("Unsupported derived roles"),
                "COLUMN_ROLES_INVALID",
                variant="rerun",
                details={"check": "derived_roles"},
                message="The supplied derived-role declaration is unsupported.",
            )
        requested = {key: copy.deepcopy(roles.get(key)) for key in ROLES}
        features = requested["feature_cols"]
        if isinstance(features, list) and (others := [c for c in features if c not in bound_roles["feature_cols"]]):
            raise refusal(
                ValueError(f"Feature {others[0]!r} is not a measurement of this temporal result"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="not_a_measurement",
                message="A declared feature is not a measurement of the derived result.",
                details={"check": "features", "field": "roles", "column": str(others[0])},
            )
        if (
            not isinstance(features, list)
            or not features
            or len(set(features)) != len(features)
            or any(requested[k] != bound_roles[k] for k in ROLES if k != "feature_cols")
        ):
            raise refusal(
                ValueError("Derived roles conflict with verified temporal semantics"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current roles differs from the verified declaration.",
                details={"check": "roles", "field": "roles"},
            )
        bound_roles = requested
    semantics = verified["feature_semantics"]
    if semantics and bound_roles["feature_cols"] != semantics["feature_columns"]:
        from ..preparation.scaling import state_sha256

        parent = state_sha256(semantics)
        semantics = copy.deepcopy(semantics)
        semantics.update(
            feature_columns=bound_roles["feature_cols"],
            units={f: semantics["units"][f] for f in bound_roles["feature_cols"]},
            inherited_from_sha256=parent,
        )
    return {
        "reference": reference,
        "roles": bound_roles,
        "split": verified["split"],
        "feature_semantics": semantics,
    }
