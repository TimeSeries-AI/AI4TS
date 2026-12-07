"""Run, inspect, and verify long-to-wide handoffs."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from pathlib import Path

from ai4ts.refusals import refusal

from ..contracts.entries import forward_failure
from ..preparation.registry import file_sha256
from ..temporal.sources import declaration


def run_reshape(csv_path, plan, output, timeout=60):
    """Execute a ready long-to-wide plan into a new directory.

    Parameters
    ----------
    csv_path : str or Path
        Unchanged long source.
    plan : dict
        Ready reshape plan.
    output : str or Path
        New directory; existing artifacts are never overwritten.
    timeout : float
        Owned worker limit in (0, 60] seconds.

    Returns
    -------
    dict
        Success or failure with actual output paths.
    """
    from ..temporal.artifacts import supervise

    return supervise("run", csv_path, plan, output, timeout, kind="reshape")


def inspect_reshape_result(result, timeout=30):
    """Independently read and verify an existing long-to-wide result.

    Parameters
    ----------
    result : str or Path
        Existing result directory.
    timeout : float
        Read-only worker limit in (0, 30] seconds.

    Returns
    -------
    dict
        Verified saved facts or explicit failure; no artifacts are written.
    """
    from ..temporal.artifacts import supervise

    return supervise("inspect", result, None, None, timeout, kind="reshape")


def reshape_context(result, csv_path, roles=None):
    """Verify an explicit long-source reference before a downstream plan."""
    from ..preparation.scaling import state_sha256
    from ..temporal import artifacts as temporal_artifacts
    from . import reshape_artifacts

    supplied = declaration(result) if isinstance(result, dict) else None
    root = Path(supplied["path"] if supplied else result).absolute()
    path = root / "result.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise refusal(
            ValueError("Missing or unsafe reshape result"),
            "RESULT_BINDING_MISMATCH" if supplied else "SOURCE_PATH_UNSAFE",
            variant="bound" if supplied else "rerun",
            details={"field": "reshape", "check": "file_kind"}
            if supplied
            else {"path": "result.json", "check": "file_kind"},
            message="The selected reshape result record is missing or unsafe.",
        )
    digest = file_sha256(path)
    fields = {"path", "result_sha256", "source_sha256", "derived_sha256"}
    if supplied and (set(supplied) != fields or supplied["result_sha256"] != digest):
        raise refusal(
            ValueError("Reshape result reference changed"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The reshape evidence differs from its bound reference.",
            details={"field": "reshape", "check": "reference"},
        )
    verified = (
        reshape_artifacts._verify(root)
        if reshape_artifacts._IN_WORKER or temporal_artifacts._IN_WORKER
        else inspect_reshape_result(root)
    )
    if verified["status"] != "success":
        raise forward_failure(
            ValueError("Reshape result verification failed: " + verified.get("error", "unknown")), verified
        )
    if file_sha256(csv_path) != verified["derived_sha256"] or file_sha256(path) != digest:
        raise refusal(
            ValueError("Reshape result/input identity differs"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The reshape evidence differs from its bound input.",
            details={"field": "reshape", "check": "input"},
        )
    if supplied and any(supplied[k] != verified[k] for k in ("source_sha256", "derived_sha256")):
        raise refusal(
            ValueError("Reshape parent source identity differs"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The reshape evidence differs from its bound parent.",
            details={"field": "reshape", "check": "parent"},
        )
    bound = verified["roles"]
    if roles is not None:
        if set(roles) - set(bound):
            raise ValueError("Unsupported derived roles")
        requested = copy.deepcopy(bound)
        requested.update(copy.deepcopy(roles))
        features = requested["feature_cols"]
        if (
            not isinstance(features, list)
            or not features
            or len(set(features)) != len(features)
            or not set(features).issubset(bound["feature_cols"])
            or any(requested[k] != bound[k] for k in bound if k != "feature_cols")
        ):
            raise refusal(
                ValueError("Derived roles conflict with reshape semantics"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current roles differs from the verified declaration.",
                details={"check": "roles", "field": "roles"},
            )
        bound = requested
    semantics = verified["feature_semantics"]
    if semantics and semantics["feature_columns"] != bound["feature_cols"]:
        parent = state_sha256(semantics)
        semantics = copy.deepcopy(semantics)
        semantics.update(
            feature_columns=bound["feature_cols"],
            units={f: semantics["units"][f] for f in bound["feature_cols"]},
            inherited_from_sha256=parent,
        )
    return {
        "reference": {
            "path": str(root),
            "result_sha256": digest,
            "source_sha256": verified["source_sha256"],
            "derived_sha256": verified["derived_sha256"],
        },
        "roles": bound,
        "feature_semantics": semantics,
        "split": None,
    }
