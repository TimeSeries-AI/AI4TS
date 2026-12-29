"""Explicit, bounded exact-time joins; no resampling, fitted state or estimators."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np

from ai4ts.refusals import refusal, require_binding

from ...refusals import stated
from ..contracts import entries
from ..contracts.entries import PlanNotReady, blocked, entry, forward_failure, refuse_replay
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import (
    MAX_MERGE_SOURCES,
    REDUCE_TRANSFORM,
    enforce_limit,
)
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import preparation_plan_identity, producer_provenance
from ..preparation.registry import file_sha256
from ..temporal.sources import Clarification, Questions, declaration
from .merge_sources import FIELDS as FIELDS
from .merge_sources import LIMITS as LIMITS
from .merge_sources import _inputs as _inputs
from .merge_sources import _parents as _parents
from .merge_sources import safe_path as safe_path

PLAN_SCHEMA = "timeseries-merge-plan-v1"


RESULT_SCHEMA = "timeseries-merge-result-v1"


# Bump on changed output for a valid input. Keep old versions verifiable with their original checks.
MERGE_SEMANTICS = "merge-1"


MERGE_RESULT_VERSIONS = ("merge-1",)


def _create(
    sources,
    join=None,
    primary=None,
    entity_meaning=None,
    single_series=False,
    preserve_split=False,
    snapshots=None,
    *,
    _identity=None,
):
    identity = (
        _identity if _identity is not None else {"semantic_version": MERGE_SEMANTICS, "producer": producer_provenance()}
    )
    request = {
        "sources": copy.deepcopy(sources),
        "join": join,
        "primary": primary,
        "entity_meaning": entity_meaning,
        "single_series": single_series,
        "preserve_split": preserve_split,
    }
    result = dict(
        schema=PLAN_SCHEMA,
        status="needs_clarification",
        request=request,
        unresolved=[],
        errors=[],
        limits=dict(LIMITS),
        budget={"run_seconds": 60, "inspect_seconds": 30},
        **identity,
    )
    try:
        if not isinstance(sources, list) or len(sources) < 2:
            raise stated(
                ValueError("Declare at least two wide sources"),
                "Obtain approval to correct --sources to contain 2–4 actual wide source entries.",
                requires_approval=True,
            )
        enforce_limit(
            len(sources),
            MAX_MERGE_SOURCES,
            "Merge input",
            "sources",
            "Use fewer sources per merge",
            budget="merge_sources",
        )
        enforce_limit(
            len(json.dumps(request, allow_nan=False).encode()),
            LIMITS["declaration_bytes"],
            "Merge source declarations",
            "bytes",
            "Remove unnecessary fields or use fewer source declarations",
            budget="declaration_bytes",
        )
        if preserve_split is not False:
            raise refusal(
                ValueError("Preserving input evaluation splits is unsupported; merge is unsplit"),
                "SPLIT_POLICY_UNSUPPORTED",
                variant="choice",
                details={"operation": "merge"},
            )
        ask = Questions()
        if join is None:
            ask.open.append(
                Clarification(
                    "Choose left or outer join",
                    reason="JOIN_UNDECLARED",
                    why="The join decides whether timestamps missing from the primary source are kept.",
                    target="--join",
                    details={
                        "sources": [
                            item["source_id"]
                            for item in sources
                            if isinstance(item, dict) and isinstance(item.get("source_id"), str)
                        ]
                    },
                    choices=[entries.option(join, set={"join": join}) for join in ("left", "outer")],
                )
            )
        if join not in ("left", "outer", None) or type(single_series) is not bool:
            raise ValueError("Unsupported join or single-series declaration")
        if any(not isinstance(s, dict) for s in sources):
            raise stated(
                ValueError("Each source must be an object"),
                "Obtain approval to correct --sources to an array of source objects under the sources key.",
                requires_approval=True,
            )
        for source in request["sources"]:
            path = source["path"]
            if snapshots is None:
                source["path"] = str(safe_path(path))
            else:
                # Only the snapshots belong to this host. Validate original paths without resolving them.
                original = PurePosixPath(path)
                if not original.is_absolute():
                    original = PureWindowsPath(path)
                require_binding(
                    original.is_absolute() and ".." not in original.parts and "\x00" not in path,
                    "Invalid recorded merge source path",
                    "source_mapping",
                )
        sources = request["sources"]
        ids = [s.get("source_id") for s in sources]
        if len(set(ids)) != len(ids):
            raise stated(
                ValueError("source_id values must be unique"),
                "Obtain approval to correct repeated source_id declarations in --sources to distinct actual source identities.",
                requires_approval=True,
            )
        primary = primary if primary is not None else ids[0]
        if primary not in ids:
            raise stated(
                ValueError("Primary source must be declared"),
                "Obtain approval to correct --primary to the intended source_id in --sources.",
                requires_approval=True,
            )
        items = ask.read(_inputs, sources, snapshots)
        if items is None:
            ask.settle()
        main = next(s for s in items if s["source_id"] == primary)
        identified = [bool(s["roles"]["sample_id_col"]) for s in items]
        if any(identified) != all(identified):
            raise ValueError("Mixed entity/no-entity inputs cannot be broadcast")
        if all(identified) and (not isinstance(entity_meaning, str) or not entity_meaning.strip()):
            ask.open.append(
                Clarification(
                    "Confirm the common entity identifier meaning",
                    reason="ENTITY_MEANING_UNDECLARED",
                    why="Sources are joined on the entity only when its values mean the same thing in each.",
                    target="--entity-meaning",
                    answer={"supply": "entity_meaning", "value_type": "string"},
                )
            )
        if not any(identified) and single_series is not True:
            ask.open.append(
                Clarification(
                    "Confirm that all inputs describe one series",
                    reason="SINGLE_SERIES_NOT_CONFIRMED",
                    why="Inputs without entities are merged onto one timeline only when they describe one series.",
                    target="--single-series",
                    choices=[
                        entries.option(
                            "one_series", label="All inputs describe one series", set={"single_series": True}
                        ),
                        entries.option("separate", label="The inputs describe different series"),
                    ],
                )
            )
        feature_sources, units = {}, {}
        retained = []
        source_bindings = []
        for item, declared in zip(items, sources):
            sid, roles = item["source_id"], item["roles"]
            special = {v for k, v in roles.items() if k != "feature_cols" and v is not None}
            metadata = set(item["facts"]["columns"]) - set(roles["feature_cols"]) - special
            label = roles["label_col"]
            if sid != primary and label:
                raise ValueError("Auxiliary task labels are unsupported; do not silently project them away")
            if label:
                metadata.add(label)
            keep, drop = declared.get("retain_columns"), declared.get("drop_columns")
            if keep is None or drop is None:
                ask.open.append(
                    Clarification(
                        f"Declare retained/excluded metadata for {sid}, including empty lists",
                        reason="METADATA_RETENTION_UNDECLARED",
                        why="Retained metadata becomes part of the merged result.",
                        target="--sources",
                        details={"source": sid},
                    )
                )
                continue
            if (
                not isinstance(keep, list)
                or not isinstance(drop, list)
                or len(set(keep + drop)) != len(keep + drop)
                or set(keep + drop) != metadata
                or (sid != primary and keep)
            ):
                raise stated(
                    ValueError(f"Explicit metadata projection conflict in {sid}"),
                    "Obtain approval to correct retain_columns/drop_columns in --sources, assigning each metadata column one disposition.",
                    requires_approval=True,
                )
            if sid == primary:
                retained = keep
            for feature in roles["feature_cols"]:
                if feature in feature_sources:
                    raise refusal(
                        ValueError("Output feature names conflict; explicitly project variables"),
                        "COLUMN_ROLES_INVALID",
                        variant="rerun",
                        details={"check": "output_feature", "column": str(feature)},
                        message="Projected source features have conflicting output names.",
                    )
                feature_sources[feature] = sid
                units[feature] = item["semantics"]["units"][feature] if item["semantics"] else "unknown"
            binding = {
                "source_id": sid,
                "source": {k: item["facts"][k] for k in ("sha256", "bytes", "rows", "columns")},
                "roles": roles,
                "timezone": declared.get("timezone"),
                "feature_semantics": item["semantics"],
            }
            if item["derived"]:
                key = "temporal_result" if declared.get("temporal_result") is not None else "reshape_result"
                request["sources"][len(source_bindings)][key] = item["derived"]["reference"]
                binding[key] = item["derived"]["reference"]
            source_bindings.append(binding)
        ask.settle()
        structure = [main["roles"][k] for k in ("sample_id_col", "timestamp_col") if main["roles"][k]]
        columns = [*structure, *feature_sources, *retained]
        if len(set(columns)) != len(columns):
            raise refusal(
                ValueError("Output feature/role/retained metadata names conflict"),
                "OUTPUT_ROLE_OCCUPIED",
                variant="naming",
                details={"column": next(str(c) for c in columns if columns.count(c) > 1)},
                message="An output column name conflicts with a retained role or feature.",
            )
        keys = set(main["index"])
        if join == "outer":
            for item in items:
                keys.update(item["index"])
        count, width = len(keys), len(feature_sources)
        enforce_limit(count, LIMITS["output_rows"], "Merge output", "rows", REDUCE_TRANSFORM, budget="output_rows")
        enforce_limit(
            count * width,
            LIMITS["feature_cells"],
            "Merge feature output",
            "cells",
            REDUCE_TRANSFORM,
            budget="feature_cells",
        )
        enforce_limit(
            count * len(columns),
            LIMITS["output_cells"],
            "Merge output",
            "cells",
            REDUCE_TRANSFORM,
            budget="output_cells",
        )
        entities = list(
            dict.fromkeys(e for item in [main, *(s for s in items if s is not main)] for e, _ in item["index"])
        )
        order = {e: i for i, e in enumerate(entities)}
        ordered = sorted(keys, key=lambda k: (order[k[0]], k[1]))
        from .merge_artifacts import _missing_reason, _parent_rows, _reference_count

        parents = _parent_rows(items)
        references = 0
        for item in items:
            sid = item["source_id"]
            for key in ordered:
                row = item["index"].get(key)
                if row is None:
                    continue
                for feature in item["roles"]["feature_cols"]:
                    cell = parents[sid][row]["cells"][feature] if sid in parents else {}
                    references += _reference_count(cell)
        enforce_limit(
            references,
            LIMITS["contribution_references"],
            "Merge cell contributions",
            "references",
            REDUCE_TRANSFORM,
            budget="contribution_references",
        )
        byte_bound = 2 * sum(len(c.encode()) + 3 for c in columns)
        for entity, point in ordered:
            row = main["index"].get((entity, point))
            meta_bytes = sum(len(str(main["frame"].at[row, c]).encode()) for c in retained) if row is not None else 0
            byte_bound += 2 * (len(entity.encode()) + meta_bytes) + 48 + width * 26 + 3 * len(columns)
        enforce_limit(
            byte_bound,
            LIMITS["output_bytes"],
            "Estimated merge output",
            "bytes",
            REDUCE_TRANSFORM,
            budget="output_bytes",
        )
        rows = [
            {"entity": e, "time_ns": t, "source_rows": {s["source_id"]: s["index"].get((e, t)) for s in items}}
            for e, t in ordered
        ]
        features = {}
        by_source = {}
        for item in items:
            sid = item["source_id"]
            selected = [item["index"][k] for k in ordered if k in item["index"]]
            by_source[sid] = {
                "input_rows": len(item["frame"]),
                "matched_keys": len(selected),
                "unmatched_output_keys": count - len(selected),
                "output_key_denominator": count,
                "excluded_rows": sorted(set(item["frame"].index) - set(selected)),
            }
            for feature in item["roles"]["feature_cols"]:
                finite = int(np.isfinite(item["frame"].loc[selected, feature].to_numpy()).sum())
                features[feature] = {
                    "finite": finite,
                    "original_missing": len(selected) - finite,
                    "unmatched": count - len(selected),
                }
                if sid in parents:
                    reasons = {}
                    for row in selected:
                        if not np.isfinite(item["frame"].at[row, feature]):
                            reason = _missing_reason(parents[sid][row]["cells"][feature])
                            reasons[reason] = reasons.get(reason, 0) + 1
                    features[feature].update(original_missing=0, parent_missing=reasons)
        source_digest = content_sha256({s["source_id"]: s["facts"]["sha256"] for s in items})
        roles = dict(
            main["roles"],
            feature_cols=list(feature_sources),
            label_col=main["roles"]["label_col"] if main["roles"]["label_col"] in retained else None,
        )
        result.update(
            status="ready",
            primary=primary,
            sources=source_bindings,
            rows=rows,
            columns=columns,
            roles=roles,
            retained=retained,
            feature_sources=feature_sources,
            split=None,
            feature_semantics=prepare_feature_semantics(units, list(feature_sources), source_digest),
            preview={
                "output_rows": count,
                "feature_cells": count * width,
                "sources": by_source,
                "features": features,
                "split_status": "unsplit",
                "estimated_csv_bytes_upper_bound": byte_bound,
            },
        )
        for item in items:
            if file_sha256(item["path"]) != item["facts"]["sha256"]:
                raise refusal(
                    ValueError("Source changed while planning"),
                    "SOURCE_CHANGED",
                    variant="during_read",
                    message="The source changed before the local read completed.",
                    details={"check": "during_read", "stage": "merge"},
                )
    except Clarification as error:
        result.update(status="needs_clarification", unresolved=[str(error)], **entries.asked(error))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        blocked(result, error)
    result["sha256"] = content_sha256(result)
    plan_bytes = len((json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    try:
        enforce_limit(
            plan_bytes, LIMITS["declaration_bytes"], "Merge plan", "bytes", REDUCE_TRANSFORM, budget="declaration_bytes"
        )
    except ValueError as error:
        result = dict(
            schema=PLAN_SCHEMA,
            status="blocked",
            unresolved=[],
            errors=[str(error)],
            **entry(error),
            limits=dict(LIMITS),
            **identity,
        )
        result["sha256"] = content_sha256(result)
    return result


def create_merge_plan(sources, join=None, primary=None, entity_meaning=None, single_series=False, preserve_split=False):
    """Plan two to four declared wide sources without producing data.

    Parameters
    ----------
    sources : list of dict
        Ordered source_id/path/roles/timezone, unit and metadata projections,
        with at most one verified reshape/temporal parent per source.
    join : str or None
        Explicit left or outer key set. Missing intent requires clarification.
    primary : str or None
        Declared source ID, defaulting to the first source.
    entity_meaning : str or None
        Confirmation that entity identifiers denote the same entities.
    single_series : bool
        Explicit consent for all inputs without an entity role to be one series.
    preserve_split : bool
        True is unsupported; merging always creates an unsplit source.

    Returns
    -------
    dict
        Content-bound ready, needs_clarification or blocked contract.
    """
    return _create(sources, join, primary, entity_meaning, single_series, preserve_split)


def validate_merge_plan(plan, *, snapshots=None, verify=False):
    """Recompute a ready contract; inspectors may read its bundled snapshots.

    Parameters
    ----------
    plan : dict
        Unchanged ready plan.
    snapshots : dict or None
        Internal source_id-to-snapshot paths; original declarations remain bound.

    Returns
    -------
    dict
        The validated unchanged plan.
    """
    remedy = "Run ai4ts-cli data merge plan with the verified sources and confirmed settings."
    if plan.get("schema") != PLAN_SCHEMA:
        raise refusal(
            ValueError(f"Merge plan/source/parent/implementation changed. {remedy}"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The merge plan differs from its recorded content or replay.",
            details={"plan_kind": "merge", "path": "plan.json", "check": "replay"},
        )
    if plan.get("status") != "ready":
        raise PlanNotReady(plan, "merge")
    identity = preparation_plan_identity(plan, MERGE_SEMANTICS, MERGE_RESULT_VERSIONS, remedy, verify)
    rebuilt = _create(**plan["request"], snapshots=snapshots, _identity=identity)
    if rebuilt != plan:
        files = [
            (
                (bound.get("source") or {}).get("sha256"),
                item.get("path") if snapshots is None else snapshots.get(item.get("source_id")),
            )
            for item, bound in zip(plan["request"]["sources"], plan.get("sources") or ())
        ]
        refuse_replay(rebuilt, "merge", plan, files)
        raise refusal(
            ValueError(f"Merge plan/source/parent/implementation changed. {remedy}"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The merge plan differs from its recorded content or replay.",
            details={"plan_kind": "merge", "path": "plan.json", "check": "replay"},
        )
    return plan


def run_merge(plan, output, timeout=60):
    """Produce a ready merge into a new directory within (0, 60] seconds."""
    from ..temporal.artifacts import supervise

    return supervise("run", ".", plan, safe_path(output), timeout, kind="merge")


def inspect_merge_result(result, timeout=30):
    """Independently inspect saved data within (0, 30] seconds, without production."""
    receipt = _inspect_merge_receipt(result, timeout)
    # The plan digest binds the CLI's second read, not the historical Python return shape.
    return {key: value for key, value in receipt.items() if key != "plan_sha256"}


def _inspect_merge_receipt(result, timeout=30):
    """Include the verified plan binding for the command adapter."""
    from ..temporal.artifacts import supervise

    return supervise("inspect", result, None, None, timeout, kind="merge")


def merge_context(result, csv_path, roles=None):
    """Verify the unique unsplit derived source for a downstream consumer."""
    from ..temporal import artifacts as temporal_artifacts
    from .merge_artifacts import _verify

    supplied = declaration(result) if isinstance(result, dict) else None
    root = safe_path(supplied["path"] if supplied else result)
    digest = file_sha256(root / "result.json")
    if supplied and (
        set(supplied) != {"path", "result_sha256", "derived_sha256"} or supplied["result_sha256"] != digest
    ):
        raise refusal(
            ValueError("Merge reference changed"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The merge evidence differs from its bound reference.",
            details={"field": "merge", "check": "reference"},
        )
    verified = _verify(root) if temporal_artifacts._IN_WORKER else inspect_merge_result(root)
    if verified["status"] != "success" or file_sha256(csv_path) != verified["derived_sha256"]:
        raise forward_failure(
            ValueError("Merge result verification/source binding failed: " + verified.get("error", "unknown")), verified
        )
    if supplied and supplied["derived_sha256"] != verified["derived_sha256"]:
        raise refusal(
            ValueError("Merge derived identity changed"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The merge evidence differs from its bound derived identity.",
            details={"field": "merge", "check": "derived_identity"},
        )
    if file_sha256(root / "result.json") != digest:
        raise refusal(
            ValueError("Merge result changed while reading"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            message="The merge evidence differs from its bound read.",
            details={"field": "merge", "check": "read"},
        )
    bound = verified["roles"]
    if roles is not None:
        requested = dict(copy.deepcopy(bound), **roles)
        if (
            set(roles) - set(bound)
            or not requested["feature_cols"]
            or len(set(requested["feature_cols"])) != len(requested["feature_cols"])
            or not set(requested["feature_cols"]).issubset(bound["feature_cols"])
            or any(requested[k] != bound[k] for k in bound if k != "feature_cols")
        ):
            raise refusal(
                ValueError("Merge derived roles conflict"),
                "PLAN_OVERRIDE_MISMATCH",
                variant="inherit",
                message="The current roles differs from the verified declaration.",
                details={"check": "roles", "field": "roles"},
            )
        bound = requested
    semantics = verified["feature_semantics"]
    if bound["feature_cols"] != semantics["feature_columns"]:
        semantics = prepare_feature_semantics(
            {f: semantics["units"][f] for f in bound["feature_cols"]}, bound["feature_cols"], verified["derived_sha256"]
        )
    return {
        "reference": {"path": str(root), "result_sha256": digest, "derived_sha256": verified["derived_sha256"]},
        "roles": bound,
        "feature_semantics": semantics,
        "split": None,
    }
