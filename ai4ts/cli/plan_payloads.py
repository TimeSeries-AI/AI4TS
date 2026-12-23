"""Present data plans for tsa-cli/1 after collecting live decisions and writing the saved plans."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import click

from .. import tsa_cli_core as core
from .query_payloads import _columns, _written

COMMANDS = ("data plan", "data temporal plan", "data reshape plan", "data merge plan", "data plan-summary")
# Facts of a plan that are measured only once it is ready.
READY_FACTS = ("windows", "unknown_future_windows", "parameters", "shared_split")
# The statuses an ingestion plan is saved with (round 8 §5.1).
PLAN_STAGES = ("ready", "needs_clarification", "needs_preparation", "blocked")


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _account_shape(account, plan):
    """Whether a saved column account has the shape its producer writes, for the plan that verified."""
    if not isinstance(account, dict):
        return False
    header, columns = account.get("header"), account.get("columns")
    if not _strings(header) or not header or len(set(header)) != len(header):
        return False
    if (plan.get("source") or {}).get("columns") not in (None, header):
        return False  # the account describes another header than the plan read
    if not isinstance(columns, dict) or set(columns) != set(header):
        return False
    for entry in columns.values():
        if not isinstance(entry, dict) or not isinstance(entry.get("evidence"), dict):
            return False
        if not all(isinstance(entry.get(key), str) for key in ("role", "origin", "reason")):
            return False
    for key in ("entity_candidates", "timestamp_candidates"):
        if not _strings(account.get(key)) or not set(account[key]) <= set(header):
            return False
    # Every saved account carries both rule maps: they arrived within hours of the file, before any release.
    if not all(isinstance(account.get(key), dict) for key in ("timestamp_rules", "value_rules")):
        return False
    if "non_finite" in account and not isinstance(account["non_finite"], dict):
        return False
    rows = account.get("sample_rows")
    return isinstance(rows, list) and all(
        isinstance(row, list) and len(row) == len(header) and all(cell is None or isinstance(cell, str) for cell in row)
        for row in rows
    )


def valid_account(account, plan):
    """Whether a saved column account can be presented as the declared public columns (round 8 §6.7).

    The account's own shape is checked first; the projected columns are then checked against the registry.
    """
    from .agent_contract import PAYLOADS

    if not _account_shape(account, plan):
        return False
    try:
        columns = list(_columns(account, {}))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    node = core.load_registry(PAYLOADS)["commands"]["data plan-summary"]["outcomes"]["ok"]["properties"]["columns"]
    return not core.payload_value_problems(node, columns, strict=True)


def bind_sources(sources, describe):
    """Run DESCRIBE, a second read of the planned sources, and keep it only if it read the sources the plan recorded.

    SOURCES lists (path, digest) for each planned source entry, as its plan recorded it; two entries may read one
    path. DESCRIBE(observed) appends (path, digest) to OBSERVED for every read, as its reader saw it. The read is kept
    when the sources match before it, every observed digest is the one planned for its path, every planned path was
    read, and they match after it. An observed mismatch is never redeemed: not by a later read of the same path, nor
    by a later failure. Otherwise the machine response refuses with SOURCE_CHANGED and publishes no columns, while the
    written plan keeps its stage and artifacts. A read that fails on unchanged sources, with nothing mismatched
    observed, raises as before. Human output is unchanged.
    """
    from ai4ts.data_protocols.preparation.registry import file_sha256

    from ..refusals import refusal
    from .agent_contract import machine_requested

    if not machine_requested():
        return describe([])
    planned = {}
    for path, digest in sources:
        planned.setdefault(path, set()).add(digest)

    def same():
        try:
            return all(len(digests) == 1 and file_sha256(path) in digests for path, digests in planned.items())
        except OSError:
            return False

    def mismatched():
        return any(digest not in planned.get(path, ()) for path, digest in observed)

    observed, value = [], None
    if same():
        try:
            value = describe(observed)
        except Exception:
            if same() and not mismatched():
                raise  # the planned source itself cannot be described
    if value is None or mismatched() or {path for path, _ in observed} != planned.keys() or not same():
        click.get_current_context().meta["plan_source_error"] = refusal(
            ValueError("Source changed after planning"),
            "SOURCE_CHANGED",
            variant="during_read",
            message="The source no longer matches the plan, so its columns are not reported.",
            details={"check": "during_read", "stage": "plan"},
        )
    return value


def _recorded(data):
    """The observed plan's entries in the fixed shapes of round 8 §6.3; display only."""
    stored = data.pop("recorded", None) or {}
    out = {}
    if stored.get("diagnostics"):
        out["diagnostics"] = [
            {
                key: value
                for key, value in (
                    ("reason", item.get("reason")),
                    ("category", item.get("category")),
                    ("severity", item.get("severity")),
                    ("message", item.get("message")),
                    ("details_json", core.encode(item["details"]) if "details" in item else None),
                    ("cause_json", core.encode(item["cause"]) if "cause" in item else None),
                )
                if value is not None
            }
            for item in stored["diagnostics"]
        ]
    if stored.get("questions"):
        out["questions"] = [_question(item) for item in stored["questions"]]
    for key in ("errors", "unresolved"):
        if texts := data.get(key):
            out[key] = list(texts)
    if step := data.pop("next_step", None):
        parameters = {key: value for key, value in step.items() if key not in ("operation", "reason")}
        out["preparation"] = {
            "operation": step["operation"],
            "parameters_json": core.encode(parameters),
            "reason": step["reason"],
        }
    return out


def _question(item):
    question = {
        key: value
        for key, value in (
            ("reason", item.get("reason")),
            ("text", item.get("question")),
            ("why", item.get("why")),
            ("target", item.get("target")),
            ("details_json", core.encode(item["details"]) if "details" in item else None),
        )
        if value is not None
    }
    if item.get("choices"):
        question["choices"] = [
            {
                key: value
                for key, value in (
                    ("id", choice.get("id")),
                    ("label", choice.get("label")),
                    ("value_json", core.encode(choice["value"]) if "value" in choice else None),
                )
                if value is not None
            }
            for choice in item["choices"]
        ]
    return question


def _merge_impact(impact):
    impact["sources"] = [dict(source=name, **facts) for name, facts in impact["sources"].items()]
    features = []
    for name, facts in impact["features"].items():
        item = dict(column=name, **{key: value for key, value in facts.items() if key != "parent_missing"})
        if "parent_missing" in facts:  # a verified parent's, even when empty
            item["parent_missing"] = [{"reason": key, "cells": count} for key, count in facts["parent_missing"].items()]
        features.append(item)
    impact["features"] = features


def plan_data(command, data, ctx):
    stage = ctx.meta.get("plan_status")
    usable = stage != "blocked"
    observed = command == "data plan-summary"
    files = data.pop("artifacts", {})
    # Paths in the form the user gave them (round 8 §6.2), not the absolute form the producer returns.
    if observed:
        plan_file = Path(ctx.params["plan_path"])
    else:
        plan_file = Path(ctx.params.get("output_path") or ctx.params["output"]) / "plan.json"
    access = "read" if observed else "written"
    artifacts = []
    if plan := files.get("plan"):
        artifacts.append(_written("plan", plan_file, usable=usable, digest=plan["sha256"], access=access))
    if preview := files.get("preview"):
        artifacts.append(
            _written("preview", plan_file.with_name("preview.md"), usable=usable, digest=preview["sha256"])
        )
    account_file = plan_file.with_name("column-account.json")
    if command in ("data plan", "data plan-summary") and plan and account_file.is_file():
        from ai4ts.data_protocols.preparation.registry import file_sha256

        artifacts.append(_written("evidence", account_file, digest=file_sha256(account_file), access=access))
    if detail := files.get("detail"):
        artifacts.append(_written("record", detail["path"], usable=usable, digest=detail["sha256"]))
    if artifacts:
        data["artifacts"] = artifacts

    columns = stage != "blocked" and "plan_source_error" not in ctx.meta
    if command in ("data plan", "data plan-summary"):
        # The saved column record holds the whole account; only its clipped sample stays for display.
        if (account := data.pop("column_account", None)) and columns:
            data["columns"] = list(_columns(account, {}))
            data["sample_rows"] = account["sample_rows"]
    elif command == "data merge plan":
        if (accounts := data.get("column_accounts")) and columns:
            data["columns"] = [
                dict(item, source=name) for name, account in accounts.items() for item in _columns(account, {})
            ]
    elif (account := data.get("column_account")) and columns:
        data["columns"] = list(_columns(account, {}))

    if (impact := data.get("impact")) is None:
        data.pop("impact", None)
    elif command == "data merge plan":
        _merge_impact(impact)
    if stage != "ready":
        for key in READY_FACTS:
            data.pop(key, None)
    kinds = data.pop("covariate_kinds", None) or {}
    if isinstance(roles := data.get("covariate_roles"), dict):
        data["covariate_roles"] = [
            {"column": name, "role": role, **({"kind": kinds[name]} if name in kinds else {})}
            for name, role in roles.items()
        ]
    if observed:
        if recorded := _recorded(data):
            data["recorded"] = recorded
    else:
        # The live diagnostics and questions report what the plan recorded.
        data.pop("recorded", None)
    for key in ("stage", "status", "summary_schema", "truncated", "errors", "error", "unresolved", "notices"):
        data.pop(key, None)
    for key in ("plan", "preview"):
        if isinstance(data.get(key), str):
            data.pop(key)
    if stage is not None:
        data["stage"] = stage
    return data
