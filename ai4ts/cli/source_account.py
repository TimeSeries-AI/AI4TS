"""Present the shared column account through CLI result envelopes."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0


def describe(value, account):
    from ai4ts.decisions import merge

    if account is None:
        return value
    value = dict(value, column_account=account)
    if account["questions"] and value["status"] in ("success", "ready", "needs_clarification"):
        # Texts are display; structured questions merge by origin, reason and typed details, never by text.
        texts = list(dict.fromkeys([*account["questions"], *value.get("unresolved", ())]))
        questions = merge([*account.get("decisions", ()), *value.get("questions", ())])
        return dict(value, status="needs_clarification", unresolved=texts, questions=questions)
    return value


def describe_csv(
    value,
    path,
    roles=None,
    composition=None,
    run="compose",
    readings=None,
    result=False,
    observed=None,
    duplicate_policy=None,
):
    """OBSERVED, when given, receives (PATH, digest) as the reader saw it."""
    from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv

    facts = inspect_csv(
        path,
        _roles=roles,
        _composition=composition,
        _run=run,
        _readings=readings,
        _result=result,
        _duplicate_policy=duplicate_policy,
    )
    if observed is not None:
        observed.append((path, facts["sha256"]))
    return describe(value, facts["column_account"])


def describe_result(value, roles=None, observed=None):
    """Account for a verified result's columns; ROLES confirmed by the caller refine the recorded ones."""
    from pathlib import Path

    from ai4ts.data_protocols.preparation.composition import SCHEMA

    if value["status"] != "success":
        return value
    path = value.get("data") or Path(value["result"]) / "data.csv"
    composition = value if value.get("schema") == SCHEMA else None
    if value.get("schema") == "timeseries-entity-selection-v1":
        from ..refusals import refusal

        for key in ("sample_id_col", "timestamp_col"):
            if (roles or {}).get(key) not in (None, value[key]):
                raise refusal(
                    ValueError("Role conflicts with selected history."),
                    "PLAN_OVERRIDE_MISMATCH",
                    variant="inherit",
                    details={"field": key, "check": "roles"},
                )
        composition = value
    roles = {**(value.get("roles") or {}), **(roles or {})} or None
    return describe_csv(value, path, roles, composition, result=True, observed=observed)
