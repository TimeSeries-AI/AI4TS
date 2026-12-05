"""Present the shared column account through CLI result envelopes."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0


def describe(value, account):
    if account is None:
        return value
    value = dict(value, column_account=account)
    if account["questions"] and value["status"] in ("success", "ready", "needs_clarification"):
        questions = list(dict.fromkeys([*account["questions"], *value.get("unresolved", ())]))
        return dict(value, status="needs_clarification", unresolved=questions)
    return value


def describe_csv(value, path, roles=None, composition=None):
    from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv

    facts = inspect_csv(path, _roles=roles, _composition=composition)
    return describe(value, facts["column_account"])


def describe_result(value):
    from pathlib import Path

    from ai4ts.data_protocols.preparation.composition import SCHEMA

    if value["status"] != "success":
        return value
    path = value.get("data") or Path(value["result"]) / "data.csv"
    composition = value if value.get("schema") == SCHEMA else None
    return describe_csv(value, path, value.get("roles"), composition)
