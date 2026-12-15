"""Present data queries for tsa-cli/1 after collecting live decisions and writing legacy records."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path


def _path(value):
    value = os.fspath(value)  # a Path's replace() would rename the file
    if not os.path.isabs(value) and ".." in value.replace("\\", "/").split("/"):
        value = os.path.abspath(value)
    return {"path": value, "base": "absolute" if os.path.isabs(value) else "cwd"}


def _written(role, path, *, usable=True, digest=None, access="written"):
    file = Path(path)
    exists = file.is_file()
    item = {"role": role, "access": access, "path": _path(path), "exists": exists, "usable": exists and usable}
    if exists and digest is not None:
        item.update(sha256=digest, bytes=file.stat().st_size)
    return item


def _columns(account, data):
    entities = set(account["entity_candidates"])
    clocks = set(account["timestamp_candidates"])
    non_finite = account.get("non_finite", {})
    types = data.pop("feature_types", {})
    stats = data.get("dataset_stats", {})
    rates = stats.pop("per_feature_missing_rate", {})
    domains = stats.pop("per_feature_value_domain", {})
    for position, name in enumerate(account["header"]):
        item = dict(account["columns"][name], column=name, position=position)
        item.update(entity_candidate=name in entities, timestamp_candidate=name in clocks)
        if name in non_finite:
            item["non_finite"] = non_finite[name]
        if name in types:
            item["profile"] = {"feature_type": types[name], "missing_rate": rates[name], "value_domain": domains[name]}
        yield item


def _support(header, features):
    return [dict(column=name, **features[name]) for name in header if name in features]


def _time_data(data, header, verified):
    data.get("source", {}).pop("candidates", None)
    if "derived_reference" in data:
        data["derived_result"] = data.pop("derived_reference")
    if data["status"] != "ready":
        data.pop("grid", None)
    if not verified:
        for name in (
            "roles",
            "requires_normalization",
            "entities",
            "finite_support",
            "entity_count",
            "regular_step_seconds",
            "duplicate_row_count",
            "reversed_row_count",
        ):
            data.pop(name, None)
        return
    for entity in data["entities"]:
        entity.pop("missing_time_points")
    data["finite_support"] = _support(header, data["finite_support"])
    if grid := data.get("grid"):
        grid["features"] = _support(header, grid["features"])
        data["grid_limits"] = grid.pop("limits")


def query_data(command, data, ctx):
    if command == "data convert":
        data["artifacts"] = [_written("data", data.pop("path"))]
        return data
    if detail := data.pop("artifacts", {}).get("detail"):
        path = ctx.meta.get("record_output") or detail["path"]
        data["artifacts"] = [_written("record", path, usable=data["status"] != "blocked", digest=detail["sha256"])]
    account = data.pop("column_account", None)
    if command == "data time-basis" and "finite_support" in data:
        _time_data(data, account["header"] if account else (), ctx.meta.get("time_scan_verified", False))
    if account and data["status"] != "blocked":
        data["columns"] = list(_columns(account, data))
        data["sample_rows"] = account["sample_rows"]
    if parent := data.get("derived_result"):
        parent["path"] = _path(ctx.params.get("result") or parent["path"])
    for key in ("stage", "status", "summary_schema", "truncated", "errors", "error", "unresolved", "notices"):
        data.pop(key, None)
    return data
