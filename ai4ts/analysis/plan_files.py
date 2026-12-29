"""Read source-matching confirmations and publish analysis plans."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.data_protocols.preparation.registry import file_sha256

from ..refusals import mapping, refusal, require_record, stated, text
from .artifacts import read_json, write_json


def read_confirmed_plan(input_path, plan_path):
    if not plan_path:
        return None
    prior = read_json(plan_path)
    require_record({"plan": prior}, {"plan": mapping}, path="--confirmed-plan")
    require_record(prior, {"source": mapping}, path="--confirmed-plan")
    if prior:
        declared = dict(prior)
        digest = declared.pop("sha256", None)
        if content_sha256(declared) != digest or prior["source"].get("sha256") != file_sha256(input_path):
            raise stated(
                ValueError("Confirmed fields do not match this source/plan"),
                "Supply the original matching --confirmed-plan.",
                requires_approval=False,
            )
        require_record(prior, CONFIRMED, path="--confirmed-plan")
        reused = {key: check for key, check in REUSED.items() if key in prior["request"]}  # absent is reused as None
        require_record(prior["request"], reused, path="--confirmed-plan")
    return prior


def _optional(check):
    return lambda value: value is None or check(value)


def _roles(value):
    names = ("sample_id_col", "timestamp_col", "label_col")
    return value is None or (
        isinstance(value, dict)
        and isinstance(value.get("feature_cols"), list)
        and all(isinstance(name, str) for name in value["feature_cols"])
        and all(value.get(key) is None or isinstance(value[key], str) for key in names)
    )


def _semantics(value):
    return value is None or (
        isinstance(value, dict) and isinstance(value.get("units"), dict) and isinstance(value.get("source_sha256"), str)
    )


def _whole(value):
    return type(value) is int


def _numbers(value):
    return isinstance(value, list) and all(type(item) in (int, float) for item in value)


# A confirmation is a sealed analysis plan in one of its own states; only these fields are reused from it.
CONFIRMED = {
    "schema": lambda value: value == "timeseries-analysis-plan-v1",
    "status": lambda value: value in ("ready", "needs_clarification", "blocked"),
    "request": mapping,
    "roles": _roles,
    "feature_semantics": _semantics,
}
REUSED = {
    "period": _optional(_whole),
    "period_range": _optional(_numbers),
    "expected_frequency": _optional(text),
    "time_basis": _optional(text),
    "timezone": _optional(text),
    "seasonal_period": _optional(_whole),
    "feature_units": _optional(mapping),
}


def write_analysis_plan(result, output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise refusal(
            FileExistsError("Choose a new plan directory"),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            message="The requested output destination already exists.",
            details={"output_kind": "analysis_plan"},
        )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", result)
    text = [
        "# Analysis preview",
        "",
        "Status: " + result["status"],
        "",
        "No statistical/forecasting backend was called.",
        "Ready means executable, not scientifically validated or production supported.",
        "",
        "```json",
        json.dumps(
            {k: result.get(k) for k in ("roles", "scope", "groups", "applicability", "budget", "unresolved", "errors")},
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]
    (output / "preview.md").write_text("\n".join(text), encoding="utf-8")
    return output
