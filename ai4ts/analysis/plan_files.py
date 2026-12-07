"""Read source-matching confirmations and publish analysis plans."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.data_protocols.preparation.registry import file_sha256

from ..refusals import refusal, stated
from .artifacts import read_json, write_json


def read_confirmed_plan(input_path, plan_path):
    prior = read_json(plan_path) if plan_path else None
    if prior:
        declared = dict(prior)
        digest = declared.pop("sha256", None)
        if content_sha256(declared) != digest or prior.get("source", {}).get("sha256") != file_sha256(input_path):
            raise stated(
                ValueError("Confirmed fields do not match this source/plan"),
                "Supply the original matching --confirmed-plan.",
                requires_approval=False,
            )
    return prior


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
