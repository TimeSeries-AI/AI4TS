"""Publish preparation plans and their human-readable previews."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ...refusals import refusal
from .artifacts import write_json


def write_temporal_plan(value, output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise refusal(
            FileExistsError("Choose a new temporal plan directory"),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            message="The requested output destination already exists.",
            details={"output_kind": "temporal_plan"},
        )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", value)
    preview = {
        key: value.get(key)
        for key in ("status", "request", "roles", "preview", "limits", "budget", "unresolved", "errors")
    }
    with (output / "preview.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# Temporal preparation preview\n\nNo numerical output, imputation or model was produced.\n\n```json\n"
            + json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n```\n"
        )
    return output
