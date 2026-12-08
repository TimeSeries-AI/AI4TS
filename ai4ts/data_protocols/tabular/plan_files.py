"""Publish preparation plans and their human-readable previews."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ...refusals import refusal
from ..temporal.artifacts import write_json
from .merge_sources import safe_path


def write_reshape_plan(value, output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise refusal(
            FileExistsError("Choose a new reshape plan directory"),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            message="The requested output destination already exists.",
            details={"output_kind": "reshape_plan"},
        )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", value)
    preview = {
        k: value.get(k)
        for k in (
            "status",
            "request",
            "wide_roles",
            "preview",
            "candidates",
            "limits",
            "budget",
            "unresolved",
            "errors",
        )
    }
    with (output / "preview.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# Long-to-wide preview\n\nNo wide CSV, tensor or fitted state was produced.\n\n```json\n"
            + json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n```\n"
        )
    return output


def write_merge_plan(value, output):
    folder = safe_path(output)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "plan.json", value)
    with (folder / "preview.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# Exact merge preview\n\nNo merged CSV, tensors or fitted state produced.\n\n"
            + json.dumps(value.get("preview"), ensure_ascii=False, indent=2)
            + "\n"
        )
    return folder
