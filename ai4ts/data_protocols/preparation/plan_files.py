"""Read and publish source-bound ingestion plan files."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from ...refusals import refusal
from ..contracts.fingerprints import content_sha256
from .ingestion_preview import render_ingestion_preview


def write_ingestion_plan(plan, output_path, *, legacy=False, description=None):
    from ..temporal.artifacts import write_json

    if legacy:
        output = Path(output_path)
        output.mkdir(parents=True, exist_ok=False)
        text = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        (output / "plan.json").write_text(text, encoding="utf-8")
        (output / "preview.md").write_text(render_ingestion_preview(plan), encoding="utf-8")
    else:
        output = Path(output_path).absolute()
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "plan.json", plan)
        with (output / "preview.md").open("x", encoding="utf-8") as stream:
            stream.write(render_ingestion_preview(plan))
    if description:
        write_json(output / "column-account.json", {"plan_sha256": plan["sha256"], **description})
    return output


def _not_finite(constant):
    raise ValueError(f"A plan value is not finite JSON: {constant}")


def read_ingestion_plan(plan_path):
    """Read a saved ingestion plan: a JSON object of a supported version whose content matches its digest."""
    with plan_path.open(encoding="utf-8") as stream:
        try:
            plan = json.load(stream, parse_constant=_not_finite)
        except ValueError as error:  # also JSONDecodeError and UnicodeDecodeError
            raise refusal(
                error,
                "PLAN_KIND_MISMATCH",
                variant="matching",
                message="The supplied plan is not valid JSON.",
                details={"expected_kind": "ingestion"},
            )
    if (
        not isinstance(plan, dict)
        or "schema" in plan
        or type(plan.get("version")) is not int
        or plan["version"] not in (1, 2)
    ):
        raise refusal(
            ValueError("Expected a supported AI4TS ingestion plan (version 1 or 2)"),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            message="The supplied plan does not describe the requested operation or a supported plan kind.",
            details={"expected_kind": "ingestion"},
        )
    content = {key: item for key, item in plan.items() if key not in ("sha256", "execution_identity")}
    if plan.get("sha256") != content_sha256(content):
        raise refusal(
            ValueError("Plan content fingerprint mismatch"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The ingestion plan differs from its recorded content or replay.",
            details={"plan_kind": "ingestion", "path": "plan.json", "check": "digest"},
        )
    return plan
