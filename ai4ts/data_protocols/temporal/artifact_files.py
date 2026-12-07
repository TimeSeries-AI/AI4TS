"""Bounded file access and validation for preparation artifacts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

from ...refusals import refusal
from ..contracts.limits import MAX_ARTIFACT_BYTES, REDUCE_TRANSFORM, enforce_limit

LIMITATIONS = [
    "Time preparation does not impute measurements, certify IID or establish model applicability.",
    "Aggregates are irreversible derived values, not original observations or anti-aliased signal reconstruction.",
    "Bucket end labels do not certify real-time data availability or complete sampling.",
    "No original fitted scaler, model, threshold or training state is inherited.",
]


def _read(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise refusal(
            ValueError("Unsafe artifact path"),
            "ANALYSIS_FILE_UNSAFE",
            variant="restore",
            details={"path": "result.json", "check": "path_escape"},
        )
    path = root / relative
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise refusal(
                ValueError("Artifact symlinks are unsupported"),
                "ANALYSIS_FILE_UNSAFE",
                variant="restore",
                details={"path": "result.json", "check": "symlink"},
            )
    locus = str(relative) if len(str(relative).encode("utf-8")) <= 256 else "result.json"
    if not path.is_file():
        raise refusal(
            ValueError("Missing or unsafe artifact"),
            "ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": locus, "artifact": "result artifact", "check": "file_missing"},
        )
    if not path.resolve().is_relative_to(root.resolve()):
        raise refusal(
            ValueError("Missing or unsafe artifact"),
            "ANALYSIS_FILE_UNSAFE",
            variant="restore",
            details={"path": locus, "check": "path_escape"},
        )
    enforce_limit(
        path.stat().st_size,
        MAX_ARTIFACT_BYTES,
        f"Artifact {name}",
        "bytes",
        REDUCE_TRANSFORM,
        budget="artifact_bytes",
        bound=True,
    )
    return path


def _json(root, name):
    path = _read(root, name)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": path.name[:256], "field": "json", "check": "decode"},
        )
    except OSError as error:
        if isinstance(error, FileNotFoundError):
            raise refusal(
                error,
                "ANALYSIS_ARTIFACT_MISSING",
                variant="restore",
                details={"path": path.name[:256], "artifact": "result artifact", "check": "file_missing"},
            )
        raise refusal(
            error,
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details={"path": str(path)[:256], "error": type(error).__name__},
        )


def _require(condition, message, *, reason=None, variant=None, details=None):
    if not condition:
        error = ValueError(message)
        if reason is not None:
            error = refusal(error, reason, variant=variant, details=details)
        raise error
