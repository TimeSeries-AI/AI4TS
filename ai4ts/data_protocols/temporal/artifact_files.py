"""Bounded file access and validation for preparation artifacts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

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
        raise ValueError("Unsafe artifact path")
    path = root / relative
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Artifact symlinks are unsupported")
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Missing or unsafe artifact")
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
    return json.loads(_read(root, name).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)
