"""Recognize saved derived sources and verify temporal handoff digests."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

RESULT_OPTIONS = {
    "timeseries-date-part-composition-v1": "temporal_result",
    "timeseries-temporal-result-v1": "temporal_result",
    "timeseries-reshape-result-v1": "reshape_result",
    "timeseries-merge-result-v1": "merge_result",
}


def read_result_manifest(root):
    """Read the complete bounded manifest once, retaining its actual failure."""
    from .data_protocols.temporal.sources import declaration

    saved = declaration(root / "result.json")
    if result_option(saved) is None:
        raise ValueError("Unsupported result schema")
    return saved


def result_manifest(root):
    """Optional handoff detection never requires a readable result."""
    try:
        return read_result_manifest(root)
    except (OSError, ValueError):
        return None


def result_option(saved):
    schema = saved.get("schema") if saved else None
    return RESULT_OPTIONS.get(schema) if isinstance(schema, str) else None


def temporal_handoff(input_path):
    """Return the canonical temporal CSV and whether it matches its manifest."""
    source = Path(input_path).absolute()
    if source.name != "data.csv" or not source.is_file():
        return None
    root = source.parent
    saved = result_manifest(root)
    if result_option(saved) != "temporal_result":
        return None

    from .data_protocols.preparation.registry import file_sha256

    return source, file_sha256(source) == saved.get("derived_sha256")
