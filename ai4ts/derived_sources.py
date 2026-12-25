"""Recognize saved derived results by their receipts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

RESULT_OPTIONS = {
    "timeseries-entity-selection-v1": "temporal_result",
    "timeseries-composition-v1": "temporal_result",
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


def result_receipt(root):
    """The saved result recorded in ROOT, or None when ROOT has no result.json or a foreign one.

    A result.json that is present but cannot be read or decoded is refused, so that a saved result never loses its
    lineage by being read as raw data.
    """
    root = Path(root).absolute()
    if not os.path.lexists(root / "result.json"):
        return None
    from .data_protocols.temporal.sources import declaration
    from .refusals import refusal

    try:
        saved = declaration(root / "result.json")
    except OSError as error:
        raise refusal(
            OSError(f"result.json in {root} cannot be read: {error.strerror or error}."),
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details={"path": "result.json"},
        ) from error
    except ValueError as error:
        raise refusal(
            ValueError(f"result.json in {root} is not a readable result record."),
            "RESULT_RECEIPT_INVALID",
            variant="restore",
            details={"path": "result.json"},
        ) from error
    if result_option(saved):
        return saved
    schema = saved.get("schema")
    if isinstance(schema, str) and schema.startswith("timeseries-"):
        raise refusal(
            ValueError("This result uses an unknown schema from a later version of AI4TS. Upgrade AI4TS."),
            "RESULT_RECEIPT_INVALID",
            variant="upgrade",
            details={"path": "result.json"},
        )
    return None


def result_reference(input_path):
    """The plan keyword that hands INPUT_PATH over as its saved result, ``{option: directory}``, or ``{}``.

    For a library caller, as ``--input`` is handed over as ``--result`` in the CLI: a plan given the reference
    verifies the result and keeps the readings it recorded. Only a result's own data.csv is one; a copy of its data
    under another name, or a plain CSV, gives ``{}``. A receipt that cannot be read is refused.
    """
    found = input_result(input_path)
    if found is None or Path(input_path).absolute() != found[0] / "data.csv":
        return {}
    option = result_option(found[1])
    return {option: str(found[0])} if option else {}


def _bound_receipt(input_path, binding):
    """The receipt of the result a plan verified, BINDING (``{path, result_sha256, derived_sha256}``), of INPUT_PATH.

    The receipt and INPUT_PATH must have the bytes the plan verified: otherwise the read is refused as a binding
    mismatch before the receipt is parsed. Nothing is replayed, so a finished analysis does not need the result's
    original sources.
    """
    from .data_protocols.preparation.registry import file_sha256
    from .refusals import refusal

    def digest(path):
        return file_sha256(path) if path.is_file() and not path.is_symlink() else None

    root = Path(binding["path"]).absolute()
    receipt = root / "result.json"
    found = digest(receipt)
    saved = None
    if found == binding["result_sha256"] and digest(Path(input_path)) == binding["derived_sha256"]:
        saved = result_receipt(root)
    if saved is None or digest(receipt) != found:
        raise refusal(
            ValueError(f"The result in {root} differs from the one its plan verified"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            details={"field": "temporal", "check": "reference"},
            message="The temporal evidence differs from its bound reference.",
        )
    return saved


def recorded_timezone(input_path, timestamp_col, *, plan=None):
    """The time zone a saved composition recorded for its clock TIMESTAMP_COL, or None.

    INPUT_PATH must be the composition's own data.csv, with the bytes it recorded; any other file, result or clock
    gives None. A receipt that cannot be read is refused. When PLAN verified that composition (``temporal_result``),
    its receipt is read only with the bytes the plan verified.
    """
    binding = (plan or {}).get("temporal_result")
    if binding and Path(input_path).absolute() == Path(binding["path"]).absolute() / "data.csv":
        saved = _bound_receipt(input_path, binding)
    elif result_reference(input_path):  # only a result's own data.csv; a copy or a plain CSV records nothing
        saved = input_result(input_path)[1]
    else:
        return None
    from .data_protocols.preparation.composition import SCHEMA
    from .data_protocols.preparation.registry import file_sha256

    if (
        saved.get("schema") not in (SCHEMA, "timeseries-entity-selection-v1")
        or saved.get("status") != "success"
        or saved.get("output_timestamp" if saved["schema"] == SCHEMA else "timestamp_col") != timestamp_col
        or saved.get("derived_sha256") != file_sha256(input_path)
    ):
        return None
    return saved.get("timezone") or ("UTC" if saved.get("calendar_days") else None)


def input_result(input_path):
    """(root, receipt) when INPUT_PATH holds a saved result's data: its data.csv, or a copy of it beside its receipt.

    A copy is a regular file that the receipt does not record, with the recorded data's bytes: a recorded file such as
    the original source.csv keeps its own identity even when its bytes are equal. Links are not followed: path safety
    stays with each reader.
    """
    source = Path(input_path).absolute()
    if not source.is_file():
        return None
    root = source.parent
    if source.name == "data.csv":
        saved = result_receipt(root)
        return None if saved is None else (root, saved)
    if source.is_symlink():
        return None
    try:
        saved = result_receipt(root)
    except (OSError, ValueError):
        return None  # a receipt that cannot be read names no other file as its data
    if saved is None or source.name in (saved.get("files") or {}):
        return None
    from .data_protocols.preparation.registry import file_sha256

    return (root, saved) if file_sha256(source) == saved.get("derived_sha256") else None


def refuse_saved_result(input_path, variant):
    """Refuse a saved result's data.csv where only original sources are read: its lineage and units would be lost."""
    found = input_result(input_path)
    if found is None:
        return
    from .refusals import refusal

    root, saved = found
    raise refusal(
        ValueError(f"{input_path} holds the data of a saved result, not an original source."),
        "RESULT_INPUT_UNSUPPORTED",
        variant=variant,
        details={"path": str(root), "schema": saved["schema"]},
    )
