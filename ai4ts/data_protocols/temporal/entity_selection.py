"""Deterministic whole-entity selection from a verified wide table, without reading its measurements."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import hashlib
import io
import os
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

from ...derived_sources import input_result, result_option
from ...refusals import mapping, refusal, require_record, require_typed, text
from ..contracts.csv_records import csv_header, csv_records
from ..contracts.entries import forward_failure
from ..contracts.limits import (
    MAX_CSV_BYTES,
    MAX_DECLARATION_BYTES,
    MAX_SELECTION_INTEGER,
    MAX_SOURCE_CELLS,
    REDUCE_SOURCE,
    enforce_limit,
)
from ..metadata.feature_semantics import prepare_feature_semantics
from ..metadata.semantic_identity import producer_provenance, require_version
from ..preparation.registry import file_sha256
from ..tabular.merge_sources import safe_path
from .artifact_files import _read

SCHEMA = "timeseries-entity-selection-v1"
VERSION = "entity-selection/1"
DOMAIN = b"ai4ts/entity-selection/v1\0"


def _bound(condition, check):
    if not condition:
        raise refusal(
            ValueError(f"Entity selection differs from the bound parent or result ({check})"),
            "RESULT_BINDING_MISMATCH",
            variant="bound",
            details={"field": "temporal", "check": check},
        )


def _declaration(condition, field):
    if not condition:
        raise refusal(
            ValueError(f"Invalid entity selection {field}"),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": field},
        )


def _check(path, digest):
    if not path.is_file() or path.is_symlink() or file_sha256(path) != digest:
        raise refusal(
            ValueError("Source changed during entity selection"),
            "SOURCE_CHANGED",
            variant="during_read",
            details={"check": "during_read", "stage": "selection"},
        )


def _check_parent(path, digest, refs):
    for ref in refs.values():
        _check(Path(ref["path"]) / "result.json", ref["result_sha256"])
    _check(path, digest)


def _snapshot(path):
    if not path.is_file() or path.is_symlink():
        raise refusal(
            ValueError("Entity selection requires a regular source file"),
            "SOURCE_PATH_UNSAFE",
            variant="rerun",
            details={"path": path.name, "check": "file_kind"},
        )
    with path.open("rb") as stream:
        raw = stream.read(MAX_CSV_BYTES + 1)
    enforce_limit(len(raw), MAX_CSV_BYTES, "CSV input", "bytes", REDUCE_SOURCE, budget="csv_bytes")
    return raw


def _parent(path, references, sample_id_col, timestamp_col, digest):
    from .time_basis import _derived

    found = input_result(path)
    if found is None:
        _declaration(not references, "result")
        return {}, {}
    root, saved = found
    if path != root / "data.csv" or saved["schema"] == SCHEMA:
        raise refusal(
            ValueError("Use the full parent result, not a second selection or copy."),
            "RESULT_INPUT_UNSUPPORTED",
            variant="full_parent" if saved["schema"] == SCHEMA else "result_copy",
            details={"path": str(root), "schema": saved["schema"]},
        )
    key = result_option(saved)
    ref = references or {key: str(root)}
    _declaration(set(ref) == {key}, "result")
    origin = ref[key].get("path") if isinstance(ref[key], dict) else ref[key]
    _declaration(isinstance(origin, (str, Path)), "result")
    _declaration(safe_path(origin) == root, "result")
    context = _derived(path, None, **ref)
    _bound(context["reference"]["derived_sha256"] == digest, "source")
    roles, composition = context["roles"], context.get("composition") or {}
    if (
        composition.get("single_series")
        or (roles.get("timestamp_col") if roles else composition.get("output_timestamp")) != timestamp_col
        or (roles and roles.get("sample_id_col") != sample_id_col)
        or composition.get("sample_id_col") not in (None, sample_id_col)
        or sample_id_col in (composition.get("value_readings") or {})
    ):
        raise refusal(
            ValueError("Selection must retain the verified parent entity and timestamp columns."),
            "PLAN_OVERRIDE_MISMATCH",
            variant="inherit",
            details={"field": "roles", "check": "entity"},
        )
    return {key: context["reference"]}, context


def _records(raw):
    return csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline=""), strict=True)


def _population(raw, sample_id_col, timestamp_col):
    from ..profiling.dataset import _literal_columns

    try:
        raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise refusal(
            ValueError("The CSV is not valid UTF-8 text."),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
        ) from error
    reader = _records(raw)
    columns = csv_header(reader)
    _declaration(sample_id_col != timestamp_col and {sample_id_col, timestamp_col} <= set(columns), "roles")
    n, position = 0, columns.index(sample_id_col)
    ids = []
    for n, row in enumerate(csv_records(reader, len(columns)), 1):
        enforce_limit(n * len(columns), MAX_SOURCE_CELLS, "CSV source", "cells", REDUCE_SOURCE, budget="source_cells")
        ids.append(row[position])
    if not ids:
        raise refusal(
            ValueError("CSV must contain data"), "CSV_ROWS_MISSING", variant="rerun", details={"row_count": 0}
        )
    if not all(ids):
        raise refusal(
            ValueError("Sample identifiers cannot be missing"),
            "ENTITY_VALUE_MISSING",
            variant="recover",
            details={"column": sample_id_col},
        )
    if b"\0" in raw or _literal_columns(io.BytesIO(raw), [sample_id_col])[sample_id_col].tolist() != ids:
        raise refusal(
            ValueError("The CSV does not preserve literal entity identifiers."),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
        )
    return ids


def _draw(ids, cap, seed):
    unique = sorted(set(ids))
    framed = hashlib.sha256()
    for name in unique:
        value = name.encode()
        framed.update(len(value).to_bytes(8, "big"))
        framed.update(value)

    def rank(name):
        value = name.encode()
        return hashlib.sha256(DOMAIN + seed.to_bytes(8, "big") + value).digest(), value

    return len(unique), framed.hexdigest(), sorted(sorted(unique, key=rank)[:cap])


def _project(context, keep, derived, data):
    result = {"roles": context.get("roles"), "feature_semantics": None, "split": None}
    if composition := context.get("composition"):
        for key in (
            "timestamp_rule",
            "timezone",
            "calendar_days",
            "source_entity",
            "date_parts",
            "timestamp_column",
            "time_column",
            "value_readings",
        ):
            if key in composition:
                result[key] = composition[key]
        result["sources"] = []
        for item in composition["sources"]:
            index = item["output_start"]
            start = bisect_left(keep, index)
            count = bisect_left(keep, index + item["rows"]) - start
            result["sources"].append(dict(item, output_start=start, rows=count))
    if semantics := context.get("feature_semantics"):
        result["feature_semantics"] = prepare_feature_semantics(
            None, semantics["feature_columns"], derived, unit_state=semantics
        )
    if split := context.get("split"):
        from ..preparation.source_splits import validate_source_split
        from ..profiling.dataset import _literal_columns

        lookup = {original: i for i, original in enumerate(keep)}
        rows = {key: [lookup[i] for i in subset if i in lookup] for key, subset in split["rows"].items()}
        result["split"] = dict(split, rows=rows)
        roles = context["roles"]
        frame = _literal_columns(io.BytesIO(data), [roles["sample_id_col"], roles["timestamp_col"]])
        validate_source_split(frame, roles, result["split"], "forecasting", set_type="full", strict=True)
    return result


def _prepare(path, sample_id_col, timestamp_col, max_entities, seed, references, producer):
    _declaration(type(max_entities) is int and 1 <= max_entities <= MAX_SELECTION_INTEGER, "max_entities")
    _declaration(type(seed) is int and 0 <= seed <= MAX_SELECTION_INTEGER, "seed")
    _declaration(all(isinstance(c, str) and c.strip() for c in (sample_id_col, timestamp_col)), "roles")
    raw = _snapshot(path)
    digest = hashlib.sha256(raw).hexdigest()
    refs, context = _parent(path, references, sample_id_col, timestamp_col, digest)
    ids = _population(raw, sample_id_col, timestamp_col)
    population, names_hash, chosen = _draw(ids, max_entities, seed)
    result = {
        "status": "success",
        "selected": population > max_entities,
        "population": population,
        "n_entities": len(chosen),
        "max_entities": max_entities,
        "seed": seed,
        "sample_id_col": sample_id_col,
        "timestamp_col": timestamp_col,
        "source_sha256": digest,
    }
    if not result["selected"]:
        _check_parent(path, digest, refs)
        return result, None
    members = set(chosen)
    keep = []
    positions = hashlib.sha256()
    reader = _records(raw)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(next(reader))
    for i, row in enumerate(reader):
        if ids[i] in members:
            keep.append(i)
            positions.update(i.to_bytes(8, "big"))
            writer.writerow(row)
    data = stream.getvalue().encode()
    enforce_limit(len(data), MAX_CSV_BYTES, "Selected CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes")
    derived = hashlib.sha256(data).hexdigest()
    result.update(
        schema=SCHEMA,
        semantic_version=VERSION,
        producer=producer,
        algorithm="sha256-utf8-be64-v1",
        population_sha256=names_hash,
        selected_ids=chosen,
        parent_rows=len(ids),
        rows=len(keep),
        parent={"path": str(path), "reference": refs},
        source_rows_sha256=positions.hexdigest(),
        derived_sha256=derived,
        **_project(context, keep, derived, data),
    )
    _check_parent(path, digest, refs)
    return result, data


def verify_selection(root, saved):
    """Replay from the original full table, including its verified result if there was one."""
    require_version(saved, (VERSION,), "Restore the original entity selection.")
    require_record(
        saved,
        {
            "parent": mapping,
            "sample_id_col": text,
            "timestamp_col": text,
            "max_entities": lambda v: type(v) is int,
            "seed": lambda v: type(v) is int,
        },
    )
    parent = saved["parent"]
    require_record(parent, {"path": text, "reference": mapping})
    source = safe_path(parent["path"])
    _bound(source.parent != root.resolve(), "cycle")
    expected, data = _prepare(
        source,
        saved["sample_id_col"],
        saved["timestamp_col"],
        saved["max_entities"],
        saved["seed"],
        parent["reference"],
        saved["producer"],
    )
    _bound(data is not None and saved == expected, "replay")
    require_typed(saved, expected, "result")
    _bound(_snapshot(_read(root, "data.csv")) == data, "rows")
    _bound(_receipt(root) == saved, "receipt")
    return dict(saved, data=str(root / "data.csv"), result=str(root))


def _receipt(root):
    from .sources import recorded_declaration

    return recorded_declaration(_read(root, "result.json"), "result")


def _publish_file(path, output):
    """Exclusive publication even on volumes that do not support hard links."""
    import shutil

    with path.open("rb") as source, (output / path.name).open("xb") as target:
        shutil.copyfileobj(source, target)


def select_entities(
    csv_path,
    output,
    *,
    sample_id_col,
    timestamp_col,
    max_entities,
    seed,
    temporal_result=None,
    reshape_result=None,
    merge_result=None,
):
    """Select at most MAX_ENTITIES whole series. At or below the cap, validate without creating an output."""
    from .artifacts import write_json

    references = {
        k: v
        for k, v in (
            ("temporal_result", temporal_result),
            ("reshape_result", reshape_result),
            ("merge_result", merge_result),
        )
        if v is not None
    }
    source = safe_path(csv_path)
    result, data = _prepare(source, sample_id_col, timestamp_col, max_entities, seed, references, producer_provenance())
    if data is None:
        return result
    root = safe_path(output)
    if os.path.lexists(root):
        raise refusal(
            FileExistsError("Output exists; choose a new directory"),
            "OUTPUT_OCCUPIED",
            variant="rerun",
            details={"output_kind": "preparation"},
        )
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as scratch:
        stage = Path(scratch)
        (stage / "data.csv").write_bytes(data)
        write_json(stage / "result.json", result)
        enforce_limit(
            (stage / "result.json").stat().st_size,
            MAX_DECLARATION_BYTES,
            "Selection manifest",
            "bytes",
            REDUCE_SOURCE,
            budget="declaration_bytes",
        )
        _bound(selection_parent(stage) == result, "publication")
        root.mkdir()
        _publish_file(stage / "data.csv", root)
        _check_parent(source, result["source_sha256"], result["parent"]["reference"])
        _check(root / "data.csv", result["derived_sha256"])
        _publish_file(stage / "result.json", root)
    return result


def selection_parent(output, reference=None):
    """Replay the selected table and return its saved receipt, optionally bound to the caller's verified reference."""
    from .results import inspect_temporal_result

    root = safe_path(output)
    saved = _receipt(root)
    _bound(saved.get("schema") == SCHEMA, "schema")
    current = {
        "path": str(root),
        "derived_sha256": saved.get("derived_sha256"),
        "result_sha256": file_sha256(root / "result.json"),
    }
    _bound(reference is None or reference == current, "reference")
    verified = inspect_temporal_result(root)
    if verified["status"] != "success":
        raise forward_failure(ValueError(f"Selection verification failed: {verified.get('error')}"), verified)
    replay = {key: verified.get(key) for key in saved}
    _bound(replay == saved, "receipt")
    require_typed(saved, replay, "result")
    _check(root / "result.json", current["result_sha256"])
    _check(root / "data.csv", current["derived_sha256"])
    return saved


def selection_history(source, plan):
    """Read the full delivery history authenticated by an already verified selected forecast plan.

    Return its selection receipt, full CSV path, live-future context (not a new plan), history, clock and offsets.
    No split, transform fit, evaluation windows or test access are created.
    """
    import pandas as pd

    from ..contracts.entries import Clarification
    from ..contracts.limits import MAX_FORECAST_WINDOW_CELLS
    from ..metadata.feature_semantics import resolve_covariates
    from ..preparation.covariates import _cadence, _validate_static
    from ..preparation.forecast_inputs import categorical_columns
    from ..preparation.ingestion_plans import plan_clock
    from ..preparation.source_data import read_source
    from ..preparation.values import result_readings
    from ..profiling.column_account import account_columns
    from ..profiling.dataset import _ObservedCSV

    binding = plan.get("temporal_result")
    source = safe_path(source)
    _bound(
        binding
        and source == Path(binding["path"]) / "data.csv"
        and binding["derived_sha256"] == plan["source"]["sha256"],
        "selection",
    )
    receipt = selection_parent(source.parent, binding)
    path = Path(receipt["parent"]["path"])
    roles, parameters = plan["roles"], plan["parameters"]
    entity, timestamp = roles["sample_id_col"], roles["timestamp_col"]
    _bound(entity == receipt["sample_id_col"] and timestamp == receipt["timestamp_col"], "roles")
    raw = _ObservedCSV(_snapshot(path))
    digest = hashlib.sha256(raw).hexdigest()
    _bound(digest == receipt["source_sha256"], "source")
    refs = receipt["parent"]["reference"]
    request = {
        k: v for k, v in plan["request"].items() if k not in ("temporal_result", "reshape_result", "merge_result")
    }
    context = dict(
        roles=roles,
        parameters=parameters,
        request={**request, **refs},
        source={"rows": receipt["parent_rows"], "sha256": digest},
        **refs,
    )
    parent = input_result(path)
    composition = parent[1] if parent and "sources" in receipt else None
    if composition:
        _bound(composition.get("value_readings") == receipt.get("value_readings"), "readings")
    known = result_readings(roles["feature_cols"], composition) if refs else {}
    account = account_columns(
        io.BytesIO(raw),
        pd.read_csv(io.BytesIO(raw)),
        roles=roles,
        composition=composition,
        task="forecasting",
        readings={"value_rules": known},
    )
    if account["questions"]:
        raise Clarification(" ".join(account["questions"]), questions=account["decisions"])
    covariates = resolve_covariates(request.get("covariates"), roles["feature_cols"], parameters["targets"])
    history, profile = read_source(
        raw, "forecasting", roles, parameters["allow_irregular"], categorical_columns(covariates)
    )
    clock, offsets = plan_clock(io.BytesIO(raw), context)
    _validate_static(history, entity, covariates)
    _cadence(clock.loc[history.index], entity, timestamp, None)
    _bound(
        profile.dataset_stats.n_samples == receipt["population"]
        and profile.dataset_stats.total_rows == receipt["parent_rows"],
        "population",
    )
    size = parameters["window_size"]
    if profile.dataset_stats.min_sample_length < size:
        raise refusal(
            ValueError("Every delivery entity needs the confirmed context length."),
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "window_size"},
        )
    width = len(parameters.get("input_features", roles["feature_cols"]))
    cells = receipt["population"] * (size * width + parameters["horizon"] * len(parameters["targets"]))
    enforce_limit(
        cells, MAX_FORECAST_WINDOW_CELLS, "Delivery windows", "cells", REDUCE_SOURCE, budget="forecast_window_cells"
    )
    _check_parent(path, digest, refs)
    return receipt, path, context, history, clock, offsets
