"""Producer drift, legacy compatibility, and versioned output fingerprints."""

import csv
import json
from functools import partial

import numpy as np
import pytest

from ai4ts.analysis import artifacts as analysis
from ai4ts.analysis.capabilities import implementation_identity
from ai4ts.analysis.verify import inspect_analysis
from ai4ts.cli.summaries import summarize
from ai4ts.data_protocols import (
    merge,
    merge_artifacts,
    reshape,
    reshape_artifacts,
    semantic_identity,
    temporal_artifacts,
)
from ai4ts.data_protocols import temporal_preprocessing as temporal
from ai4ts.data_protocols.ingestion import content_sha256
from ai4ts.data_protocols.registry import file_sha256

GOLDEN = {
    "temporal-1": "9920172eb2b45ca529d76f9f79ad901bf53cc10f1b47c4e3c83e53a013880dad",
    "reshape-1": "780d549ee767aaecf9424a1e3b95d1fa80dd37bce9e4e1dfde25bf3c8d1b780a",
    "merge-1": "8dd57059887a4733c2f06ffd42e4b47c4dc85fee61e361ea1af7d1e6f19696cf",
    "analysis-diagnostics-1": "3e0b50d5a537ef9d0fe2c25e74bcc74ae59cb818ac963c0dcaf9e6cf3b1bcf3b",
    "analysis-baselines-1": "54b86f7cf7d17caba6f70145fd242d2061cec74dfd81e0bc04d5fb58882e8cee",
}


def read_json(path):
    return json.loads(path.read_text())


def canonical_output(root):
    """Hash semantic records and values without producer versions or archive metadata."""
    if (root / "results.json").exists():
        result = read_json(root / "results.json")
        for record in result["records"]:
            record.pop("version")
        with np.load(root / "arrays.npz") as arrays:
            result["values"] = {name: arrays[name].tolist() for name in arrays.files}
        return content_sha256(result)

    with (root / "data.csv").open(newline="") as stream:
        result = {"data": list(csv.reader(stream))}
    result["lineage"] = [json.loads(line) for line in (root / "lineage.jsonl").read_text().splitlines()]
    for name in ("row-disposition.json", "match-summary.json", "feature-semantics.json"):
        if (root / name).exists():
            result[name] = read_json(root / name)
    return content_sha256(result)


@pytest.fixture(params=["temporal", "reshape", "merge", "diagnostics", "forecast-baselines"])
def transform(request, tmp_path):
    kind = request.param
    source = tmp_path / "source.csv"
    stamps = [f"2024-01-{i + 1:02d}T00:00:00Z" for i in range(18)]
    source.write_text(
        "id,time,x\n" + "".join(f"001,{t},{i % 4}\n" for i, t in enumerate(stamps)), encoding="utf-8", newline=""
    )
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["x"], "label_col": None}
    if kind == "temporal":
        return (
            kind,
            temporal,
            partial(temporal.create_temporal_plan, source, roles=roles, mode="normalize"),
            partial(temporal.run_temporal_preprocessing, source),
            partial(temporal.validate_temporal_plan, csv_path=source),
            temporal_artifacts._verify,
        )
    if kind == "reshape":
        source.write_text(
            "id,time,metric,value\n001,2024-01-01T00:00:00Z,x,1\n001,2024-01-01T00:00:00Z,y,2\n"
            "001,2024-01-02T00:00:00Z,x,3\n"
        )
        long_roles = {"sample_id_col": "id", "timestamp_col": "time", "variable_col": "metric", "value_col": "value"}
        return (
            kind,
            reshape,
            partial(reshape.create_reshape_plan, source, roles=long_roles, variables=["x", "y"]),
            partial(reshape.run_reshape, source),
            partial(reshape.validate_reshape_plan, csv_path=source),
            reshape_artifacts._verify,
        )
    if kind == "merge":
        aux = tmp_path / "aux.csv"
        aux.write_text(
            "id,time,y\n" + "".join(f"001,{t},{i}\n" for i, t in enumerate(stamps[::2])), encoding="utf-8", newline=""
        )
        sources = [
            {
                "source_id": name,
                "path": str(path),
                "roles": dict(roles, feature_cols=[feature]),
                "retain_columns": [],
                "drop_columns": [],
            }
            for name, path, feature in (("source", source, "x"), ("aux", aux, "y"))
        ]
        return (
            kind,
            merge,
            partial(merge.create_merge_plan, sources, join="outer", entity_meaning="Same station"),
            merge.run_merge,
            merge.validate_merge_plan,
            merge_artifacts._verify,
        )
    options = (
        {"targets": ["x"], "split_policy": "chronological", "seasonal_period": 2}
        if kind == "forecast-baselines"
        else {}
    )
    return (
        kind,
        analysis,
        partial(analysis.create_plan, source, roles=roles, kind=kind, **options),
        partial(analysis._execute, source, expected_kind=kind),
        partial(analysis._validate, source=source),
        inspect_analysis,
    )


def seal_plan(plan):
    plan.pop("sha256")
    plan["sha256"] = content_sha256(plan)


def reseal_analysis_meta(root):
    marker = root / "complete.json"
    complete = read_json(marker)
    for name in ("plan.json", "analysis.json"):
        path = root / name
        complete["files"][name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    analysis.write_json(marker, complete)


def test_transform_identity_and_golden(transform, tmp_path, monkeypatch):
    kind, module, create, run, validate, inspect = transform
    is_analysis = module is analysis
    command = "analyze plan" if is_analysis else f"data {kind} plan"
    with monkeypatch.context() as changed:
        changed.setattr(semantic_identity, "code_sha256", lambda: "1" * 64)
        plan = create()
    assert plan["status"] == "ready", plan
    identity = plan["request"]["execution_identity"] if is_analysis else plan
    version = identity["semantic_version"]
    identity["producer"].update(pandas="older-pandas", numpy="older-numpy")
    if is_analysis:
        identity["producer"]["packages"]["numpy"]["version"] = "older-numpy"
    seal_plan(plan)

    root = tmp_path / "result"
    validate(plan)
    outcome = run(plan, root)
    assert outcome["status"] == "success", outcome
    assert outcome["semantic_version"] == version
    assert outcome["producer"]["code_sha256"] != identity["producer"]["code_sha256"]
    assert canonical_output(root) == GOLDEN[version]

    def no_current_digest():
        pytest.fail("Verification must use recorded provenance without reading current code")

    with monkeypatch.context() as changed:
        changed.setattr(semantic_identity, "code_sha256", no_current_digest)
        changed.setattr(analysis, "legacy_code_files", no_current_digest)
        if is_analysis:
            changed.setitem(analysis.ANALYSIS_SEMANTICS, kind, "future-version")
        else:
            changed.setattr(module, kind.upper() + "_SEMANTICS", "future-version")
        with pytest.raises(ValueError, match=f"Unsupported semantic version.*ai4ts-cli {command}"):
            validate(plan)
        facts = inspect(root)
        assert facts["status"] == "success"
        bounded = json.loads(summarize(facts, ["analyze", "inspect"] if is_analysis else ["data", kind, "inspect"]))
        assert (
            bounded["semantic_version"] == version
            and bounded["producer"]["code_sha256"] == outcome["producer"]["code_sha256"]
        )

    marker = root / ("analysis.json" if is_analysis else "result.json")
    saved = read_json(marker)
    analysis.write_json(marker, dict(saved, semantic_version="unknown"))
    if is_analysis:
        reseal_analysis_meta(root)
    with pytest.raises(ValueError, match="Unsupported semantic version"):
        inspect(root)

    # Recreate the pre-version record layout without changing the data or lineage.
    del saved["semantic_version"], saved["producer"]
    if is_analysis:
        plan["request"]["execution_identity"] = saved["execution_identity"] = implementation_identity()
    else:
        del plan["semantic_version"], plan["producer"]
        plan["implementation"] = {
            "schema": reshape.PLAN_SCHEMA if kind == "reshape" else temporal.PLAN_SCHEMA,
            "code_sha256": semantic_identity.code_sha256(),
            "pandas": "legacy-pandas",
            "numpy": "legacy-numpy",
        }
    seal_plan(plan)
    saved["plan_sha256"] = plan["sha256"]
    analysis.write_json(root / "plan.json", plan)
    if not is_analysis:
        saved["files"]["plan.json"] = file_sha256(root / "plan.json")
    analysis.write_json(marker, saved)
    if is_analysis:
        reseal_analysis_meta(root)
    validate(plan)
    legacy = run(plan, tmp_path / "legacy-executed")
    assert legacy["status"] == "success", legacy
    assert legacy["semantic_version"] == version
    with monkeypatch.context() as changed:
        changed.setattr(semantic_identity, "code_sha256", lambda: "2" * 64)
        changed.setattr(analysis, "legacy_code_files", lambda: {"different.py": "2" * 64})
        with pytest.raises(ValueError, match=f"Legacy .*code differs.*ai4ts-cli {command}"):
            validate(plan)
        facts = inspect(root)
        assert facts["status"] == "success" and facts["notices"] == [semantic_identity.LEGACY_NOTICE]
        assert "semantic_version" not in facts
