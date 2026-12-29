"""Reopen immutable synthetic outputs from historical writers, never regenerate them as expectations."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from ai4ts import data_protocols as dp
from ai4ts.analysis import inspect_analysis
from ai4ts.data_protocols.contracts.entries import PlanNotReady


def hashes(root):
    return {
        file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in root.rglob("*")
        if file.is_file()
    }


def read(path):
    return json.loads(path.read_bytes())


def unpack(tmp_path, stem="historical"):
    fixtures = Path(__file__).resolve().parent / "fixtures" / "saved"
    manifest = read(fixtures / f"{stem}.json")
    archive = fixtures / f"{stem}.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]
    root = tmp_path / "saved"
    with zipfile.ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == sorted(manifest["files"])
        for name in bundle.namelist():
            dest = root / name
            assert dest.resolve().is_relative_to(root.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bundle.read(name))
    assert hashes(root) == manifest["files"]
    return root, manifest["files"]


@pytest.mark.parametrize("kind", ["temporal", "reshape", "merge", "diagnostics"])
def test_saved_api(tmp_path, kind):
    root, before = unpack(tmp_path)
    bundle = root / kind
    old = read(root / "api.json")[kind]
    inspect = inspect_analysis if kind == "diagnostics" else getattr(dp, f"inspect_{kind}_result")
    facts = inspect(bundle)
    assert facts["status"] == "success", facts
    # Only the working directory and elapsed worker time vary; the sealed bundle is never edited.
    previous = PurePosixPath(old.get("result") or old["analysis"])
    assert previous.name == kind
    expected = old.copy()
    for key in ("result", "analysis", "data", "report"):
        if key in old:
            expected[key] = str(bundle / PurePosixPath(old[key]).relative_to(previous))
    if "figures" in old:
        expected["figures"] = [str(bundle / PurePosixPath(path).relative_to(previous)) for path in old["figures"]]
    if "worker_seconds" in expected:
        assert facts["worker_seconds"] >= 0
        expected["worker_seconds"] = facts["worker_seconds"]
    assert facts == expected
    plan = read(bundle / "plan.json")
    assert plan["status"] == "ready" and "questions" not in plan and "diagnostics" not in plan
    if kind == "reshape":
        prior = read(root / "prior.json")
        assert prior == plan["request"]["confirmed_plan"]
        assert prior["questions"] and prior["status"] == "needs_clarification"
        assert dp.run_reshape(root / "long.csv", plan, tmp_path / "new")["status"] == "success"
        assert (tmp_path / "new/data.csv").read_bytes() == (bundle / "data.csv").read_bytes()
    assert before == hashes(root)


def test_merge_snapshots_preserve_foreign_source_paths(tmp_path):
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256

    root = unpack(tmp_path)[0] / "merge"
    plan = read(root / "plan.json")
    snapshots = {}
    for source in plan["request"]["sources"]:
        sid = source["source_id"]
        snapshots[sid] = root / "sources" / sid / "source.csv"
        source["path"] = rf"C:\archive\{sid}.csv"
    plan.pop("sha256")
    plan["sha256"] = content_sha256(plan)
    assert dp.validate_merge_plan(plan, snapshots=snapshots, verify=True) == plan
    plan["request"]["sources"][0]["path"] = "relative.csv"
    plan.pop("sha256")
    plan["sha256"] = content_sha256(plan)
    with pytest.raises(ValueError):
        dp.validate_merge_plan(plan, snapshots=snapshots, verify=True)


def test_ingestion_refusals_and_tamper(tmp_path):
    root, before = unpack(tmp_path)
    plan = read(root / "ingestion.json")
    source = root / "series.csv"
    assert dp.validate_ingestion_plan(plan, source) == plan
    with pytest.raises(PlanNotReady) as preparation:
        dp.validate_ingestion_plan(dict(plan, status="needs_preparation", errors=[], unresolved=[]), source)
    assert preparation.value.reason == "PLAN_NOT_READY" and preparation.value.details["texts"] == []
    for stem in ("historical", "published-0.1"):
        sample = root if stem == "historical" else unpack(tmp_path / "old", stem)[0]
        prior = read(sample / "prior.json")
        with pytest.raises(PlanNotReady) as exc:
            dp.validate_reshape_plan(prior, sample / "long.csv")
        assert exc.value.reason == "PLAN_NOT_READY"
        assert bool(exc.value.details["open"]) == ("questions" in prior)
        if "questions" not in prior:
            assert exc.value.details["texts"] == prior["unresolved"]
    assert before == hashes(root)
    original = source.read_bytes()
    source.write_bytes(original[:-2] + b"0\n")
    assert sum(a != b for a, b in zip(original, source.read_bytes())) == 1
    with pytest.raises(ValueError):
        dp.validate_ingestion_plan(plan, source)


def test_published_reader_observations(tmp_path, record_property):
    """Published 0.1 is a distinct writer, not a synthetic legacy identity or a release requirement."""
    root, before = unpack(tmp_path, "published-0.1")
    for kind in ("ingestion", "temporal", "reshape", "merge", "diagnostics"):
        try:
            if kind == "ingestion":
                obj = dp.validate_ingestion_plan(read(root / "ingestion.json"), root / "series.csv")
            else:
                reader = inspect_analysis if kind == "diagnostics" else getattr(dp, f"inspect_{kind}_result")
                obj = reader(root / kind)
            status = obj["status"]
            message = obj.get("error")
        except ValueError as exc:
            status, message = "refused", str(exc)
        record_property(kind, json.dumps({"status": status, "reason": message}))
    assert before == hashes(root)
