"""Whole-entity sampling, reading coverage and replay checks."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import hashlib
import json

import pytest

from ai4ts.data_protocols.temporal.entity_selection import select_entities, selection_parent
from tests.test_a6_handoff import KINDS, UNITS, run
from tests.test_a6_handoff import results as results  # noqa: PLC0414 - pytest fixture


def draw(path, output, **options):
    args = {"sample_id_col": "id", "timestamp_col": "t", "seed": 2024, "max_entities": 3}
    return select_entities(path, output, **{**args, **options})


def write(path, ids):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "t", "v"])
        for i in range(4):
            for entity in ids:
                writer.writerow([entity, f"2020-01-01T0{i}:00:00Z", "" if i == 1 else "000.10000000000000001"])


@pytest.mark.parametrize("n", (1, 63, 64, 65, 66))
def test_population(tmp_path, n):
    path, out = tmp_path / "source.csv", tmp_path / "selection"
    write(path, [str(i) for i in range(n)])
    value = draw(path, out, max_entities=64)
    assert value["population"] == n and value["n_entities"] == min(n, 64)
    assert value["selected"] is (n > 64) and out.exists() == (n > 64)


def test_draw_and_replay(tmp_path):
    path, out = tmp_path / "source.csv", tmp_path / "selection"
    ids = ["1", "01", "NA", "true", "A", "a", "µ", "é", "é", 'a,"b']
    write(path, ids)
    value = draw(path, out)

    def rank(x):
        return hashlib.sha256(b"ai4ts/entity-selection/v1\0" + (2024).to_bytes(8, "big") + x.encode()).digest()

    chosen = sorted(sorted(ids, key=rank)[:3])
    assert chosen == ["01", "A", "e\u0301"]
    assert value["population_sha256"] == "3e2e35efabb64514f02b3389d42d750df62f87e9848c216e88808902c3ff8b34"
    assert value["selected_ids"] == chosen
    assert selection_parent(out)["selected_ids"] == chosen
    with path.open(encoding="utf-8") as original, (out / "data.csv").open(encoding="utf-8") as data:
        assert list(csv.reader(data)) == [r for i, r in enumerate(csv.reader(original)) if not i or r[0] in chosen]
    with pytest.raises(FileExistsError):
        draw(path, out)
    with pytest.raises(ValueError, match="parent"):
        draw(out / "data.csv", tmp_path / "stacked")
    saved = json.loads((out / "result.json").read_bytes())
    for k, v in (("selected_ids", []), ("selected", 1), ("rows", False), ("parent_rows", 42)):
        (out / "result.json").write_text(json.dumps(dict(saved, **{k: v})))
        with pytest.raises(ValueError):
            selection_parent(out)
    (out / "result.json").write_text(json.dumps(saved))
    path.write_bytes(path.read_bytes() + b"x,2020-01-01T00:00:00Z,0\n")
    with pytest.raises(ValueError):
        selection_parent(out)


@pytest.mark.parametrize("opts", ({"seed": True}, {"max_entities": 0}, {"seed": -1}, {"seed": 2**64}))
def test_invalid(tmp_path, opts):
    path = tmp_path / "source.csv"
    write(path, ["1"])
    with pytest.raises(ValueError):
        draw(path, tmp_path / "out", **opts)
    write(path, [""])
    with pytest.raises(ValueError) as e:
        draw(path, tmp_path / "out")
    assert e.value.reason == "ENTITY_VALUE_MISSING"


def table(path, ids):
    import pandas as pd

    clocks = pd.date_range("2020-01-01", periods=64, freq="h", tz="UTC")
    path.write_text(
        "id,t,v,w\n"
        + "".join(
            f"{name},{clock.isoformat()},{-999 if i == 2 else i % 7},{-999 if i == 5 else i % 7}\n"
            for i, clock in enumerate(clocks)
            for name in ids
        )
    )


def make_plan(out, cols):
    from ai4ts.data_protocols import create_ingestion_plan

    return create_ingestion_plan(
        out / "data.csv",
        "forecasting",
        {"sample_id_col": "id", "timestamp_col": "t", "feature_cols": cols},
        "entity_chronological",
        3,
        1,
        ["v"],
        temporal_result=str(out),
    )


@pytest.mark.parametrize("missing", ([], ["-999"]))
def test_readings_and_history(tmp_path, missing):
    from ai4ts.data_protocols.preparation.composition import compose_sources
    from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
    from ai4ts.data_protocols.temporal.entity_selection import selection_history
    from ai4ts.data_protocols.temporal.time_basis import preview_time_basis
    from ai4ts.derived_sources import result_reference

    path, parent, out = tmp_path / "source.csv", tmp_path / "parent", tmp_path / "selection"
    ids = ["01", "1", "NA", "X"]
    table(path, ids)
    compose_sources(
        [path],
        timestamp_column="t",
        sample_id="id",
        sample_id_reading="text",
        output=parent,
        value_readings_by_column={"v": {"missing": missing}},
    )
    drawn = draw(parent / "data.csv", out)
    assert drawn["sources"][0]["rows"] == 3 * 64
    child = out / "data.csv"
    plan = make_plan(out, ["v"])
    assert plan["status"] == "ready", plan
    assert validate_ingestion_plan(plan, child) == plan
    assert preview_time_basis(child, plan["roles"], **result_reference(child))["status"] == "ready"
    record, full, context, history, clock, offsets = selection_history(child, plan)
    assert record == drawn and full == parent / "data.csv"
    assert set(history["id"]) == set(ids) and len(history) == len(clock) == len(offsets) == 256
    assert "split" not in context and context["temporal_result"]["path"] == str(parent)
    assert history.v.isna().sum() == (4 if missing else 0)
    assert (history.v == -999).sum() == (0 if missing else 4)
    open_plan = make_plan(out, ["v", "w"])
    assert [q["details"]["column"] for q in open_plan["questions"]] == ["w"]
    record_path = parent / "result.json"
    record_path.write_bytes(record_path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        selection_parent(out)


def test_raw_stays_unread(tmp_path):
    path, out = tmp_path / "source.csv", tmp_path / "selection"
    table(path, ["1", "01", "NA", "2"])
    draw(path, out)
    assert make_plan(out, ["v"])["status"] == "needs_clarification"


def test_invalid_csv(tmp_path):
    path = tmp_path / "source.csv"
    for bad in ("id,t,v\na,0\n", 'id,t,v\na,0,"bad', "id,id,t\na,x,0\n", "id,t,v\n"):
        path.write_text(bad)
        with pytest.raises(ValueError):
            draw(path, tmp_path / "out")
    path.write_bytes(b"id,t,v\n\xff\xfe,0,1\n")
    with pytest.raises(ValueError) as e:
        draw(path, tmp_path / "out")
    assert e.value.reason == "CSV_UNREADABLE"
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", KINDS)
def test_selection_from_every_result(results, tmp_path, kind):
    from ai4ts.data_protocols.temporal.results import temporal_context

    root, out = results / kind, tmp_path / "sample"
    reply = run(
        "data",
        "select-entities",
        "--result",
        root,
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--max-entities",
        "1",
        "--seed",
        "7",
        "--output",
        out,
    )
    assert reply["status"] == "ok", reply
    binding = temporal_context(out, out / "data.csv")
    assert binding["split"] is None
    if kind in ("temporal", "reshape"):
        assert binding["feature_semantics"]["units"] == UNITS
        assert binding["feature_semantics"]["source_sha256"] == reply["data"]["derived_result"]["derived_sha256"]
    for arguments in (["--input", out / "data.csv"], ["--result", out]):
        info = run("data", "profile", *arguments)
        assert info["data"]["derived_result"]["derived_sha256"] == binding["reference"]["derived_sha256"]
        blocked = run(
            "data",
            "temporal",
            "plan",
            *arguments,
            "--mode",
            "normalize",
            "--output",
            tmp_path / f"deny-{arguments[0]}",
            code=1,
        )
        assert blocked["diagnostics"][0]["reason"] == "RESULT_INPUT_UNSUPPORTED"


def test_projection_keeps_chronological_splits(tmp_path):
    from ai4ts.data_protocols import create_ingestion_plan
    from ai4ts.data_protocols.temporal.plans import create_temporal_plan
    from ai4ts.data_protocols.temporal.results import run_temporal_preprocessing

    path, parent, out = tmp_path / "wide.csv", tmp_path / "clock", tmp_path / "sample"
    table(path, ["1", "01", "NA", "x"])
    path.write_text(path.read_text().replace("-999", "7"))
    roles = {"sample_id_col": "id", "timestamp_col": "t", "feature_cols": ["v", "w"], "label_col": None}
    donor = create_ingestion_plan(path, "forecasting", roles, "entity_chronological", 3, 1, ["v"])
    assert donor["status"] == "ready", donor
    plan = create_temporal_plan(path, mode="normalize", roles=roles, split_plan=donor)
    assert plan["status"] == "ready", plan
    assert run_temporal_preprocessing(path, plan, parent)["status"] == "success"
    record = draw(parent / "data.csv", out)
    inherited = make_plan(out, ["v"])
    assert inherited["status"] == "ready", inherited
    assert inherited["split"] == record["split"]
    assert sorted(i for entries in inherited["split"]["rows"].values() for i in entries) == list(range(192))


def test_unread_code_only_outside_evaluation(tmp_path):
    from ai4ts.data_protocols.contracts.entries import Clarification
    from ai4ts.data_protocols.temporal.entity_selection import selection_history

    path, out = tmp_path / "wide.csv", tmp_path / "sample"
    table(path, ["1", "01", "NA", "2"])
    with path.open() as stream:
        rows = list(csv.reader(stream))
    for i, row in enumerate(rows[1:]):
        if row[0] == "NA" and i // 4 in (0, 2, 3, 7):
            row[2] = "-999"
        elif row[2] == "-999":
            row[2] = "3"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    assert draw(path, out)["selected_ids"] == ["01", "1", "2"]
    plan = make_plan(out, ["v"])
    assert plan["status"] == "ready", plan
    with pytest.raises(Clarification) as error:
        selection_history(out / "data.csv", plan)
    assert error.value.questions[0]["reason"] == "VALUE_READING_UNDECLARED"


def test_resealed_child_is_not_a_replay(tmp_path):
    path, out = tmp_path / "wide.csv", tmp_path / "sample"
    table(path, ["1", "01", "NA", "2"])
    manifest = draw(path, out)
    child = out / "data.csv"
    data = child.read_bytes().replace(b"-999", b"-998")
    assert data != child.read_bytes()
    child.write_bytes(data)
    manifest["derived_sha256"] = hashlib.sha256(data).hexdigest()
    (out / "result.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        selection_parent(out)


def test_reject_links_and_restored_parent_during_read(tmp_path, monkeypatch):
    from ai4ts.data_protocols.temporal import entity_selection

    path, out = tmp_path / "wide.csv", tmp_path / "sample"
    write(path, ["1", "01", "NA", "2"])
    link = tmp_path / "source.csv"
    link.symlink_to(path)
    with pytest.raises(ValueError) as error:
        draw(link, out)
    assert error.value.reason == "SOURCE_PATH_UNSAFE"
    snapshot = entity_selection._snapshot

    def swapped(source):
        original = path.read_bytes()
        try:
            path.write_bytes(original.replace(b"000.1", b"000.2"))
            return snapshot(source)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(entity_selection, "_snapshot", swapped)
    with pytest.raises(ValueError) as error:
        draw(path, out)
    assert error.value.reason == "SOURCE_CHANGED"
    assert not out.exists()


def test_parent_receipt_must_be_current_at_publication(tmp_path, monkeypatch):
    from ai4ts.data_protocols.preparation.composition import compose_sources
    from ai4ts.data_protocols.temporal import entity_selection

    path, parent, out = tmp_path / "wide.csv", tmp_path / "complete", tmp_path / "sample"
    table(path, ["1", "01", "NA", "2"])
    compose_sources(
        [path],
        timestamp_column="t",
        sample_id="id",
        sample_id_reading="text",
        output=parent,
        value_readings_by_column={"v": {"missing": []}, "w": {"missing": []}},
    )
    publish = entity_selection._publish_file

    def changed(source, destination):
        publish(source, destination)
        if source.name == "data.csv":
            receipt = parent / "result.json"
            receipt.write_bytes(receipt.read_bytes() + b"\n")

    monkeypatch.setattr(entity_selection, "_publish_file", changed)
    with pytest.raises(ValueError) as error:
        draw(parent / "data.csv", out)
    assert error.value.reason == "SOURCE_CHANGED"
    assert not (out / "result.json").exists()
