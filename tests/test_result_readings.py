"""A verified result's cells were read once, by the readings it records; downstream commands never ask again."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

HOURS = [f"2024-02-01T{hour:02}:00:00Z" for hour in range(24)]
# -999 repeats far below the bulk, so a reader would ask about it; here it is declared a real value.
CELL = {hour: "-999" if hour % 6 == 0 else str(hour) for hour in range(24)}
NO_CODES = '{"missing": []}'


def run(*args, code=0):
    reply = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert reply.exit_code == code, reply.output
    return json.loads(reply.stdout)


def asked(reply):
    return [item["reason"] for item in reply["questions"]]


def sources(folder, *items):
    path = folder / "sources.json"
    path.write_text(json.dumps({"sources": list(items)}))
    return path


def source(source_id, path, features, drop=(), **declared):
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": features, "label_col": None}
    item = {"source_id": source_id, "path": str(path), "roles": roles, "retain_columns": [], "drop_columns": list(drop)}
    return item | declared


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("readings")
    long = root / "long.csv"
    long.write_text(
        "id,time,metric,value\n" + "".join(f"a,{HOURS[h]},{m},{CELL[h]}\n" for h in range(24) for m in "xy")
    )
    roles = ("--sample-id", "id", "--timestamp", "time", "--variable", "metric", "--value", "value")
    run("data", "reshape", "plan", "--input", long, "--output", root / "rp", *roles, "--feature", "x",
        "--feature", "y", "--reading", "value", NO_CODES)  # fmt: skip
    run("data", "reshape", "run", "--input", long, "--plan", root / "rp" / "plan.json", "--output", root / "rr")
    wide = root / "wide.csv"
    wide.write_text("time,v\n" + "".join(f"{HOURS[h]},{CELL[h]}\n" for h in range(24)))
    run("data", "compose", "--input", wide, "--timestamp-column", "time", "--single-series", "--reading", "v",
        NO_CODES, "--output", root / "cc")  # fmt: skip
    other = root / "other.csv"
    other.write_text("id,time,z\n" + "".join(f"a,{HOURS[h]},{h}\n" for h in range(24)))
    return root


def test_a_result_with_declared_real_values_is_inspected_without_a_question(made):
    reply = run("data", "inspect", "--result", made / "rr")
    assert reply["status"] == "ok" and asked(reply) == [], reply
    assert "-999" in (made / "rr" / "data.csv").read_text()


def test_analysis_of_a_result_plans_runs_and_verifies_without_a_question(made, tmp_path):
    planned = run("analyze", "plan", "--result", made / "rr", "--output", tmp_path / "a")
    assert planned["status"] == "ok" and asked(planned) == [], planned
    run("analyze", "run", "--input", made / "rr" / "data.csv", "--plan", tmp_path / "a" / "plan.json",
        "--output", tmp_path / "ar")  # fmt: skip
    inspected = run("analyze", "inspect", "--analysis", tmp_path / "ar")
    assert inspected["status"] == "ok" and asked(inspected) == [], inspected


def test_a_temporal_plan_of_a_result_runs_and_verifies_without_a_question(made, tmp_path):
    planned = run("data", "temporal", "plan", "--result", made / "rr", "--mode", "normalize", "--output",
                  tmp_path / "t")  # fmt: skip
    assert planned["status"] == "ok" and asked(planned) == [], planned
    run("data", "temporal", "run", "--input", made / "rr" / "data.csv", "--plan", tmp_path / "t" / "plan.json",
        "--output", tmp_path / "tr")  # fmt: skip
    inspected = run("data", "inspect", "--result", tmp_path / "tr")
    assert inspected["status"] == "ok" and asked(inspected) == [], inspected


def test_a_merge_parent_is_read_as_its_result_recorded(made, tmp_path):
    declared = sources(
        tmp_path, source("r", made / "rr" / "data.csv", ["x"], ["y"]), source("o", made / "other.csv", ["z"])
    )
    planned = run("data", "merge", "plan", "--sources", declared, "--join", "left", "--entity-meaning", "Same ids",
                  "--output", tmp_path / "m")  # fmt: skip
    assert planned["status"] == "ok" and asked(planned) == [], planned
    run("data", "merge", "run", "--plan", tmp_path / "m" / "plan.json", "--output", tmp_path / "mr")
    inspected = run("data", "inspect", "--result", tmp_path / "mr")
    assert inspected["status"] == "ok" and asked(inspected) == [], inspected


def test_a_composition_hands_its_recorded_reading_downstream(made, tmp_path):
    inspected = run("data", "inspect", "--result", made / "cc")
    assert "VALUE_READING_UNDECLARED" not in asked(inspected), inspected
    planned = run("analyze", "plan", "--result", made / "cc", "--timestamp", "time", "--features", "v",
                  "--output", tmp_path / "a")  # fmt: skip
    assert planned["status"] == "ok" and asked(planned) == [], planned
    planned = run("data", "temporal", "plan", "--result", made / "cc", "--mode", "normalize", "--timestamp", "time",
                  "--features", "v", "--output", tmp_path / "t")  # fmt: skip
    assert planned["status"] == "ok" and asked(planned) == [], planned


def test_a_data_plan_of_a_result_asks_only_what_its_result_did_not_read(made, tmp_path):
    """data plan verifies its parent: a recorded reading is not asked again, a column without one still is."""
    wide = tmp_path / "wide.csv"
    wide.write_text("time,v,w\n" + "".join(f"{HOURS[h]},{CELL[h]},{CELL[h]}\n" for h in range(24)))
    run("data", "compose", "--input", wide, "--timestamp-column", "time", "--single-series", "--reading", "v",
        NO_CODES, "--output", tmp_path / "partial")  # fmt: skip
    task = ("--task", "imputation", "--timestamp", "time", "--split-policy", "chronological", "--window-size", "4")
    for parent, features, open_columns in (
        (made / "rr", "x,y", []),
        (made / "cc", "v", []),
        (tmp_path / "partial", "v,w", ["w"]),
    ):
        planned = run("data", "plan", "--result", parent, *task, "--features", features, "--output",
                      tmp_path / f"plan-{parent.name}")  # fmt: skip
        assert [item["details"]["column"] for item in planned["questions"]] == open_columns, planned
        assert planned["status"] == ("needs_input" if open_columns else "ok"), planned


@pytest.mark.parametrize(("parent", "features"), [("rr", "x,y"), ("cc", "v")])
def test_a_regular_grid_preview_of_a_result_reads_it_as_recorded(made, tmp_path, parent, features):
    """The grid preview plans a temporal operation on the verified result: it asks nothing that result read."""
    previewed = run("data", "time-basis", "--result", made / parent, "--timestamp", "time", "--features", features,
                    "--frequency", "1h")  # fmt: skip
    assert previewed["status"] == "ok" and asked(previewed) == [], previewed
    planned = run("data", "plan", "--result", made / parent, "--task", "imputation", "--timestamp", "time",
                  "--features", features, "--split-policy", "chronological", "--window-size", "4", "--time-basis",
                  "regular_grid", "--frequency", "1h", "--time-confirmation", "Confirmed hourly grid", "--output",
                  tmp_path / "p")  # fmt: skip
    assert "VALUE_READING_UNDECLARED" not in asked(planned), planned


def test_a_receipt_beside_a_csv_is_not_verification(made, tmp_path):
    """Only a reader that verified the result skips its questions: a stale or renamed copy must still be asked about."""
    import shutil

    from ai4ts.data_protocols import inspect_csv

    copy = tmp_path / "rr"
    shutil.copytree(made / "rr", copy)
    (copy / "renamed.csv").write_bytes((copy / "data.csv").read_bytes())
    with (copy / "data.csv").open("a") as stream:
        stream.write("a,2024-02-02T00:00:00Z,-999,-999\n")
    for path in (copy / "data.csv", copy / "renamed.csv"):
        decisions = inspect_csv(path)["column_account"]["decisions"]
        assert "VALUE_READING_UNDECLARED" in [item["reason"] for item in decisions], path


@pytest.mark.parametrize(
    "declared", [{"readings": {"x": {"missing": ["1"]}}}, {"timestamp_format": "%Y"}, {"epoch_unit": "s"}]
)
def test_a_merge_parent_keeps_the_readings_its_result_recorded(made, tmp_path, declared):
    """Reading a parent's cells again by a new declaration would change verified evidence without a new result."""
    parent = source("r", made / "rr" / "data.csv", ["x"], ["y"], **declared)
    declared_file = sources(tmp_path, parent, source("o", made / "other.csv", ["z"]))
    reply = run("data", "merge", "plan", "--sources", declared_file, "--join", "left", "--entity-meaning",
                "Same ids", "--output", tmp_path / "m", code=1)  # fmt: skip
    field = "readings" if "readings" in declared else "timestamp_reading"
    assert_produced(reply, REGISTRY, "DECLARATION_INVALID", "parent_reading", details={"source": "r", "field": field})


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    """A reshape and a merge planned by a reader that never asked about -999, as earlier versions did.

    The results such plans produced are checked against artifacts of an earlier version outside this suite: a run's
    worker process cannot be given this reader.
    """
    from ai4ts.data_protocols.preparation import values

    long = tmp_path / "long.csv"
    long.write_text("id,time,metric,value\n" + "".join(f"a,{HOURS[h]},x,{CELL[h]}\n" for h in range(24)))
    wide = tmp_path / "wide.csv"
    wide.write_text("id,time,v\n" + "".join(f"a,{HOURS[h]},{CELL[h]}\n" for h in range(24)))
    other = tmp_path / "other.csv"
    other.write_text("id,time,z\n" + "".join(f"a,{HOURS[h]},{h}\n" for h in range(24)))
    with monkeypatch.context() as patch:
        patch.setattr(values, "candidate_rules", lambda raw: [])
        run("data", "reshape", "plan", "--input", long, "--output", tmp_path / "rp", "--sample-id", "id",
            "--timestamp", "time", "--variable", "metric", "--value", "value", "--feature", "x")  # fmt: skip
        declared = sources(tmp_path, source("w", wide, ["v"]), source("o", other, ["z"]))
        run("data", "merge", "plan", "--sources", declared, "--join", "left", "--entity-meaning", "Same ids",
            "--output", tmp_path / "mp")  # fmt: skip
    return tmp_path


def test_an_earlier_plan_that_never_asked_about_a_column_is_planned_again(legacy):
    """Its files are the originals, so restoring them fixes nothing: the refusal names the column to answer for."""
    reshape = {"plan_kind": "reshape", "path": "plan.json", "check": "reading", "column": "value"}
    merge = {"plan_kind": "merge", "path": "plan.json", "check": "reading", "column": "v", "source": "w"}
    for args, details in (
        (("data", "reshape", "run", "--input", legacy / "long.csv", "--plan", legacy / "rp" / "plan.json"), reshape),
        (("data", "merge", "run", "--plan", legacy / "mp" / "plan.json"), merge),
    ):
        reply = run(*args, "--output", legacy / f"again-{details['plan_kind']}", code=1)
        assert_produced(reply, REGISTRY, "PLAN_CHANGED", "reading_open", details=details)


def test_a_plan_whose_files_changed_since_it_was_made_is_restored_not_planned_again(tmp_path):
    """New codes in a changed source, or a reading removed from a copied plan, open a question on replay.

    The plan's bound files or its own content changed, so restoring them is the recovery, not planning again.
    """
    long = tmp_path / "long.csv"
    wide = tmp_path / "wide.csv"
    other = tmp_path / "other.csv"
    other.write_text("id,time,z\n" + "".join(f"a,{HOURS[h]},{h}\n" for h in range(24)))

    def write(cells):
        long.write_text("id,time,metric,value\n" + "".join(f"a,{HOURS[h]},x,{cells[h]}\n" for h in range(24)))
        wide.write_text("id,time,v\n" + "".join(f"a,{HOURS[h]},{cells[h]}\n" for h in range(24)))

    roles = ("--sample-id", "id", "--timestamp", "time", "--variable", "metric", "--value", "value", "--feature", "x")
    write({hour: str(hour) for hour in range(24)})
    run("data", "reshape", "plan", "--input", long, "--output", tmp_path / "rp", *roles)
    declared = sources(tmp_path, source("w", wide, ["v"]), source("o", other, ["z"]))
    run("data", "merge", "plan", "--sources", declared, "--join", "left", "--entity-meaning", "Same ids",
        "--output", tmp_path / "mp")  # fmt: skip
    write(CELL)
    run("data", "reshape", "plan", "--input", long, "--output", tmp_path / "declared", *roles, "--reading", "value",
        NO_CODES)  # fmt: skip
    edited = json.loads((tmp_path / "declared" / "plan.json").read_text())
    del edited["request"]["readings"]
    (tmp_path / "edited.json").write_text(json.dumps(edited))
    for n, (kind, args) in enumerate((
        ("reshape", ("data", "reshape", "run", "--input", long, "--plan", tmp_path / "rp" / "plan.json")),
        ("merge", ("data", "merge", "run", "--plan", tmp_path / "mp" / "plan.json")),
        ("reshape", ("data", "reshape", "run", "--input", long, "--plan", tmp_path / "edited.json")),
    )):  # fmt: skip
        reply = run(*args, "--output", tmp_path / f"again-{n}", code=1)
        details = {"plan_kind": kind, "path": "plan.json", "check": "replay"}
        assert_produced(reply, REGISTRY, "PLAN_CHANGED", "bound_or_unknown", details=details)
