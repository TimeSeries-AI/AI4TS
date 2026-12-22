"""Evidence and clarification on synthetic retail and equipment CSVs."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.tsa_cli_core import load_child


def invoke(*args):
    """The full response, read from the detail file, as an agent reads it before acting."""
    detail = Path(tempfile.mkdtemp()) / "response.json"
    result = CliRunner().invoke(cli, ["data", *map(str, args), "--json", "--detail-output", str(detail)])
    assert result.exit_code == 0, result.output
    response = load_child(result.stdout, str(detail))
    assert response["status"] == json.loads(result.stdout)["status"]
    return response


def assert_account(reply, header):
    if reply.get("command") in ("data profile", "data time-basis", "data plan", "data plan-summary"):
        columns = reply["data"]["columns"]
        assert [(row["position"], row["column"]) for row in columns] == list(enumerate(header))
        # The whole account is saved beside the public columns: a query's record or a plan's column record.
        (record,) = [item for item in reply["data"]["artifacts"] if item["role"] in ("record", "evidence")]
        account = json.loads(Path(record["path"]["path"]).read_bytes())["column_account"]
        for row in columns:
            expected = account["columns"][row["column"]]
            assert all(row[key] == expected[key] for key in ("role", "origin", "reason", "evidence"))
        assert [row["column"] for row in columns if row["entity_candidate"]] == account["entity_candidates"]
        if reply["command"] != "data plan-summary":  # an observed plan asks nothing
            assert bool(reply["questions"]) == bool(account["questions"])
    elif reply.get("command") in ("data compose", "data inspect"):
        columns = reply["data"]["columns"]
        assert [(row["position"], row["column"]) for row in columns] == list(enumerate(header))
        # The whole account stays beside the public columns, as display.
        account = reply["data"]["unstable"]["column_account"]
        for row in columns:
            expected = account["columns"][row["column"]]
            assert all(row[key] == expected[key] for key in ("role", "origin", "reason", "evidence"))
        assert [row["column"] for row in columns if row["entity_candidate"]] == account["entity_candidates"]
    else:
        account = reply["data"]["column_account"]
    assert account["header"] == header
    assert list(account["columns"]) == header
    assert all(item["role"] and item["reason"] and item["evidence"] for item in account["columns"].values())
    assert 1 <= len(account["sample_rows"]) <= 3
    assert all(len(row) == len(header) for row in account["sample_rows"])
    return account


@pytest.mark.parametrize("case", ["string", "source", "numeric", "segments"])
def test_composition_entity_evidence(tmp_path, case):
    paths = [tmp_path / f"shop-{i}.csv" for i in range(2)]
    header = ["clock", "units"] if case == "source" else ["clock", "units", "branch"]
    for i, path in enumerate(paths):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for hour in range(3):
                clock = f"2024-01-02T{hour + (i * 3 if case == 'segments' else 0):02}:00Z"
                code = 101 + i if case == "numeric" else "Oak" if i == 0 or case == "segments" else "Elm"
                writer.writerow([clock, hour] + ([code] if case != "source" else []))
    root = tmp_path / "composed"
    options = ["--input", paths[0], "--input", paths[1], "--timestamp-column", "clock"]
    composed = invoke("compose", *options, "--output", root)
    inspected = invoke("inspect", "--result", root)
    profile = invoke("profile", "--result", root)
    basis = invoke("time-basis", "--result", root)
    plan = invoke("plan", "--result", root, "--task", "imputation", "--output", tmp_path / "plan")
    raw_inspection = invoke("inspect", root / "data.csv")
    plan_summary = invoke("plan-summary", "--plan", tmp_path / "plan" / "plan.json")
    # A command that only displays a saved plan returns ok and shows the plan's recorded questions in data.
    assert plan_summary["status"] == "ok" and plan_summary["questions"] == []
    recorded = {item["reason"] for item in plan_summary["data"]["recorded"]["questions"]}
    assert recorded & {"ENTITY_AMBIGUOUS", "SOURCE_SEGMENTS_AMBIGUOUS", "SOURCE_IDENTITY_UNDECLARED"}
    (asked,) = (item for item in composed["questions"] if item["reason"] != "CLOCK_AMBIGUOUS")
    assert asked["answer"]["argv"][asked["answer"]["argv"].index("--output") + 1] == f"{root}-2"
    if case in ("string", "numeric"):
        assert asked["reason"] == "ENTITY_AMBIGUOUS" and asked["choices"][0]["args"] == ["--sample-id", "branch"]
    else:
        assert asked["reason"] == ("SOURCE_SEGMENTS_AMBIGUOUS" if case == "segments" else "SOURCE_IDENTITY_UNDECLARED")
        separate = next(item for item in asked["choices"] if item["value"] == "separate")
        assert separate["supply"] == {"option": "--source-entity", "value_type": "string"}
        assert separate["argv"][:3] == ["ai4ts-cli", "data", "compose"] and "--source-entity" not in separate["argv"]
        if case == "segments":
            segments = next(item for item in asked["choices"] if item["value"] == "segments")
            assert "--single-series" in segments["argv"]
    for reply in (composed, inspected, profile, basis, plan, raw_inspection, plan_summary):
        account = assert_account(reply, header)
        assert reply["status"] == ("ok" if reply is plan_summary else "needs_input")
        if reply["command"] in ("data profile", "data time-basis"):
            assert asked["reason"] in {q["reason"] for q in reply["questions"]}
        question = " ".join(account["questions"])
        if case in ("string", "numeric"):
            assert account["entity_candidates"] == ["branch"]
            assert "branch" in question and "--sample-id" in question
        else:
            assert not account["entity_candidates"]
            assert account["source_identity_candidate"]
            assert "--source-entity" in question
            if case == "segments":
                assert "--single-series" in question
    resolution = (
        ["--sample-id", "branch"]
        if case in ("string", "numeric")
        else (["--single-series"] if case == "segments" else ["--source-entity", "shop"])
    )
    confirmed = tmp_path / "confirmed"
    assert invoke("compose", *options, *resolution, "--output", confirmed)["status"] == "ok"
    profiled = invoke("profile", "--result", confirmed)
    assert profiled["status"] == "ok"
    assert profiled["data"]["dataset_stats"]["n_samples"] == (1 if case == "segments" else 2)
    assert (
        profiled["data"]["schema_mapping"]["sample_id_col"]
        == {
            "string": "branch",
            "numeric": "branch",
            "segments": None,
            "source": "shop",
        }[case]
    )


def test_date_parts_show_input_and_derived_columns(tmp_path):
    source = tmp_path / "inventory.csv"
    header = ["year", "month", "day", "hour", "stock"]
    source.write_text(",".join(header) + "\n2024,1,2,3,5\n2024,1,2,4,7\n")
    raw = invoke("inspect", source)
    account = assert_account(raw, header)
    assert all(account["columns"][name]["role"] == "date_part" for name in header[:4])
    assert raw["status"] == "needs_input"
    assert "--date-parts" in " ".join(account["questions"])
    root = tmp_path / "clock"
    composed = invoke(
        "compose",
        "--input",
        source,
        "--date-parts",
        "year,month,day,hour",
        "--timezone",
        "UTC",
        "--output",
        root,
    )
    assert composed["status"] == "ok"
    assert_account(composed, [*header, "timestamp"])


def test_long_layout_names_the_structural_alternatives(tmp_path):
    source = tmp_path / "equipment.csv"
    header = ["clock", "line", "channel", "reading"]
    source.write_text(
        ",".join(header)
        + "\n"
        + "".join(
            f"2024-02-01T{hour:02}:00Z,{line},{channel},{100 * hour + 10 * (line == 'right') + (channel == 'outlet')}\n"
            for hour in range(3)
            for line in ("left", "right")
            for channel in ("inlet", "outlet")
        )
    )
    for reply in (invoke("inspect", source), invoke("profile", "--input", source)):
        account = assert_account(reply, header)
        assert reply["status"] == "needs_input"
        if reply["command"] == "data profile":
            layout = next(q for q in reply["questions"] if q["reason"] == "LAYOUT_KEYS_AMBIGUOUS")
            assert {choice["value"]["variable"] for choice in layout["choices"]} == {"line", "channel"}
        assert account["long_layouts"]
        assert {"line", "channel"} == {name for layout in account["long_layouts"] for name in layout["key_columns"]}
        assert "--variable" in " ".join(account["questions"])


def test_constant_text_is_accounted_for_without_an_entity_question(tmp_path):
    source = tmp_path / "inventory.csv"
    header = ["clock", "sample_id", "stock"]
    source.write_text(",".join(header) + "\n2024-01-02T03:00Z,A,5\n2024-01-02T04:00Z,A,7\n")
    for reply in (invoke("inspect", source), invoke("profile", "--input", source)):
        account = assert_account(reply, header)
        assert reply["status"] == "ok"
        assert account["entity_candidates"] == []
        assert account["questions"] == []
        assert account["columns"]["sample_id"]["role"] == "excluded"
        assert account["sample_rows"][0] == ["2024-01-02T03:00Z", "A", "5"]


def test_multiple_entity_candidates_are_not_ranked_by_name(tmp_path):
    source = tmp_path / "retail.csv"
    header = ["clock", "id", "shop", "sales"]
    source.write_text(
        ",".join(header) + "\n2024-01-02T03:00Z,1,Oak,5\n2024-01-02T03:00Z,2,Elm,5\n"
        "2024-01-02T04:00Z,1,Oak,7\n2024-01-02T04:00Z,2,Elm,7\n"
    )
    pending = invoke("profile", "--input", source)
    assert pending["status"] == "needs_input"
    account = assert_account(pending, header)
    assert account["entity_candidates"] == ["id", "shop"]
    assert pending["questions"][0]["details"]["candidates"] == ["id", "shop"]
    # Every time holds two rows, so keeping one of them as a single series is not offered.
    assert [choice["value"] for choice in pending["questions"][0]["choices"]] == ["id", "shop"]
    confirmed = invoke("profile", "--input", source, "--sample-id", "shop")
    assert confirmed["status"] == "ok"
    assert confirmed["data"]["schema_mapping"]["sample_id_col"] == "shop"


@pytest.mark.parametrize("step", [0.37, 3], ids=["decimals", "integers"])
def test_a_counter_that_hardly_repeats_is_not_a_series_identifier(tmp_path, step):
    """Its values are unique at every time, but a series of its own would hold a single row."""
    path = tmp_path / "source.csv"
    rows = [
        f"{unit},2024-01-01T{hour:02d}:00:00Z,{100 * number + step * hour}"
        for number, unit in enumerate("ab")
        for hour in range(24)
    ]
    path.write_text("unit,time,energy\n" + "\n".join(rows) + "\n")
    account = assert_account(invoke("profile", "--input", path), ["unit", "time", "energy"])
    assert account["entity_candidates"] == ["unit"]


def test_wide_account_remains_complete_in_detail(tmp_path):
    source = tmp_path / "equipment.csv"
    header = [f"reading_{i}" for i in range(120)]
    source.write_text(",".join(header) + "\n" + ",".join(["5"] * len(header)) + "\n")
    reply = invoke("inspect", source)
    # Machine data are whole (round 8): every column is in the response, and the legacy record is still written.
    assert_account(reply, header)
    assert [row["missing_cells"] for row in reply["data"]["columns"]] == [0] * len(header)
    (record,) = [item for item in reply["data"]["artifacts"] if item["role"] == "record"]
    detail = json.loads(Path(record["path"]["path"]).read_text())
    assert_account({"data": detail}, header)
