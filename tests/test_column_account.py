"""Evidence and clarification on synthetic retail and equipment CSVs."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli


def invoke(*args):
    result = CliRunner().invoke(cli, ["data", *map(str, args), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def assert_account(reply, header):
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
    composed = invoke("temporal", "compose", *options, "--output", root)
    inspected = invoke("temporal", "inspect", "--result", root)
    profile = invoke("profile", "--temporal-result", root)
    basis = invoke("time-basis", "--temporal-result", root)
    plan = invoke("plan", "--temporal-result", root, "--task", "imputation", "--output", tmp_path / "plan")
    raw_inspection = invoke("inspect", root / "data.csv")
    plan_summary = invoke("plan-summary", "--plan", tmp_path / "plan" / "plan.json")
    for reply in (composed, inspected, profile, basis, plan, raw_inspection, plan_summary):
        account = assert_account(reply, header)
        assert reply["status"] == "needs_input"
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
    assert invoke("temporal", "compose", *options, *resolution, "--output", confirmed)["status"] == "ok"
    profiled = invoke("profile", "--temporal-result", confirmed)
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
        "temporal",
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
    assert "id, shop" in account["questions"][0]
    confirmed = invoke("profile", "--input", source, "--sample-id", "shop")
    assert confirmed["status"] == "ok"
    assert confirmed["data"]["schema_mapping"]["sample_id_col"] == "shop"


def test_wide_account_remains_complete_in_detail(tmp_path):
    source = tmp_path / "equipment.csv"
    header = [f"reading_{i}" for i in range(120)]
    source.write_text(",".join(header) + "\n" + ",".join(["5"] * len(header)) + "\n")
    reply = invoke("inspect", source)
    assert len(json.dumps(reply).encode()) < 8192
    assert "column_account" in reply["data"]["truncated"]
    detail = json.loads(Path(reply["data"]["artifacts"]["detail"]["path"]).read_text())
    assert_account({"data": detail}, header)
