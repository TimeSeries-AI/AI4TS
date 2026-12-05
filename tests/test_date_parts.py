"""Date-part composition, strict clocks, and downstream lineage."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json

import pytest
from click.testing import CliRunner

from ai4ts.cli.main import cli
from ai4ts.data_protocols.ingestion import inspect_csv
from ai4ts.data_protocols.registry import file_sha256


def invoke(*args):
    result = CliRunner().invoke(cli, ["data", *map(str, args)])
    return json.loads(result.output)


def compose(out, *sources, timezone="UTC", parts="year,month,day,hour", entity=None):
    args = [arg for source in sources for arg in ("--input", source)]
    if entity is not None:
        args.extend(("--sample-id", entity))
    return invoke("temporal", "compose", *args, "--date-parts", parts, "--timezone", timezone, "--output", out)


def test_date_parts_compose_keeps_row_identity_and_ingestion_roles(tmp_path):
    inputs = [tmp_path / f"{entity}.csv" for entity in ("one", "two")]
    for source in inputs:
        source.write_text(
            "year,month,day,hour,minute,second,station,x,code\n"
            + "".join(f"2024,3,1,{i},30,42,{source.stem},{i if i else 'NA'},001\n" for i in range(24))
        )
    candidates = inspect_csv(inputs[0])["candidates"]
    for part in ("year", "month", "day", "hour", "minute", "second"):
        assert candidates[part]["role"] == "date_part"
        assert "data temporal compose" in candidates[part]["reason"]
    raw = invoke("time-basis", "--input", inputs[0], "--sample-id", "station", "--features", "x")
    assert raw["status"] == "needs_clarification"
    assert "data temporal compose" in raw["unresolved"][0]

    root = tmp_path / "composed"
    result = compose(
        root, *inputs, timezone="Asia/Shanghai", parts="year,month,day,hour,minute,second", entity="station"
    )
    assert result["status"] == "success", result
    manifest = json.loads((root / "result.json").read_text())
    assert manifest["sources"] == [
        {"path": str(source), "sha256": file_sha256(source), "rows": 24, "output_start": i * 24}
        for i, source in enumerate(inputs)
    ]
    data = root / "data.csv"
    with data.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["timestamp"] == "2024-02-29T16:30:42Z"
    assert rows[24]["station"] == "two" and rows[24]["code"] == "001"
    assert invoke("temporal", "inspect", "--result", root)["status"] == "success"

    preview = invoke(
        "time-basis",
        "--input",
        data,
        "--temporal-result",
        root,
        "--sample-id",
        "station",
        "--features",
        "x",
    )
    assert preview["status"] == "ready", preview
    assert [entity["regular_step_seconds"] for entity in preview["entities"]] == [3600, 3600]
    assert preview["finite_support"]["x"]["missing"] == 2
    planned = invoke(
        "plan",
        "--input",
        data,
        "--temporal-result",
        root,
        "--sample_id",
        "station",
        "--features",
        "x",
        "--split_policy",
        "entity_chronological",
        "--window_size",
        "1h",
        "--n_pred_steps",
        "1h",
        "--target_features",
        "x",
        "--window-stride",
        "3",
        "--window-phase",
        "aligned",
        "--task",
        "forecasting",
        "--output",
        tmp_path / "plan",
    )
    assert planned["status"] == "ready", planned
    plan = json.loads((tmp_path / "plan" / "plan.json").read_text())
    assert plan["temporal_result"]["derived_sha256"] == file_sha256(data)
    assert plan["parameters"]["window_stride"] == 3
    assert plan["request"]["window_phase"] == plan["parameters"]["window_phase"] == "aligned"
    # Updating the declared output digest does not bypass independent row verification.
    data.write_text(data.read_text().replace(",one,NA,001,", ",one,NA,002,"))
    manifest["derived_sha256"] = file_sha256(data)
    (root / "result.json").write_text(json.dumps(manifest))
    assert invoke("temporal", "inspect", "--result", root)["status"] == "failed"


@pytest.mark.parametrize(
    "row,timezone,message",
    [
        ("2024,2,30,0,1", "UTC", "Invalid date parts"),
        ("2024,2,1,,1", "UTC", "integer hour"),
        ("2024,2,1,24,1", "UTC", "Invalid date parts"),
        ("2024,3,10,2,1", "America/New_York", "Nonexistent local time"),
        ("2024,11,3,1,1", "America/New_York", "Ambiguous local time"),
    ],
)
def test_date_parts_reject_invalid_local_time(tmp_path, row, timezone, message):
    source = tmp_path / "raw.csv"
    source.write_text("year,month,day,hour,x\n" + row + "\n")
    root = tmp_path / "composed"
    result = compose(root, source, timezone=timezone)
    assert result["status"] == "failed" and message in result["error"]
    assert not (root / "result.json").exists()


def test_date_parts_requires_explicit_timezone_and_columns(tmp_path):
    source = tmp_path / "raw.csv"
    source.write_text("year,month,day,clock,x\n2024,2,1,0,1\n")
    root = tmp_path / "composed"
    args = ("temporal", "compose", "--input", source, "--date-parts", "year,month,day,hour", "--output", root)
    assert "--timezone" in invoke(*args)["error"]
    result = invoke(*args, "--timezone", "UTC")
    assert result["status"] == "failed" and "hour" in result["error"]


def test_timestamp_composition_preserves_sources_and_verifies(tmp_path):
    from shlex import split

    from ai4ts.data_protocols.date_parts import compose_date_parts

    first, second = (tmp_path / name for name in ("source one.csv", "source two.csv"))
    first.write_text("time,station,x\n2024-01-01 01:00:00,one,001\n")
    second.write_text("time,station,x\n2024-01-01T06:00:00Z,two,002\n2024-01-01T07:00:00.123456789Z,two,003\n")
    root = tmp_path / "composed"
    result = compose_date_parts(
        [first, second], timezone="America/New_York", output=root, timestamp_column="time", sample_id="station"
    )
    assert result["sources"] == [
        {"path": str(path), "sha256": file_sha256(path), "rows": rows, "output_start": start}
        for path, rows, start in ((first, 1, 0), (second, 2, 1))
    ]
    assert (root / "data.csv").read_text().splitlines() == [
        "time,station,x",
        "2024-01-01T06:00:00Z,one,001",
        "2024-01-01T06:00:00Z,two,002",
        "2024-01-01T07:00:00.123456789Z,two,003",
    ]
    command = split(result["command"])
    assert command[:3] == ["ai4ts-cli", "data", "temporal"]
    assert command[command.index("--output") + 1] == str(root)
    replay = tmp_path / "replay"
    command[command.index("--output") + 1] = str(replay)
    response = invoke(*command[2:])
    assert response["status"] == "ok" and response["data"]["status"] == "success"
    assert (replay / "data.csv").read_bytes() == (root / "data.csv").read_bytes()
    assert invoke("temporal", "inspect", "--result", root)["status"] == "success"
    preview = invoke(
        "time-basis", "--temporal-result", root, "--timestamp", "time", "--sample-id", "station", "--features", "x"
    )
    assert preview["status"] == "ready", preview
    first.write_text(first.read_text().replace("001", "009"))
    assert invoke("temporal", "inspect", "--result", root)["status"] == "failed"


@pytest.mark.parametrize(
    "first,second,timezone,message",
    [
        ("2024-01-01T06:00Z,one,1\n", "2024-01-01T01:00-05:00,one,2\n", (), "Duplicate composition timestamp"),
        ("2024-01-01T06:00Z,one,1\n2024-01-01T06:00Z,one,2\n", "", (), "Duplicate composition timestamp"),
        ("bad,one,1\n", "", (), "ISO 8601"),
        ("now,one,1\n", "", ("--timezone", "UTC"), "ISO 8601"),
        ("2024-01-01 06:00,one,1\n", "", (), "--timezone"),
        ("2024-11-03 01:00,one,1\n", "", ("--timezone", "America/New_York"), "ambiguous"),
        ("2024-03-10 02:00,one,1\n", "", ("--timezone", "America/New_York"), "nonexistent"),
    ],
)
def test_timestamp_composition_rejects_invalid_times(tmp_path, first, second, timezone, message):
    sources = []
    for i, rows in enumerate((first, second)):
        if rows:
            path = tmp_path / f"{i}.csv"
            path.write_text("time,station,x\n" + rows)
            sources.extend(("--input", path))
    output = tmp_path / "composed"
    result = invoke(
        "temporal",
        "compose",
        *sources,
        "--timestamp-column",
        "time",
        "--sample-id",
        "station",
        *timezone,
        "--output",
        output,
    )
    assert result["status"] == "failed" and message in result["error"], result
    assert "source row" in result["error"]
    assert not (output / "result.json").exists()


def test_timestamp_composition_requires_matching_headers_and_one_clock(tmp_path):
    first, second = (tmp_path / f"{i}.csv" for i in range(2))
    first.write_text("time,x\n2024-01-01T00:00Z,1\n")
    second.write_text("time,y\n2024-01-01T00:00Z,2\n")
    args = ("temporal", "compose", "--input", first, "--input", second, "--output", tmp_path / "composed")
    for clock in [(), ("--timestamp-column", "time", "--date-parts", "year,month,day,hour")]:
        result = invoke(*args, *clock)
        assert "exactly one of --date-parts and --timestamp-column" in result["error"]
    result = invoke(*args, "--timestamp-column", "time")
    assert "exactly the same ordered columns" in result["error"]
