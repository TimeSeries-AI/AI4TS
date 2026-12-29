"""Exercise real data query producers and compare their verified full responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import agent_contract, cli
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.tsa_cli_core import load_child

GOLDEN = Path(__file__).with_name("golden")
SERIES = "time,001,x\n2024-01-01T00:00:00Z,5,8\n2024-01-01T01:00:00Z,9,\n"
PLAIN = "x,y\n4,3\n8,5\n"
CLOCK = "time\n2024-01-01T00:00:00Z\n2024-01-01T01:00:00Z\n"
EMPTY = "x,y\n"
WIDE = ",".join(f"x{i}" for i in range(24)) + "\n" + "5," * 23 + "5\n"
TIME = "--input source.csv --timestamp time --features x,001"
# The primary cases cover every reachable outcome. Use stable cwd paths for the saved responses.
SCAN_FAILURES = {
    "time-replaced": TIME + " --frequency 3h",
    "time-duplicate": TIME + " --frequency 30min",
    "time-result-duplicate": "--result parent --features x,001 --frequency 30min",
    "time-planner-final": TIME + " --frequency 30min",
    "time-planner-access": TIME + " --frequency 30min",
    "time-refusal-recheck": TIME + " --frequency 3h",
    "time-late-recheck": TIME + " --grid-mode aggregate",
}
CASES = {
    **{case: ("time-basis", "error", SERIES, args) for case, args in SCAN_FAILURES.items()},
    "profile-ok": ("profile", "ok", SERIES, "--input source.csv"),
    "profile-ask": ("profile", "needs_input", PLAIN, "--input source.csv --task forecasting"),
    "profile-error": ("profile", "error", EMPTY, "--input source.csv"),
    "time-grid": ("time-basis", "ok", SERIES, TIME + " --frequency 30min"),
    "time-late": ("time-basis", "needs_input", SERIES, TIME + " --grid-mode aggregate"),
    "time-refusal": ("time-basis", "error", SERIES, TIME + " --frequency 3h"),
    "convert-ok": ("convert", "ok", PLAIN, "source.csv -o table"),
    "convert-error": ("convert", "error", SERIES, "source.csv"),
    "profile-wide": ("profile", "ok", WIDE, "--input source.csv"),
    "profile-clock": ("profile", "ok", CLOCK, "--input source.csv"),
    "profile-result-error": ("profile", "error", SERIES, "--result broken"),
    "time-result-error": ("time-basis", "error", SERIES, "--result broken"),
    "time-result-grid": ("time-basis", "ok", SERIES, "--result parent --features x,001 --frequency 30min"),
    "time-result-late": ("time-basis", "needs_input", SERIES, "--result parent --features x,001 --grid-mode aggregate"),
    "time-result-refusal": ("time-basis", "error", SERIES, "--result parent --features x,001 --frequency 3h"),
    "profile-result": ("profile", "ok", SERIES, "--result parent"),
    "profile-result-ask": ("profile", "needs_input", SERIES, "--result parent"),
    "time-result": ("time-basis", "ok", SERIES, "--result parent --features x,001"),
    "time-result-ask": ("time-basis", "needs_input", SERIES, "--result parent"),
    "time-early": ("time-basis", "needs_input", PLAIN, "--input source.csv"),
    "time-observed": ("time-basis", "ok", SERIES, TIME),
    "time-aggregate": (
        "time-basis",
        "ok",
        SERIES,
        TIME + " --frequency 2h --grid-mode aggregate --reducers x=mean,001=last",
    ),
    "time-blocked": ("time-basis", "error", EMPTY, TIME),
    "time-early-error": ("time-basis", "error", SERIES, TIME + " --reducers bad"),
    "convert-csv": ("convert", "ok", PLAIN, "array.npy"),
    "convert-scalar": ("convert", "ok", PLAIN, "array.npz --key scalar"),
    "convert-key": ("convert", "error", PLAIN, "array.npz --key absent"),
}
GOLDEN_CASES = {
    "profile-ok",
    "profile-ask",
    "profile-error",
    "profile-wide",
    "time-grid",
    "time-late",
    "time-refusal",
    "convert-ok",
    "convert-error",
}
TRANSPORTS = ("in-process", "subprocess", "compact")


def _change_source(case, monkeypatch):
    from ai4ts.data_protocols.temporal import plans, time_basis

    module, name = time_basis, "create_temporal_plan"
    if case.endswith("-recheck"):
        name = "file_sha256"
    elif case.startswith("time-planner-"):
        module, name = plans, "file_sha256"
    original = getattr(module, name)

    def changed(path, *args, **kwargs):
        if case == "time-planner-access":
            raise PermissionError("Source inaccessible at planner fingerprint")
        source = Path(path)
        before = source.read_bytes()
        after = (
            before.replace(b"01:00:00", b"00:00:00")
            if case.endswith("duplicate")
            else before + b"2024-01-01T02:00:00Z,1,2\n"
        )
        assert after != before
        source.write_bytes(after)
        try:
            return original(path, *args, **kwargs)
        finally:
            # Even restoring the original file cannot undo a planner identity failure.
            source.write_bytes(before)

    monkeypatch.setattr(module, name, changed)


def _invoke(case, transport, monkeypatch):
    command, status, csv, options = CASES[case]
    source = Path("source.csv")
    source.write_bytes(csv.encode())
    if "--result broken" in options:
        Path("broken").mkdir()
        Path("broken/result.json").write_text("{}")
    elif "--result" in options:
        sources = [source]
        if case == "profile-result-ask":
            other = Path("other.csv")
            other.write_text(csv)
            sources.append(other)
        compose_sources(sources, output="parent", timestamp_column="time")
    if "array.npz" in options:
        np.savez("array.npz", scalar=np.array(7))
    if "array.npy" in options:
        np.save("array.npy", np.array([[4, 3], [8, 5]]))
    args = ["data", command, *options.split(), "--json"]
    if command in ("profile", "time-basis"):
        args.extend(["--record-output", "record.json"])
    if transport == "subprocess":
        script = "from ai4ts.cli import cli; "
        if case in SCAN_FAILURES:
            script += f"from test_query_payloads import _change_source, pytest; _change_source({case!r}, pytest.MonkeyPatch()); "
        result = subprocess.run(
            [sys.executable, "-c", script + "cli.main()", *args],
            check=False,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(GOLDEN.parent), *sys.path])},
            timeout=60,
        )
        stdout, code = result.stdout, result.returncode
    else:
        if case in SCAN_FAILURES:
            _change_source(case, monkeypatch)
        if transport == "compact":
            monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
        result = CliRunner().invoke(cli, args)
        stdout, code = result.stdout_bytes, result.exit_code
    shown = json.loads(stdout)
    if transport == "compact" or case == "profile-wide":
        assert shown["complete"] is False and shown["data"] == {} and shown["payloads"] == 1
    response = load_child(stdout)
    assert (code, response["status"]) == (int(status == "error"), status), response
    assert response["command"] == f"data {command}" and response["payloads"] == 1
    assert source.read_text() == csv
    return response


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify(case, response):
    data = response["data"]
    removed = {
        "stage",
        "status",
        "summary_schema",
        "truncated",
        "error",
        "errors",
        "unresolved",
        "notices",
        "column_account",
        "feature_types",
        "derived_reference",
        "path",
    }
    assert removed.isdisjoint(data) and removed.isdisjoint(data.get("unstable", {}))
    if "source" in data:
        source = Path("parent/data.csv" if "derived_result" in data else "source.csv")
        assert data["source"]["sha256"] == _digest(source)
        assert data["source"]["bytes"] == source.stat().st_size
    if "derived_result" in data:
        parent = data["derived_result"]
        assert parent["path"] == {"base": "cwd", "path": "parent"}
        assert parent["result_sha256"] == _digest("parent/result.json")
        assert parent["derived_sha256"] == _digest("parent/data.csv")
    if case in ("profile-result", "time-result", "time-result-ask"):
        assert "derived_result" in data
    if "columns" in data:
        header = CASES[case][2].splitlines()[0].split(",")
        assert [(row["position"], row["column"]) for row in data["columns"]] == list(enumerate(header))
        assert all("source" not in row for row in data["columns"])
    if case == "profile-ok":
        _, first, second = data["columns"]
        assert first["profile"]["missing_rate"] == 0 and second["profile"]["missing_rate"] == 0.5
        assert first["profile"]["value_domain"]["constant"] is False
        assert second["profile"]["value_domain"]["constant"] is True
    if case == "profile-clock":
        assert "dataset_stats" not in data and all("profile" not in row for row in data["columns"])
    if case in ("time-grid", "time-aggregate", "time-refusal", "time-late", "time-observed"):
        assert data["roles"]["feature_cols"] == ["x", "001"]
        assert [row["column"] for row in data["finite_support"]] == ["001", "x"]
        assert data["entities"][0]["row_count"] == 2
        if data.get("grid"):
            assert [row["column"] for row in data["grid"]["features"]] == ["001", "x"]
        if case == "time-late":
            assert "grid" not in data and response["questions"][0]["reason"] == "GRID_FREQUENCY_UNDECLARED"
    if case in ("time-refusal", "time-result-refusal"):
        assert set(data) == {"roles", "entities", "requires_normalization", "finite_support", "artifacts"}
    if case in SCAN_FAILURES:
        assert set(data) == {"artifacts"} and not response["questions"]
        record = json.loads(Path("record.json").read_bytes())
        assert record["finite_support"] and record["entities"]
        if case == "time-late-recheck":
            assert response["diagnostics"][0]["reason"] == "SOURCE_CHANGED"
            pending = json.loads((GOLDEN / "time-late.json").read_bytes())["data"]["artifacts"][0]
            raw = Path("record.json").read_bytes()
            if os.name == "nt":
                raw = raw.replace(b"\r\n", b"\n")
            if not pd.__version__.startswith("2."):  # pandas 2 names a text column "object" instead of "str"
                assert dict(data["artifacts"][0], bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) == dict(
                    pending, usable=False
                )
        else:
            assert record["status"] == "blocked"
            assert response["diagnostics"][0]["message"] == record["diagnostics"][0]["message"]
            if case.endswith("duplicate"):
                assert response["diagnostics"][0]["reason"] == "SOURCE_TIMESTAMP_MISMATCH"
            if case == "time-planner-final":
                assert record["errors"] == ["Source changed while planning"]
    if case == "time-blocked":
        assert set(data) == {"artifacts"}
    if case in ("time-early", "time-result-ask"):
        assert {"grid", "roles", "entities", "finite_support", "entity_count"}.isdisjoint(data)
    if Path("record.json").is_file():
        record = Path("record.json")
        assert data["artifacts"] == [
            {
                "role": "record",
                "access": "written",
                "exists": True,
                "usable": response["status"] != "error",
                "path": {"path": "record.json", "base": "cwd"},
                "bytes": record.stat().st_size,
                "sha256": _digest(record),
            }
        ]
    elif response["command"] == "data convert" and response["status"] == "ok":
        output = {"convert-ok": "table.npy", "convert-csv": "array.csv", "convert-scalar": "array.npy"}[case]
        assert Path(output).is_file() and Path(output).stat().st_size > 0
        assert data["artifacts"] == [
            {
                "role": "data",
                "access": "written",
                "exists": True,
                "usable": True,
                "path": {"path": output, "base": "cwd"},
            }
        ]
        if case == "convert-ok":
            np.testing.assert_array_equal(np.load(output), [[4, 3], [8, 5]])
        if case == "convert-scalar":
            assert data["shape"] == [] and np.load(output).item() == 7
    else:
        assert "artifacts" not in data


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_query_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    with witness(case, transport):
        response = _invoke(case, transport, monkeypatch)
    _verify(case, response)
    if case in GOLDEN_CASES:
        from golden_index import assert_golden

        assert_golden((GOLDEN / f"{case}.json"), response)


@pytest.mark.parametrize("command", ["profile", "time-basis", "convert"])
@pytest.mark.parametrize("option", ["--help", "--unknown-option"])
def test_controls(command, option):
    result = CliRunner().invoke(cli, ["data", command, option, "--json"])
    assert result.exit_code == (0 if option == "--help" else 2)
    assert "payloads" not in load_child(result.stdout)


def test_parent_segments(tmp_path, monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    (tmp_path / "link").symlink_to(target, target_is_directory=True)
    (target / "child").mkdir()
    monkeypatch.chdir(tmp_path)
    Path("target/x.csv").write_text(PLAIN)
    for args, name in [
        (["convert", "link/child/../x.csv"], "x.npy"),
        (["profile", "--input", "target/x.csv", "--record-output", "link/child/../record.json"], "record.json"),
    ]:
        response = load_child(CliRunner().invoke(cli, ["data", *args, "--json"]).stdout)
        item = response["data"]["artifacts"][0]
        assert item["path"] == {"base": "absolute", "path": os.path.abspath(f"link/{name}")}
        assert (target / name).is_file()


def test_literal_entities_in_first_seen_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("panel.csv").write_text(
        "id,time,v\n" + "".join(f"{key},2024-01-01T0{i}:00:00Z,5\n" for key in ("01", "001", "NA") for i in (0, 1))
    )
    args = [
        "data",
        "time-basis",
        "--input",
        "panel.csv",
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--features",
        "v",
        "--json",
    ]
    data = load_child(CliRunner().invoke(cli, args).stdout)["data"]
    assert [item["entity"] for item in data["entities"]] == ["01", "001", "NA"]
    record = data["artifacts"][0]
    assert record["path"]["base"] == "absolute"
    assert record["sha256"] == _digest(record["path"]["path"])
