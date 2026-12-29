"""Verify the real selection command, including the handoff inspect step, on each contract transport."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import agent_contract, cli
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.data_protocols.temporal.entity_selection import select_entities
from ai4ts.tsa_cli_core import load_child

CASES = {
    "select-raw": "ok",
    "select-result": "ok",
    "select-small": "ok",
    "select-small-result": "ok",
    "select-occupied": "error",
    "select-partial": "error",
    "select-stacked": "error",
    "inspect-selection": "ok",
    "inspect-selection-open": "needs_input",
}
GOLDENS = {"select-raw", "select-small", "select-occupied", "inspect-selection"}


def setup(case):
    values = ["1", "-", "2"] if case.endswith("open") else ["1", "3", "2"]
    Path("series.csv").write_text(
        "id,t,x\n"
        + "".join(f"{name},2024-02-01T0{i}:00:00Z,{x}\n" for name in ("01", "1", "NA") for i, x in enumerate(values))
    )
    source = ["--input", "series.csv"]
    if case.endswith("result"):
        compose_sources(["series.csv"], timestamp_column="t", sample_id="id", sample_id_reading="text",
                        output="composed")  # fmt: skip
        source = ["--result", "composed"]
    if case.startswith("inspect") or case == "select-stacked":
        select_entities("series.csv", "chosen", sample_id_col="id", timestamp_col="t", max_entities=2, seed=1)
        source = ["--result", "chosen"]
    if case.startswith("inspect"):
        return ["data", "inspect", *source, "--json"]
    if case == "select-occupied":
        Path("out").mkdir()
    cap = "3" if "small" in case else "2"
    return [
        "data",
        "select-entities",
        *source,
        "--max-entities",
        cap,
        "--seed",
        "1",
        "--sample-id",
        "id",
        "--timestamp",
        "t",
        "--output",
        "out",
        "--json",
    ]


def inject(patch):
    from ai4ts.data_protocols.temporal import entity_selection

    original = entity_selection._publish_file

    def partial(path, output):
        if path.name == "result.json":
            raise PermissionError("injected write refusal")
        original(path, output)

    patch.setattr(entity_selection, "_publish_file", partial)


def launch(case, args, transport, monkeypatch):
    if transport == "subprocess":
        script = "from ai4ts.cli import cli; "
        if case == "select-partial":
            script += "from test_entity_payloads import inject, pytest; inject(pytest.MonkeyPatch()); "
        result = subprocess.run(
            [sys.executable, "-c", script + "cli.main()", *args],
            check=False,
            capture_output=True,
            timeout=180,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), *sys.path])},
        )
        return result.stdout, result.returncode
    if case == "select-partial":
        inject(monkeypatch)
    if transport == "compact":
        monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
    result = CliRunner().invoke(cli, args)
    return result.stdout_bytes, result.exit_code


def verify(case, response):
    data = response["data"]
    for row in data.get("artifacts", []):
        path = Path(row["path"]["path"])
        assert path.stat().st_size == row["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        assert row["usable"] == (case != "select-partial")
    if case == "select-stacked":
        from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

        assert_produced(response, REGISTRY, "RESULT_INPUT_UNSUPPORTED", "full_parent")
    if CASES[case] == "error":
        if case == "select-partial":
            assert data["artifacts"][0]["access"] == "left" and "stage" not in data
        else:
            assert data == {}
        assert not response["next_steps"]
        return
    assert data["population"] == 3 and data["seed"] == 1
    assert data["n_entities"] == data["max_entities"] == (3 if "small" in case else 2)
    source = "composed/data.csv" if case.endswith("result") else "series.csv"
    assert data["source_sha256"] == hashlib.sha256(Path(source).read_bytes()).hexdigest()
    if "small" in case:
        assert data["selected"] is False and not Path("out").exists() and "stage" not in data
        assert not response["next_steps"]
        return
    assert data["selected"] is True and data["stage"] == "success"
    ref = data["derived_result"]
    root = Path(ref["path"]["path"])
    assert ref["result_sha256"] == hashlib.sha256((root / "result.json").read_bytes()).hexdigest()
    assert ref["derived_sha256"] == hashlib.sha256((root / "data.csv").read_bytes()).hexdigest()
    if case.startswith("inspect"):
        assert data["kind"] == "selection" and data["rows"] == 6
        if case.endswith("open"):
            assert response["questions"][0]["reason"] == "VALUE_READING_UNDECLARED"
    else:
        (step,) = response["next_steps"]
        assert step["argv"] == ["ai4ts-cli", "data", "inspect", "--result", "out", "--json"]
        assert not step["requires_approval"]


@pytest.mark.parametrize("transport", ("in-process", "subprocess", "compact"))
@pytest.mark.parametrize("case", CASES)
def test_entity_payload(case, transport, tmp_path, monkeypatch):
    from golden_index import assert_golden
    from test_result_payloads import GOLDEN, _normalize
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    args = setup(case)
    with witness(case, transport):
        stdout, code = launch(case, args, transport, monkeypatch)
    if transport == "compact":
        assert not json.loads(stdout)["complete"]
    response = load_child(stdout)
    assert (code, response["status"]) == (int(CASES[case] == "error"), CASES[case]), response
    verify(case, response)
    if case in GOLDENS:
        assert_golden(GOLDEN / f"result-{case}.json", _normalize(response))
