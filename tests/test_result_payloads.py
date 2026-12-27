"""Exercise real data result producers and compare their verified full responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import agent_contract, cli
from ai4ts.tsa_cli_core import load_child

GOLDEN = Path(__file__).with_name("golden")
SERIES = "time,y,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7},{h % 3}\n" for h in range(12))
# A value column with a dash: its reading is asked (how to read '-').
AMBIGUOUS = "time,y\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{'-' if h == 3 else h}\n" for h in range(6))
NAIVE = "time,y\n" + "".join(f"2024-01-01T{h:02}:00:00,{h}\n" for h in range(6))
TALL = "time,variable,value\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{v},{h}\n" for h in range(6) for v in "ab")
PARTS = {name: f"id,time,{name}\n" + "".join(f"001,2024-01-01T{h:02}:00:00Z,{h}\n" for h in range(6)) for name in "ab"}
ROLES = {"sample_id_col": "id", "timestamp_col": "time", "label_col": None}
SOURCES = {
    "sources": [
        {
            "source_id": n,
            "path": f"{n}.csv",
            "roles": {**ROLES, "feature_cols": [n]},
            "retain_columns": [],
            "drop_columns": [],
        }
        for n in "ab"
    ]
}
COMPOSE = "--timestamp-column time --single-series"
EXPORT = "--input source.csv --timestamp time --features y,x --targets y --n-pred-steps 1"
# Case: (command, outcome, arguments). Runs and inspections of results get their plan or result in _setup.
CASES = {
    "compose-ok": ("compose", "ok", f"--input source.csv {COMPOSE} --output out"),
    "compose-ask": ("compose", "needs_input", f"--input ambiguous.csv {COMPOSE} --output out"),
    "compose-timezone": (
        "compose",
        "needs_input",
        "--input naive.csv --timestamp-column time --single-series --output out",
    ),
    "compose-occupied": ("compose", "error", f"--input source.csv {COMPOSE} --output taken"),
    "compose-changed": ("compose", "error", f"--input source.csv {COMPOSE} --output out"),
    "temporal-ok": ("temporal run", "ok", "--input source.csv --plan tp/plan.json --output out"),
    "temporal-timeout": (
        "temporal run",
        "error",
        "--input source.csv --plan tp/plan.json --output out --seconds 0.0001",
    ),
    "temporal-unrecorded": (
        "temporal run",
        "error",
        "--input source.csv --plan tp/plan.json --output out --seconds 0.0001",
    ),
    "temporal-tampered": ("temporal run", "error", "--input source.csv --plan tp/plan.json --output out"),
    "temporal-occupied": ("temporal run", "error", "--input source.csv --plan tp/plan.json --output taken"),
    "reshape-ok": ("reshape run", "ok", "--input tall.csv --plan rp/plan.json --output out"),
    "reshape-occupied": ("reshape run", "error", "--input tall.csv --plan rp/plan.json --output taken"),
    "merge-ok": ("merge run", "ok", "--plan mp/plan.json --output out"),
    "merge-occupied": ("merge run", "error", "--plan mp/plan.json --output taken"),
    "inspect-raw": ("inspect", "ok", "source.csv --timestamp time"),
    "inspect-raw-ask": ("inspect", "needs_input", "ambiguous.csv"),
    "inspect-raw-changed": ("inspect", "error", "source.csv"),
    "inspect-compose": ("inspect", "ok", "--result c"),
    "inspect-temporal": ("inspect", "ok", "--result t"),
    "inspect-reshape": ("inspect", "ok", "--result r"),
    "inspect-merge": ("inspect", "ok", "--result m"),
    "inspect-result-ask": ("inspect", "needs_input", "--result ca"),
    "inspect-handoff": ("inspect", "ok", "t/data.csv"),
    "inspect-malformed": ("inspect", "error", "--result c"),
    "inspect-result-changed": ("inspect", "error", "--result t"),
    "export-ok": ("export-tsfm", "ok", f"{EXPORT} --output out"),
    "export-ask": (
        "export-tsfm",
        "needs_input",
        EXPORT.replace("source.csv", "ambiguous.csv").replace("y,x", "y") + " --output out",
    ),
    "export-stale": (
        "export-tsfm",
        "needs_input",
        EXPORT.replace("source.csv", "ambiguous.csv").replace("y,x", "y") + " --output taken",
    ),
    "export-error": ("export-tsfm", "error", EXPORT.replace("y,x", "z") + " --output out"),
}
# Cases that change a file, or a write, while the command runs (see _inject).
INJECTED = {
    "compose-changed",
    "temporal-unrecorded",
    "temporal-tampered",
    "inspect-raw-changed",
    "inspect-result-changed",
}
GOLDEN_CASES = {
    "compose-ok",
    "compose-ask",
    "temporal-ok",
    "temporal-timeout",
    "reshape-ok",
    "merge-ok",
    "inspect-raw",
    "inspect-temporal",
    "inspect-malformed",
    "export-ok",
    "export-ask",
}
TRANSPORTS = ("in-process", "subprocess", "compact")
# Keys of today's data that must not reach the activated data, public or unstable (round 8 §8).
REMOVED = {
    "status",
    "summary_schema",
    "truncated",
    "error",
    "errors",
    "unresolved",
    "notices",
    "result_status",
    "partial_evidence",
    "timed_out",
    "column_details",
    "path",
    "data",
    "result",
    "report",
    "files",
    "covariates",
    "consequences",
}


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """One verified result of each kind, and a published composition that still asks; read-only for the cases."""
    root = tmp_path_factory.mktemp("results")
    _write(root)
    for args in (
        f"data compose --input source.csv {COMPOSE} --output c",
        f"data compose --input ambiguous.csv {COMPOSE} --output ca",
        (
            "data temporal plan --input source.csv --timestamp time --features y,x --mode aggregate --frequency 2h "
            "--reducers y=mean,x=sum --output tp"
        ),
        "data temporal run --input source.csv --plan tp/plan.json --output t",
        (
            "data reshape plan --input tall.csv --timestamp time --variable variable --value value --feature a --feature b "
            "--output rp"
        ),
        "data reshape run --input tall.csv --plan rp/plan.json --output r",
        "data merge plan --sources sources.json --join left --entity-meaning Same-devices --output mp",
        "data merge run --plan mp/plan.json --output m",
    ):
        cwd = os.getcwd()
        os.chdir(root)
        try:
            CliRunner().invoke(cli, args.split())
        finally:
            os.chdir(cwd)
    for name in ("c", "ca", "t", "r", "m", "tp", "rp", "mp"):
        assert (root / name).is_dir(), name
    return root


def _write(root):
    for name, text in (("source.csv", SERIES), ("ambiguous.csv", AMBIGUOUS), ("naive.csv", NAIVE), ("tall.csv", TALL)):
        (root / name).write_text(text)
    for name, text in PARTS.items():
        (root / f"{name}.csv").write_text(text)
    (root / "sources.json").write_text(json.dumps(SOURCES))


def _setup(case, saved):
    command, _, options = CASES[case]
    _write(Path.cwd())
    for name in ("c", "ca", "t", "r", "m", "tp", "rp", "mp"):
        if f" {name}/" in f" {options}" or options.endswith(f" {name}"):
            shutil.copytree(saved / name, name)
    if "taken" in options:
        Path("taken").mkdir()
        if case == "export-stale":
            Path("taken/context.csv").write_text("id,time,y\n")  # an earlier export's file, never this run's
    if case == "inspect-malformed":
        # A digest-consistent composition record with a false where its writer records the integer 0.
        record = json.loads(Path("c/result.json").read_text())
        record["sources"][0]["output_start"] = False
        Path("c/result.json").write_text(json.dumps(record))
    return ["data", *command.split(), *options.split(), "--json"]


def _inject(case, monkeypatch):
    """Change a file, or fail a write, while CASE runs; the subprocess transport applies the same change."""
    from ai4ts.cli import result_payloads
    from ai4ts.data_protocols.preparation import ingestion_plans
    from ai4ts.data_protocols.temporal import artifacts

    if case in ("compose-changed", "inspect-raw-changed", "inspect-result-changed"):
        # The table read by the column account grows by a row while it is read.
        target = {"compose-changed": "out/data.csv", "inspect-raw-changed": "source.csv"}.get(case, "t/data.csv")
        reader = "inspect_csv" if case != "inspect-raw-changed" else "_inspect_csv"
        original = getattr(ingestion_plans, reader)

        def changed(path, *args, **kwargs):
            if Path(path).resolve() == Path(target).resolve():
                content = Path(target).read_bytes()
                Path(target).write_bytes(content + content.splitlines(keepends=True)[-1])
            return original(path, *args, **kwargs)

        monkeypatch.setattr(ingestion_plans, reader, changed)
    if case == "temporal-unrecorded":
        # The failure record cannot be written: the run fails with no stage.
        original_write = artifacts.write_json

        def refuse(path, value):
            if Path(path).name == "failure.json":
                raise OSError("injected write failure")
            return original_write(path, value)

        monkeypatch.setattr(artifacts, "write_json", refuse)
    if case == "temporal-tampered":
        # The published record names another plan by the time the command reads it back.
        original_collect = result_payloads.collect_run

        def tamper(value, *args):
            record = json.loads(Path("out/result.json").read_text())
            Path("out/result.json").write_text(json.dumps(dict(record, plan_sha256="0" * 64)))
            return original_collect(value, *args)

        monkeypatch.setattr(result_payloads, "collect_run", tamper)


def _invoke(case, transport, monkeypatch, saved):
    status = CASES[case][1]
    args = _setup(case, saved)
    if transport == "subprocess":
        script = "from ai4ts.cli import cli; "
        if case in INJECTED:
            script += f"from test_result_payloads import _inject, pytest; _inject({case!r}, pytest.MonkeyPatch()); "
        result = subprocess.run(
            [sys.executable, "-c", script + "cli.main()", *args],
            check=False,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(GOLDEN.parent), *sys.path])},
            timeout=300,
        )
        stdout, code = result.stdout, result.returncode
    else:
        if case in INJECTED:
            _inject(case, monkeypatch)
        if transport == "compact":
            monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
        result = CliRunner().invoke(cli, args)
        stdout, code = result.stdout_bytes, result.exit_code
    if transport == "compact":
        assert json.loads(stdout)["complete"] is False and set(json.loads(stdout)["data"]) <= {"stage"}
    response = load_child(stdout)
    assert (code, response["status"]) == (int(status == "error"), status), response
    assert response["payloads"] == 1
    return response


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file(item):
    path = item["path"]
    assert path["base"] in ("cwd", "absolute")
    assert (path["base"] == "absolute") == os.path.isabs(path["path"])
    return Path(path["path"])


def _verify(case, response):
    """Identity first: every presented fact is checked against the files it names (round 8 §11)."""
    command, outcome, _ = CASES[case]
    data = response["data"]
    unstable = data.get("unstable", {})
    assert REMOVED.isdisjoint(data) and REMOVED.isdisjoint(unstable), sorted(REMOVED & {*data, *unstable})
    for item in data.get("artifacts", []):
        path = _file(item)
        assert item["exists"] == path.is_file()
        if item["exists"]:
            assert item["sha256"] == _digest(path) and item["bytes"] == path.stat().st_size
        else:
            assert "sha256" not in item and "bytes" not in item and not item["usable"]
        if item["access"] == "left":
            assert not item["usable"]
        expected = "read" if command == "inspect" else "left" if outcome == "error" else "written"
        assert item["access"] == expected or item["role"] == "record", item
    if reference := data.get("derived_result"):
        root = _file(reference)
        record = json.loads((root / "result.json").read_text())
        assert reference["result_sha256"] == _digest(root / "result.json")
        assert reference["derived_sha256"] == _digest(root / "data.csv") == record["derived_sha256"]
        assert reference.get("source_sha256") == (record["source_sha256"] if "reshape" in record["schema"] else None)
        for key in ("plan_sha256", "split_status"):
            assert data.get(key) == record.get(key)
        assert data.get("output_missing") == record.get("summary", {}).get("output_missing")
        if "composition" in record["schema"]:
            assert [data[key] for key in ("rows", "output_timestamp", "timezone")] == [
                record[key] for key in ("rows", "output_timestamp", "timezone")
            ]
            assert data["sample_id_col"] == record.get("sample_id_col")
        if "columns" in data:
            header = (root / "data.csv").read_text().splitlines()[0].split(",")
            assert [(row["position"], row["column"]) for row in data["columns"]] == list(enumerate(header))
    if case in ("inspect-raw", "inspect-raw-ask"):
        source = CASES[case][2].split()[0]
        lines = Path(source).read_text().splitlines()
        assert data["rows"] == len(lines) - 1
        assert [row["column"] for row in data["columns"]] == lines[0].split(",")
        assert data["missing_cells"] == sum(row["missing_cells"] for row in data["columns"])
        assert data["artifacts"][0]["role"] == "input" and "stage" not in data
    # The stage: only from a verified record of this invocation.
    staged = {
        "compose-ok": "success",
        "compose-ask": "success",
        "temporal-ok": "success",
        "reshape-ok": "success",
        "merge-ok": "success",
        "temporal-timeout": "failed",
        "inspect-compose": "success",
        "inspect-temporal": "success",
        "inspect-reshape": "success",
        "inspect-merge": "success",
        "inspect-result-ask": "success",
        "inspect-handoff": "success",
    }
    assert data.get("stage") == staged.get(case), data
    kinds = {"inspect-compose": "compose", "inspect-result-ask": "compose", "inspect-handoff": "temporal"}
    if command == "inspect" and case in staged:
        assert data["kind"] == kinds.get(case, case.removeprefix("inspect-"))
    reasons = [item.get("reason") for item in response["diagnostics"] if item["severity"] == "error"]
    expected_reasons = {
        "compose-occupied": ["OUTPUT_OCCUPIED"],
        "compose-changed": ["SOURCE_CHANGED"],
        "temporal-timeout": ["WORKER_TIME_LIMIT_EXCEEDED"],
        "temporal-unrecorded": ["WORKER_TIME_LIMIT_EXCEEDED", "ANALYSIS_ARTIFACT_MISSING"],
        "temporal-tampered": ["ANALYSIS_RECORD_INVALID"],
        "temporal-occupied": ["OUTPUT_OCCUPIED"],
        "reshape-occupied": ["OUTPUT_OCCUPIED"],
        "merge-occupied": ["OUTPUT_OCCUPIED"],
        "inspect-raw-changed": ["SOURCE_CHANGED"],
        "inspect-malformed": ["ANALYSIS_RECORD_INVALID"],
        "inspect-result-changed": ["SOURCE_CHANGED"],
        "export-error": ["COLUMN_ROLES_INVALID"],
    }
    assert reasons == expected_reasons.get(case, []), response["diagnostics"]
    if case == "temporal-timeout":
        (timeout,) = response["diagnostics"]
        assert timeout["details"]["limit_seconds"] == 0.0001 and timeout["details"]["seconds"] > 0
        failure = json.loads(Path("out/failure.json").read_text())
        assert failure["status"] == "failed" and failure["timed_out"] is True
        roles = [item["role"] for item in data["artifacts"]]
        assert roles == ["worker_log", "worker_log", "supervisor", "failure"]
    if case == "temporal-unrecorded":
        assert not Path("out/failure.json").exists()
        (failure,) = [item for item in data["artifacts"] if item["role"] == "failure"]
        assert failure["exists"] is False
    if case == "temporal-tampered":
        assert response["diagnostics"][0]["details"] == {
            "path": "result.json",
            "field": "plan_sha256",
            "check": "binding",
        }
        assert {item["access"] for item in data["artifacts"]} == {"left"}
    if case == "inspect-malformed":
        assert response["diagnostics"][0]["details"]["field"] == "result.sources[0].output_start" and data == {}
    if case in ("compose-timezone", "export-ask", "export-stale"):
        # A question before anything is published: no facts, and no earlier output's files.
        assert set(data) <= {"unstable"} and "artifacts" not in data.get("unstable", {}) and response["questions"]
    if case in ("export-ask", "export-stale"):
        assert data == {}  # an export's question carries no fields at all
    if case in ("compose-occupied", "temporal-occupied", "reshape-occupied", "merge-occupied", "export-error"):
        assert data == {}
    if case == "compose-changed":
        assert {item["access"] for item in data["artifacts"]} == {"left"} and not response["questions"]
    if case in ("compose-ask", "inspect-raw-ask", "inspect-result-ask"):
        assert [q["reason"] for q in response["questions"]] == ["VALUE_READING_UNDECLARED"]
    if case == "inspect-handoff":
        assert data["derived_result"]["path"]["base"] == "absolute"
        assert any("Resolved --result" in d["message"] for d in response["diagnostics"] if d["severity"] == "info")
    if case in {"temporal-ok", "reshape-ok", "merge-ok"}:
        (step,) = response["next_steps"]
        assert step["argv"] == ["ai4ts-cli", "data", "inspect", "--result", "out", "--json"]
        assert step["requires_approval"] is False and command.split()[0] in step["why"]
    else:
        assert not response["next_steps"]
    if case == "export-ok":
        manifest = json.loads(Path("out/manifest.json").read_text())
        assert [item["part"] for item in data["artifacts"][:2]] == ["context", "future"]
        for key in (
            "sample_id_col",
            "timestamp_col",
            "feature_columns",
            "target_features",
            "n_pred_steps",
            "frequency",
        ):
            assert data[key] == manifest[key]
        assert data["covariate_roles"] == [dict(column=k, **v) for k, v in manifest["covariates"].items()]
        assert data["generated_entity_id"] == "0" and data["generated_future_rows"] == 1


def _normalize(response):
    """Mask the values the producer's code, its environment or the clock fix, after _verify checked them."""
    response = json.loads(json.dumps(response).replace(os.getcwd(), "<cwd>"))
    data = response["data"]
    for item in data.get("artifacts", []):
        # The record holds the producer's code digest and timings; the report and logs name the environment.
        recorded = item["role"] in ("result", "supervisor", "failure", "worker_log") or item["path"]["path"].endswith(
            ".md"
        )
        if recorded and "sha256" in item:
            item.update(sha256="<verified>", bytes="<verified>")
    for key in ("derived_result",):
        if key in data:
            data[key]["result_sha256"] = "<verified>"
    if "plan_sha256" in data:
        data["plan_sha256"] = "<verified>"
    for key in ("producer", "worker_seconds", "semantic_version"):
        if key in data.get("unstable", {}):
            data["unstable"][key] = "<environment>"
    for item in response["diagnostics"]:
        if "seconds" in item.get("details", {}):
            item["details"]["seconds"] = "<elapsed>"
    return response


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_result_payload(tmp_path, monkeypatch, saved, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    with witness(case, transport):
        response = _invoke(case, transport, monkeypatch, saved)
    _verify(case, response)
    if case in GOLDEN_CASES:
        from golden_index import assert_golden

        assert_golden((GOLDEN / f"result-{case}.json"), _normalize(response))


@pytest.mark.parametrize(
    "command",
    [["compose"], ["temporal", "run"], ["reshape", "run"], ["merge", "run"], ["inspect"], ["export-tsfm"]],
)
@pytest.mark.parametrize("option", ["--help", "--unknown-option"])
def test_controls(command, option):
    result = CliRunner().invoke(cli, ["data", *command, option, "--json"])
    assert result.exit_code == (0 if option == "--help" else 2)
    assert "payloads" not in load_child(result.stdout)


def test_records_and_human_output_are_unchanged(tmp_path, monkeypatch, saved):
    """The machine path writes the same result records as the human one; only the presentation differs."""
    monkeypatch.chdir(tmp_path)
    _write(tmp_path)
    for args in (f"data compose --input source.csv {COMPOSE} --output", "data inspect source.csv --timestamp time"):
        human = CliRunner().invoke(cli, [*args.split(), *(["human"] if args.endswith("--output") else [])])
        machine = CliRunner().invoke(
            cli, [*args.split(), *(["machine"] if args.endswith("--output") else []), "--json"]
        )
        assert human.exit_code == machine.exit_code == 0
    assert _digest("human/result.json") == _digest("machine/result.json")
    assert _digest("human/data.csv") == _digest("machine/data.csv")


# Review fixes: reads bound to the bytes they report, leftovers on every failure, malformed saved inputs typed.


def _review(tmp_path, monkeypatch, saved, args, names=(), prepare=None):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path)
    for name in names:
        shutil.copytree(saved / name, name)
    if prepare:
        prepare()
    return load_child(CliRunner().invoke(cli, ["data", *args.split(), "--json"]).stdout_bytes)


def _reseal(root, name, change):
    """Rewrite ROOT/NAME through CHANGE and record its new digest in ROOT/result.json."""
    file = Path(root, name)
    file.write_text(json.dumps(change(json.loads(file.read_text()))))
    record = json.loads(Path(root, "result.json").read_text())
    record["files"][name] = _digest(file)
    Path(root, "result.json").write_text(json.dumps(record))


def _refused(doc, reason):
    assert doc["status"] == "error" and "stage" not in doc["data"], doc
    assert reason in [item.get("reason") for item in doc["diagnostics"]], doc["diagnostics"]


def test_compose_record_removed_during_read_back(tmp_path, monkeypatch, saved):
    from ai4ts.data_protocols.preparation import ingestion_plans

    original = ingestion_plans.inspect_csv

    def remove(path, *args, **kwargs):
        if Path(path).resolve() == (tmp_path / "out" / "data.csv").resolve():
            (tmp_path / "out" / "result.json").unlink()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(ingestion_plans, "inspect_csv", remove)
    doc = _review(tmp_path, monkeypatch, saved, f"compose --input source.csv {COMPOSE} --output out")
    _refused(doc, "SOURCE_CHANGED")
    assert not any(item["role"] == "result" for item in doc["data"].get("artifacts", []))


def test_merge_record_replaced_after_verification(tmp_path, monkeypatch, saved):
    from ai4ts.cli import data_cmd

    original = data_cmd._verify_result

    def forge(result, seconds):
        value = original(result, seconds)
        record = json.loads(Path("m/result.json").read_text())
        Path("m/result.json").write_text(json.dumps(dict(record, plan_sha256="a" * 64)))
        return value

    monkeypatch.setattr(data_cmd, "_verify_result", forge)
    _refused(_review(tmp_path, monkeypatch, saved, "inspect --result m", ["m"]), "SOURCE_CHANGED")


def test_compose_failure_after_creating_the_output_reports_leftovers(tmp_path, monkeypatch, saved):
    original = Path.rename

    def refuse(self, target):
        if Path(target).name == "result.json":
            raise OSError("injected rename failure")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", refuse)
    doc = _review(tmp_path, monkeypatch, saved, f"compose --input source.csv {COMPOSE} --output out")
    assert doc["status"] == "error" and "stage" not in doc["data"]
    left = [(item["role"], item["access"], item["usable"], item["path"]["path"]) for item in doc["data"]["artifacts"]]
    assert left == [("incomplete_result", "left", False, str(Path("out/data.csv")))]


def test_record_of_a_refused_inspection_is_not_usable(tmp_path, monkeypatch, saved):
    def malform():
        record = json.loads(Path("c/result.json").read_text())
        record["sources"][0]["output_start"] = False
        Path("c/result.json").write_text(json.dumps(record))

    doc = _review(tmp_path, monkeypatch, saved, "inspect --result c --record-output rec.json", ["c"], malform)
    assert doc["status"] == "error"
    assert all(not item["usable"] for item in doc["data"].get("artifacts", []) if item["role"] == "record")


@pytest.mark.parametrize("case", ["timezone", "readings", "disposition", "execution"])
def test_malformed_saved_inputs_are_typed_refusals(tmp_path, monkeypatch, saved, case):
    name, change = {
        "timezone": (
            "c",
            lambda: Path("c/result.json").write_text(
                json.dumps({k: v for k, v in json.loads(Path("c/result.json").read_text()).items() if k != "timezone"})
            ),
        ),
        "readings": (
            "c",
            lambda: Path("c/result.json").write_text(
                json.dumps(dict(json.loads(Path("c/result.json").read_text()), value_readings=["bad"]))
            ),
        ),
        "disposition": ("r", lambda: _reseal("r", "row-disposition.json", lambda value: [])),
        "execution": (
            "t",
            lambda: _reseal("t", "execution.json", lambda value: dict(value, temporal_runs=True, model_fit=False)),
        ),
    }[case]
    _refused(
        _review(tmp_path, monkeypatch, saved, f"inspect --result {name}", [name], change), "ANALYSIS_RECORD_INVALID"
    )


@pytest.mark.parametrize("change", [None, "late", "rehashed"])
def test_result_continuation_uses_the_verified_output_only(tmp_path, monkeypatch, saved, change):
    from ai4ts.cli import result_payloads

    monkeypatch.chdir(tmp_path)
    args = _setup("temporal-ok", saved)
    output = "--sensor 'load' = 2"
    args[args.index("out")] = output
    collect = result_payloads.collect_run

    def collect_with_legacy_hint(value, *rest):
        value["next_steps"] = ["ai4ts-cli data inspect --result stale --json"]
        if change == "rehashed":
            path = Path(output) / "result.json"
            record = json.loads(path.read_bytes())
            source = Path(output) / "source.csv"
            source.write_text("changed")
            record["source_sha256"] = record["files"]["source.csv"] = _digest(source)
            path.write_text(json.dumps(record))
        received = collect(value, *rest)
        if change == "late":
            (Path(output) / "data.csv").write_text("changed")
        return received

    monkeypatch.setattr(result_payloads, "collect_run", collect_with_legacy_hint)
    result = CliRunner().invoke(cli, args)
    response = load_child(result.stdout)
    assert "stale" not in result.stdout
    if change:
        assert result.exit_code == 1 and not response["next_steps"]
        reason = "SOURCE_CHANGED" if change == "late" else "ANALYSIS_RECORD_INVALID"
        assert response["diagnostics"][0]["reason"] == reason
        return
    (step,) = response["next_steps"]
    assert step["argv"] == ["ai4ts-cli", "data", "inspect", f"--result={output}", "--json"]
    assert step["requires_approval"] is False
    follow = CliRunner().invoke(cli, step["argv"][1:])
    assert follow.exit_code == 0 and not load_child(follow.stdout)["next_steps"]


@pytest.mark.parametrize("case", ["temporal-ok", "reshape-ok"])
@pytest.mark.parametrize("split_kind", ["file", "directory", "dangling-link"])
def test_unsplit_result_continuation_rejects_late_split(tmp_path, monkeypatch, saved, case, split_kind):
    from ai4ts.cli import result_payloads

    monkeypatch.chdir(tmp_path)
    args = _setup(case, saved)
    collect = result_payloads.collect_run

    def add_unbound_split(value, *rest):
        received = collect(value, *rest)
        assert received["status"] == "success"
        assert result_payloads.run_still_bound(kind=case.split("-")[0])
        split = Path("out/split.json")
        if split_kind == "file":
            split.write_text("{}")
        elif split_kind == "directory":
            split.mkdir()
        else:
            split.symlink_to("missing.json")
        return received

    monkeypatch.setattr(result_payloads, "collect_run", add_unbound_split)
    result = CliRunner().invoke(cli, args)
    response = load_child(result.stdout)
    assert result.exit_code == 1 and response["status"] == "error"
    assert not response["next_steps"] and not response["questions"]
    assert response["diagnostics"][0]["reason"] == "SOURCE_CHANGED"
