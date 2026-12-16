"""Exercise real data plan producers and compare their verified full responses."""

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
from ai4ts.tsa_cli_core import load_child

GOLDEN = Path(__file__).with_name("golden")
SERIES = "time,y,x\n" + "".join(f"2024-01-{1 + h // 24:02}T{h % 24:02}:00:00Z,{h % 7},{h % 3}\n" for h in range(48))
TALL = "time,variable,value\n" + "".join(
    f"2024-01-01T{h:02}:00:00Z,{name},{h if name == 'a' else 2 * h}\n" for h in range(6) for name in "ab"
)
A_CSV = "id,time,x\n001,2024-01-01T00:00:00Z,0\n001,2024-01-01T00:02:00Z,\nNA,2024-01-01T00:00:00Z,2\n"
B_CSV = "device,clock,y\n001,2024-01-01T08:00:00+08:00,3\n001,2024-01-01T00:01:00.000001Z,\nNA,2024-01-01T00:00:00Z,4\n"
SOURCES = {
    "sources": [
        {
            "source_id": "a",
            "path": "a.csv",
            "roles": {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["x"], "label_col": None},
            "retain_columns": [],
            "drop_columns": [],
        },
        {
            "source_id": "b",
            "path": "b.csv",
            "roles": {"sample_id_col": "device", "timestamp_col": "clock", "feature_cols": ["y"], "label_col": None},
            "retain_columns": [],
            "drop_columns": [],
        },
    ]
}
READY = (
    "--input source.csv --task forecasting --timestamp time --features y,x --split_policy chronological "
    "--window_size 2 --n_pred_steps 1 --target_features y"
)
GRID = (
    "--time-basis regular_grid --frequency 2h --grid-mode aggregate --reducers y=mean,x=mean --timezone UTC "
    "--time-confirmation Two-hour-means"
)
TEMPORAL = "--input source.csv --timestamp time --features y,x"
RESHAPE = "--input source.csv --timestamp time --variable variable --value value"
MERGE = "--sources sources.json --join left --entity-meaning Same-devices"
# Sources that change between the written plan and the read of its columns.
CHANGED = {
    "temporal-changed",
    "temporal-restored",
    "temporal-deleted",
    "reshape-changed",
    "reshape-restored",
    "merge-changed",
    "merge-restored-a",
    "merge-restored-b",
    "merge-headerless",
}
CASES = {
    "plan-ready": ("plan", "ok", SERIES, READY + " --output out"),
    "plan-ask": ("plan", "needs_input", SERIES, "--input source.csv --task forecasting --output out"),
    "plan-blocked": ("plan", "error", SERIES, READY.replace("--window_size 2", "--window_size 20") + " --output out"),
    "plan-preparation": ("plan", "error", SERIES, f"{READY} {GRID} --output out"),
    "plan-preparation-manual": (
        "plan",
        "error",
        SERIES.replace("time,y,x", 'time,y,"maintenance,code"'),
        "--input source.csv --task imputation --timestamp time --features y --time-selection choice.json --output out",
    ),
    "plan-selection-error": ("plan", "error", SERIES, READY + " --time-selection bad.json --output out"),
    "temporal-ready": ("temporal", "ok", SERIES, TEMPORAL + " --mode aggregate --frequency 2h --reducers y=mean,x=sum"),
    "temporal-ask": ("temporal", "needs_input", SERIES, TEMPORAL + " --mode aggregate --frequency 2h"),
    "temporal-blocked": ("temporal", "error", SERIES, TEMPORAL + " --mode regularize --frequency 45min"),
    "temporal-changed": ("temporal", "error", SERIES, TEMPORAL + " --mode normalize"),
    "temporal-restored": ("temporal", "error", SERIES, TEMPORAL + " --mode normalize"),
    "temporal-deleted": ("temporal", "error", SERIES, TEMPORAL + " --mode normalize"),
    "reshape-ready": ("reshape", "ok", TALL, RESHAPE + " --feature a --feature b"),
    "reshape-ask": ("reshape", "needs_input", TALL, RESHAPE),
    "reshape-blocked": ("reshape", "error", TALL, RESHAPE + " --feature a --feature zz"),
    "reshape-changed": ("reshape", "error", TALL, RESHAPE + " --feature a --feature b"),
    "reshape-restored": ("reshape", "error", TALL, RESHAPE + " --feature a --feature b"),
    "merge-ready": ("merge", "ok", None, MERGE),
    "merge-ask": ("merge", "needs_input", None, "--sources sources.json"),
    "merge-refusal": ("merge", "error", None, "--sources bad.json --join left"),
    "merge-changed": ("merge", "error", None, MERGE),
    "merge-restored-a": ("merge", "error", None, MERGE),
    "merge-restored-b": ("merge", "error", None, MERGE),
    "merge-headerless": ("merge", "error", None, MERGE),
    "summary-ready": ("plan-summary", "ok", SERIES, "--plan saved/plan.json"),
    "summary-ask": ("plan-summary", "ok", SERIES, "--plan saved/plan.json"),
    "summary-blocked": ("plan-summary", "ok", SERIES, "--plan saved/plan.json"),
    "summary-preparation": ("plan-summary", "ok", SERIES, "--plan saved/plan.json"),
    "summary-changed": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
    "summary-binding": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
    "summary-bad-status": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
    "summary-null-status": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
    "summary-null-account": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
    "summary-short-account": ("plan-summary", "error", SERIES, "--plan saved/plan.json"),
}
# The data plan each summary case observes.
SAVED = {
    "summary-ready": READY,
    "summary-ask": "--input source.csv --task forecasting",
    "summary-blocked": READY.replace("--window_size 2", "--window_size 20"),
    "summary-preparation": f"{READY} {GRID}",
    "summary-changed": READY,
    "summary-binding": READY,
    "summary-bad-status": READY,
    "summary-null-status": READY,
    "summary-null-account": READY,
    "summary-short-account": READY,
}
GOLDEN_CASES = {
    "plan-ready",
    "plan-ask",
    "plan-blocked",
    "plan-preparation",
    "temporal-ready",
    "temporal-ask",
    "temporal-blocked",
    "reshape-ready",
    "merge-ready",
    "merge-ask",
    "summary-ask",
    "summary-preparation",
    "summary-changed",
}
TRANSPORTS = ("in-process", "subprocess", "compact")
OPERATIONS = ("temporal plan", "reshape plan", "merge plan")


def _change_source(case, monkeypatch):
    """Change a planned source while its columns are read, after the plan is written, as CASE names.

    `-changed` appends a row for good, `-restored` appends one and restores the bytes after the read, `-deleted`
    removes the file and `-headerless` leaves only its header. A merge changes b.csv, or a.csv for `-a`."""
    from ai4ts.data_protocols.preparation import ingestion_plans

    original = ingestion_plans.inspect_csv
    target = Path("a.csv" if case.endswith("-a") else "b.csv" if case.startswith("merge") else "source.csv")

    def changed(path, *args, **kwargs):
        if not Path("out/plan.json").is_file() or Path(path).name != target.name:
            return original(path, *args, **kwargs)
        before = target.read_bytes()
        if "deleted" in case:
            target.unlink()
        elif "headerless" in case:
            target.write_bytes(before.splitlines(keepends=True)[0])
        else:
            target.write_bytes(before + before.splitlines(keepends=True)[-1])
        try:
            return original(path, *args, **kwargs)
        finally:
            if "restored" in case:
                target.write_bytes(before)

    monkeypatch.setattr(ingestion_plans, "inspect_csv", changed)


def _setup(case):
    command, _, csv, options = CASES[case]
    if csv is not None:
        Path("source.csv").write_text(csv)
    Path("a.csv").write_text(A_CSV)
    Path("b.csv").write_text(B_CSV)
    Path("sources.json").write_text(json.dumps(SOURCES))
    Path("bad.json").write_text(json.dumps({"sources": [], "extra": 1}))
    if case == "plan-preparation-manual":
        Path("choice.json").write_text(
            json.dumps(
                {
                    "kind": "regular_grid",
                    "reason": "Confirmed two-hour averages",
                    "impact_acknowledged": True,
                    "grid": {
                        "frequency": "2h",
                        "mode": "aggregate",
                        "reducers": {"y": "mean"},
                        "drop_columns": ["maintenance,code"],
                    },
                }
            )
        )
    if case in SAVED:
        saved = CliRunner().invoke(cli, ["data", "plan", *SAVED[case].split(), "--output", "saved"])
        assert Path("saved/plan.json").is_file(), saved.output
        if case == "summary-changed":
            plan = json.loads(Path("saved/plan.json").read_text())
            Path("saved/plan.json").write_text(json.dumps(dict(plan, status="blocked")))
        if case == "summary-binding":
            account = json.loads(Path("saved/column-account.json").read_text())
            Path("saved/column-account.json").write_text(json.dumps(dict(account, plan_sha256="0" * 64)))
        if case in ("summary-bad-status", "summary-null-status"):
            # A digest-consistent plan whose status is not a plan state.
            from ai4ts.data_protocols.contracts.fingerprints import content_sha256

            plan = json.loads(Path("saved/plan.json").read_text())
            plan["status"] = "failed" if case == "summary-bad-status" else None
            content = {key: item for key, item in plan.items() if key not in ("sha256", "execution_identity")}
            Path("saved/plan.json").write_text(json.dumps(dict(plan, sha256=content_sha256(content))))
        if case in ("summary-null-account", "summary-short-account"):
            account = json.loads(Path("saved/column-account.json").read_text())
            account["column_account"] = None if case == "summary-null-account" else {"header": ["time"]}
            Path("saved/column-account.json").write_text(json.dumps(account))
    group = ["data", command] if command in ("plan", "plan-summary") else ["data", command, "plan"]
    if command in ("temporal", "reshape", "merge"):
        options += " --output out"
    return [*group, *options.split(), "--json"]


def _invoke(case, transport, monkeypatch):
    status = CASES[case][1]
    args = _setup(case)
    if transport == "subprocess":
        script = "from ai4ts.cli import cli; "
        if case in CHANGED:
            script += f"from test_plan_payloads import _change_source, pytest; _change_source({case!r}, pytest.MonkeyPatch()); "
        result = subprocess.run(
            [sys.executable, "-c", script + "cli.main()", *args],
            check=False,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(GOLDEN.parent), *sys.path])},
            timeout=120,
        )
        stdout, code = result.stdout, result.returncode
    else:
        if case in CHANGED:
            _change_source(case, monkeypatch)
        if transport == "compact":
            monkeypatch.setattr(agent_contract, "MAX_STDOUT_BYTES", 128)
        result = CliRunner().invoke(cli, args)
        stdout, code = result.stdout_bytes, result.exit_code
    if transport == "compact":
        assert json.loads(stdout)["complete"] is False and json.loads(stdout)["data"] == {}
    response = load_child(stdout)
    assert (code, response["status"]) == (int(status == "error"), status), response
    assert response["payloads"] == 1
    return response


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify(case, response):
    command = response["command"]
    data = response["data"]
    removed = {"status", "summary_schema", "truncated", "error", "errors", "unresolved", "notices"}
    assert removed.isdisjoint(data) and removed.isdisjoint(data.get("unstable", {}))
    assert not isinstance(data.get("plan"), str) and not isinstance(data.get("preview"), str)
    if command != "data plan-summary":
        assert "recorded" not in data and "recorded" not in data.get("unstable", {})
    plans = [item for item in data.get("artifacts", []) if item["role"] == "plan"]
    for item in data.get("artifacts", []):
        # Identity first: each listed file is the file at its presented path (round 8 §11).
        assert item["path"]["base"] == "cwd" and item["exists"]
        assert item["sha256"] == _digest(item["path"]["path"])
        assert item["bytes"] == Path(item["path"]["path"]).stat().st_size
        assert item["access"] == ("read" if command == "data plan-summary" else "written")
    if plans:
        saved = json.loads(Path(plans[0]["path"]["path"]).read_text())
        # The stage is the saved plan's own status, never the presentation status.
        if case != "summary-changed":
            assert data["stage"] == saved["status"]
        assert all(
            item["usable"] == (saved["status"] != "blocked") for item in data["artifacts"] if item["role"] != "evidence"
        )
    elif case not in ("summary-binding", "summary-null-account", "summary-short-account"):
        assert "stage" not in data
    if "columns" in data:
        if command == "data merge plan":
            expected = [("a", i, c) for i, c in enumerate(A_CSV.split("\n")[0].split(","))]
            expected += [("b", i, c) for i, c in enumerate(B_CSV.split("\n")[0].split(","))]
            assert [(row["source"], row["position"], row["column"]) for row in data["columns"]] == expected
        else:
            header = CASES[case][2].splitlines()[0].split(",")
            assert [(row["position"], row["column"]) for row in data["columns"]] == list(enumerate(header))
    if case in CHANGED:
        assert set(data) == {"stage", "artifacts"} and not response["questions"]
        assert response["diagnostics"][0]["reason"] == "SOURCE_CHANGED"
    if case == "merge-ready":
        impact = data["impact"]
        assert [item["source"] for item in impact["sources"]] == ["a", "b"]
        assert [item["column"] for item in impact["features"]] == ["x", "y"]
        assert impact["sources"][1]["excluded_rows"] == [1]
    if case in ("plan-ready", "summary-ready"):
        assert data["windows"] and data["parameters"]["window_size"] == 2
    if case == "plan-ready":
        (step,) = response["next_steps"]
        assert step["argv"] == [
            "ai4ts-cli",
            "data",
            "plan-summary",
            "--plan",
            str(Path("out/plan.json").absolute()),
            "--json",
        ]
        assert step["requires_approval"] is False and step["why"]
    else:
        assert not response["next_steps"]
    if case == "plan-preparation-manual":
        (entry,) = response["diagnostics"]
        assert entry["reason"] == "TIME_GRID_PREPARATION_REQUIRED" and entry["requires_approval"] is True
        assert "fix_commands" not in entry and not response["questions"]
        assert data["stage"] == "needs_preparation"
    if case == "plan-preparation":
        (step,) = response["diagnostics"][0]["fix_commands"]
        assert response["diagnostics"][0]["reason"] == "TIME_GRID_PREPARATION_REQUIRED"
        assert step["argv"][1:4] == ["data", "temporal", "plan"]
        assert set(data) == {"stage", "artifacts"}
    if command == "data plan-summary" and response["status"] == "ok":
        recorded = data.get("recorded", {})
        if case == "summary-ask":
            assert [item["reason"] for item in recorded["questions"]] == [q["reason"] for q in saved["questions"]]
            assert all(
                json.loads(choice["value_json"]) for q in recorded["questions"] for choice in q.get("choices", [])
            )
        if case == "summary-blocked":
            assert [item["reason"] for item in recorded["diagnostics"]] == [d["reason"] for d in saved["diagnostics"]]
        if case == "summary-preparation":
            assert recorded["preparation"]["operation"] == "temporal"
            assert json.loads(recorded["preparation"]["parameters_json"])["grid"]["frequency"] == "2h"
        assert "next_step" not in data.get("unstable", {})
    if case == "summary-changed":
        assert response["diagnostics"][0]["reason"] == "PLAN_CHANGED" and data == {}
    if case == "summary-binding":
        assert response["diagnostics"][0]["reason"] == "RESULT_BINDING_MISMATCH"
        assert data["stage"] == "ready"
    if case in ("summary-bad-status", "summary-null-status"):
        assert response["diagnostics"][0]["reason"] == "ANALYSIS_RECORD_INVALID" and data == {}
        assert response["diagnostics"][0]["details"]["field"] == "status"
    if case in ("summary-null-account", "summary-short-account"):
        # The plan verified, its column record did not: an error that keeps the saved stage.
        assert response["diagnostics"][0]["reason"] == "ANALYSIS_RECORD_INVALID" and data == {"stage": "ready"}


def _normalize(response):
    """Mask the values a producer's code or environment fixes, after _verify checked their identity."""
    text = json.dumps(response).replace(os.getcwd(), "<cwd>")
    response = json.loads(text)
    data = response["data"]
    if response["command"].removeprefix("data ") in OPERATIONS:
        # The plan records the producer's code digest, so its file identity changes with any code change.
        for item in data.get("artifacts", []):
            if item["role"] == "plan":
                item.update(sha256="<verified>", bytes="<verified>")
        if "producer" in data.get("unstable", {}):
            data["unstable"]["producer"] = "<environment>"
    return response


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("case", CASES)
def test_plan_payload(tmp_path, monkeypatch, case, transport):
    from tsa_cli_matrix import witness

    monkeypatch.chdir(tmp_path)
    with witness(case, transport):
        response = _invoke(case, transport, monkeypatch)
    _verify(case, response)
    if case in GOLDEN_CASES:
        from golden_index import assert_golden

        assert_golden((GOLDEN / f"{case}.json"), _normalize(response))


@pytest.mark.parametrize(
    "command", [["plan"], ["temporal", "plan"], ["reshape", "plan"], ["merge", "plan"], ["plan-summary"]]
)
@pytest.mark.parametrize("option", ["--help", "--unknown-option"])
def test_controls(command, option):
    result = CliRunner().invoke(cli, ["data", *command, option, "--json"])
    assert result.exit_code == (0 if option == "--help" else 2)
    assert "payloads" not in load_child(result.stdout)


def test_stage_is_the_saved_status(tmp_path, monkeypatch):
    """A column question makes the outcome needs_input; the stage stays the saved plan's own status (round 8 §5).

    The planner and the column account share one reader, so real inputs agree; the question of another source is
    injected into the account of a ready plan."""
    from ai4ts.cli import source_account
    from ai4ts.data_protocols.preparation.ingestion_plans import inspect_csv

    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    # Thousands separators: the account asks how to read them.
    Path("other.csv").write_text("time,y,x\n" + "".join(f'2024-01-01T{h:02}:00:00Z,"{h},000",{h}\n' for h in range(6)))
    asking = inspect_csv("other.csv", _roles={"timestamp_col": "time", "feature_cols": ["y", "x"]})["column_account"]
    assert asking["questions"] and asking["decisions"]
    original = source_account.describe
    monkeypatch.setattr(
        source_account,
        "describe",
        lambda value, account: original(
            value, dict(account, questions=asking["questions"], decisions=asking["decisions"])
        ),
    )
    args = ["data", "temporal", "plan", *(TEMPORAL + " --mode normalize --output out --json").split()]
    response = load_child(CliRunner().invoke(cli, args).stdout)
    assert json.loads(Path("out/plan.json").read_text())["status"] == "ready"
    assert response["status"] == "needs_input" and response["data"]["stage"] == "ready", response


def test_parent_segments(tmp_path, monkeypatch):
    target = tmp_path / "target"
    (target / "child").mkdir(parents=True)
    (tmp_path / "link").symlink_to(target, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    args = ["data", "plan", *READY.split(), "--output", "link/child/../out", "--json"]
    response = load_child(CliRunner().invoke(cli, args).stdout)
    for item in response["data"]["artifacts"]:
        name = Path(item["path"]["path"]).name
        assert item["path"] == {"base": "absolute", "path": os.path.abspath(f"link/out/{name}")}
        assert (target / "out" / name).is_file()


BOTH = "id,time,x,y\n001,2024-01-01T00:00:00Z,0,1\n001,2024-01-01T01:00:00Z,1,2\nNA,2024-01-01T00:00:00Z,2,3\n"


def _entry(source_id, path, feature, dropped):
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": [feature], "label_col": None}
    return {"source_id": source_id, "path": path, "roles": roles, "retain_columns": [], "drop_columns": [dropped]}


def _reads(monkeypatch, plan):
    """Patch the column reader: PLAN maps a read's number (from 1) to 'restored' or 'denied'."""
    from ai4ts.data_protocols.preparation import ingestion_plans

    original, count = ingestion_plans.inspect_csv, []

    def read(path, *args, **kwargs):
        if not Path("out/plan.json").is_file():
            return original(path, *args, **kwargs)
        count.append(path)
        action, file = plan.get(len(count)), Path(path)
        if action == "denied":
            raise PermissionError(f"Cannot read {path}")
        before = file.read_bytes()
        if action == "restored":
            file.write_bytes(before + before.splitlines(keepends=True)[-1])
        try:
            return original(path, *args, **kwargs)
        finally:
            file.write_bytes(before)

    monkeypatch.setattr(ingestion_plans, "inspect_csv", read)


def _merge(sources):
    Path("sources.json").write_text(json.dumps({"sources": sources}))
    return load_child(
        CliRunner().invoke(cli, ["data", "merge", "plan", *MERGE.split(), "--output", "out", "--json"]).stdout
    )


@pytest.mark.parametrize("plan", [{}, {1: "restored"}])
def test_two_entries_read_one_file(tmp_path, monkeypatch, plan):
    """Each entry's read is bound to its own planned digest, even when both entries read the same file."""
    monkeypatch.chdir(tmp_path)
    Path("both.csv").write_text(BOTH)
    _reads(monkeypatch, plan)
    response = _merge([_entry("a", "both.csv", "x", "y"), _entry("b", "both.csv", "y", "x")])
    if not plan:
        assert response["status"] == "ok" and response["data"]["stage"] == "ready", response
        assert [row["source"] for row in response["data"]["columns"]] == ["a"] * 4 + ["b"] * 4
        return
    # The first read saw other bytes; the second read of the restored file cannot redeem it.
    assert response["status"] == "error" and response["diagnostics"][0]["reason"] == "SOURCE_CHANGED"
    assert set(response["data"]) == {"stage", "artifacts"} and response["data"]["stage"] == "ready"


@pytest.mark.parametrize("mismatch", [True, False])
def test_a_failed_read_after_a_mismatch(tmp_path, monkeypatch, mismatch):
    """A failing later read cannot hide an observed mismatch; without one, the failure is reported as before."""
    monkeypatch.chdir(tmp_path)
    Path("a.csv").write_text(A_CSV)
    Path("b.csv").write_text(B_CSV)
    _reads(monkeypatch, {1: "restored", 2: "denied"} if mismatch else {2: "denied"})
    response = _merge(SOURCES["sources"])
    assert response["status"] == "error" and response["data"]["stage"] == "ready"
    reasons = [item.get("reason") for item in response["diagnostics"]]
    if mismatch:
        assert reasons == ["SOURCE_CHANGED"] and set(response["data"]) == {"stage", "artifacts"}
        assert {item["role"] for item in response["data"]["artifacts"]} == {"plan", "preview"}
    else:
        assert "SOURCE_CHANGED" not in reasons


ACCOUNT_DEFECTS = {
    "empty-header": lambda a: a.update(header=[]),
    "short-header": lambda a: a.update(header=a["header"][:-1]),
    "header-object": lambda a: a.update(header={name: True for name in a["header"]}),
    "reversed-header": lambda a: a.update(header=a["header"][::-1]),
    "extra-column": lambda a: a["columns"].update(unknown=next(iter(a["columns"].values()))),
    "no-evidence": lambda a: next(iter(a["columns"].values())).pop("evidence"),
    "candidate-string": lambda a: a.update(timestamp_candidates="time"),
    "no-value-rules": lambda a: a.pop("value_rules"),
    "row-shape": lambda a: a.update(sample_rows=[{"bad": "shape"}]),
}


@pytest.mark.parametrize("defect", ACCOUNT_DEFECTS)
def test_malformed_saved_account(tmp_path, monkeypatch, defect):
    """A verified plan with a malformed column record is an error that keeps the plan's stage and shows no columns."""
    monkeypatch.chdir(tmp_path)
    Path("source.csv").write_text(SERIES)
    assert CliRunner().invoke(cli, ["data", "plan", *READY.split(), "--output", "saved"]).exit_code == 0
    record = json.loads(Path("saved/column-account.json").read_text())
    ACCOUNT_DEFECTS[defect](record["column_account"])
    Path("saved/column-account.json").write_text(json.dumps(record))
    response = load_child(
        CliRunner().invoke(cli, ["data", "plan-summary", "--plan", "saved/plan.json", "--json"]).stdout
    )
    assert response["status"] == "error" and response["diagnostics"][0]["reason"] == "ANALYSIS_RECORD_INVALID"
    assert response["data"] == {"stage": "ready"}
