"""CLI coverage for derived inputs, JSON flags, and saved time selections."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from shlex import quote

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.ingestion import content_sha256, validate_ingestion_plan
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.tsa_cli_core import load_child


def run_json(*args, code=0):
    reply = CliRunner().invoke(cli, list(map(str, args)))
    assert reply.exit_code == code, reply.output
    response = json.loads(reply.stdout)
    if "--json" in args:
        assert response["schema"] == "tsa-cli/1"
        return load_child(reply.stdout)["data"]
    return response


def machine_error(*args, code):
    """The refusal of a machine response: its diagnostics' messages and fixes."""
    reply = CliRunner().invoke(cli, list(map(str, args)))
    assert reply.exit_code == code, reply.output
    return " ".join(f"{item['message']} {item.get('fix', '')}" for item in load_child(reply.stdout)["diagnostics"])


def plan_file(data):
    """The saved plan: an artifact of an active command (round 8 §6.1), else the legacy path field."""
    if isinstance(data.get("artifacts"), list):
        return next(item["path"]["path"] for item in data["artifacts"] if item["role"] == "plan")
    return data["plan"]


@pytest.fixture
def composition(tmp_path):
    path = tmp_path / "observed.csv"
    path.write_text("year,month,day,hour,station,x\n" + "".join(f"2024,2,1,{i},a,{i}\n" for i in range(24)))
    root = tmp_path / "composed clock"
    run_json(
        "data",
        "compose",
        "--input",
        path,
        "--date-parts",
        "year,month,day,hour",
        "--timezone",
        "UTC",
        "--output",
        root,
    )
    return root


def test_result_only_binds_plan_and_preview_and_rejects_other_files(tmp_path, composition):
    derived = composition / "data.csv"
    reply = run_json(
        "data",
        "time-basis",
        "--result",
        composition,
        "--sample-id",
        "station",
        "--features",
        "x",
    )
    assert reply["derived_reference"]["derived_sha256"] == file_sha256(derived)
    assert "notices" not in reply
    same = run_json(
        "data",
        "time-basis",
        "--result",
        composition,
        "--input",
        derived,
        "--sample-id",
        "station",
        "--features",
        "x",
        "--json",
    )
    full = Path(same["artifacts"][0]["path"]["path"])
    assert json.loads(full.read_bytes()) == reply
    plan = (
        "data",
        "plan",
        "--result",
        composition,
        "--sample-id",
        "station",
        "--features",
        "x",
        "--task",
        "imputation",
        "--split-policy",
        "chronological",
        "--window-size",
        "2",
    )
    summary = run_json(*plan, "--output", tmp_path / "plan")
    assert "notices" not in summary
    record = json.loads((tmp_path / "plan/plan.json").read_text())
    assert record["temporal_result"] == reply["derived_reference"]
    validate_ingestion_plan(record, derived)

    # File identity matters even if a separate file happens to contain identical bytes.
    other = tmp_path / "copy.csv"
    other.write_bytes(derived.read_bytes())
    for cmd in (
        (*plan, "--output", tmp_path / "bad"),
        ("data", "time-basis", "--result", composition),
        ("analyze", "plan", "--result", composition, "--output", tmp_path / "bad-analysis"),
    ):
        # An invalid combination of options is a usage error, exit 2, in every command and both output modes.
        reply = run_json(*cmd, "--input", other, code=2)
        assert "--input" in reply["error"] and "--result" in reply["error"]
        assert str(derived) in reply["error"]
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "schema,option",
    [
        ("timeseries-composition-v1", "--result"),
        ("timeseries-temporal-result-v1", "--result"),
        ("timeseries-reshape-result-v1", "--result"),
        ("timeseries-merge-result-v1", "--result"),
        ("unrelated-v1", None),
    ],
)
def test_derived_bytes_under_another_name_are_identified_by_manifest(tmp_path, schema, option):
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    source = tmp_path / "renamed.csv"
    source.write_text("time,x\n2024-02-01T00:00:00Z,1\n2024-02-01T01:00:00Z,2\n")
    manifest = tmp_path / "result.json"
    manifest.write_text(json.dumps({"schema": schema, "status": "success", "derived_sha256": file_sha256(source)}))
    args = ("data", "time-basis", "--input", source, "--timestamp", "time", "--features", "x")
    if option:
        # A renamed copy of a result's data is refused, never read as raw data without its lineage.
        reply = CliRunner().invoke(cli, [*map(str, args), "--json"])
        assert reply.exit_code == 1, reply.output
        assert_produced(
            json.loads(reply.stdout),
            REGISTRY,
            "RESULT_INPUT_UNSUPPORTED",
            "result_copy",
            details={"path": str(tmp_path), "schema": schema},
        )
    else:
        preview = run_json(*args)
        digest = preview.pop("sha256")
        assert digest == content_sha256(preview)
        assert "notices" not in preview

    # An unrelated file beside a recognized manifest remains an ordinary input.
    unrelated = tmp_path / "unrelated.csv"
    unrelated.write_text(source.read_text().replace(",1", ",3"))
    reply = run_json("data", "time-basis", "--input", unrelated, "--timestamp", "time", "--features", "x")
    assert "notices" not in reply


@pytest.mark.parametrize("kind", ["compose", "normalize"])
def test_temporal_csv_resolves_with_explicit_lineage(tmp_path, composition, kind):
    root = composition
    if kind == "normalize":
        plan = run_json(
            "data",
            "temporal",
            "plan",
            "--mode",
            "normalize",
            "--input",
            composition / "data.csv",
            "--sample-id",
            "station",
            "--timestamp",
            "timestamp",
            "--features",
            "x",
            "--output",
            tmp_path / "norm-plan",
        )
        root = tmp_path / "normalized clock"
        run_json(
            "data",
            "temporal",
            "run",
            "--input",
            composition / "data.csv",
            "--plan",
            plan["plan"],
            "--output",
            root,
        )
    data = ("--input", root / "data.csv")
    explicit = ("--result", root)
    preview = ("data", "time-basis", "--sample-id", "station", "--timestamp", "timestamp", "--features", "x")
    automatic = run_json(*preview, *data)
    digest = automatic.pop("sha256")
    assert digest == content_sha256(automatic)
    assert f"--result {quote(str(root))}" in automatic.pop("notices")[0]
    reference = run_json(*preview, *explicit)
    reference.pop("sha256")
    assert automatic == reference

    plan = (
        "data",
        "plan",
        "--sample-id",
        "station",
        "--timestamp",
        "timestamp",
        "--features",
        "x",
        "--task",
        "imputation",
        "--split-policy",
        "chronological",
        "--window-size",
        "2",
    )
    summary = run_json(*plan, *data, "--output", tmp_path / "automatic")
    assert summary["status"] == "ready"
    assert f"--result {quote(str(root))}" in summary["notices"][0]
    explicit_plan = run_json(*plan, *explicit, "--output", tmp_path / "explicit")
    assert "notices" not in explicit_plan
    record = json.loads(Path(summary["plan"]).read_text())
    assert record == json.loads(Path(explicit_plan["plan"]).read_text())
    assert record["temporal_result"] == reference["derived_reference"]
    validate_ingestion_plan(record, root / "data.csv")


@pytest.mark.parametrize("command", ["time-basis", "plan"])
def test_temporal_csv_hash_mismatch_fails(tmp_path, composition, command):
    source = composition / "data.csv"
    source.write_text(source.read_text().replace(",a,0,", ",a,99,", 1))
    output = tmp_path / "plan"
    args = ("--task", "imputation", "--output", output) if command == "plan" else ()
    reply = run_json("data", command, "--input", source, *args, code=1)
    assert "SHA-256" in reply["error"] and "mismatch" in reply["error"]
    assert f"--result {quote(str(composition))}" in reply["error"]
    assert "regenerate" in reply["error"]
    assert not output.exists()


def test_temporal_csv_handoff_still_checks_original_source(tmp_path, composition):
    (tmp_path / "observed.csv").unlink()
    reply = run_json("data", "time-basis", "--input", composition / "data.csv", code=1)
    assert reply["status"] == "blocked"
    assert "Temporal result verification failed" in reply["errors"][0]


@pytest.mark.parametrize("limit", ["output_rows", "feature_cells"])
def test_grid_limits_put_verified_handoff_first(tmp_path, composition, monkeypatch, limit):
    from ai4ts.data_protocols.temporal_preprocessing import LIMITS

    monkeypatch.setitem(LIMITS, limit, 23)
    source = composition / "data.csv"
    plan = run_json(
        "data",
        "plan",
        "--input",
        source,
        "--sample-id",
        "station",
        "--features",
        "x",
        "--task",
        "imputation",
        "--split-policy",
        "chronological",
        "--window-size",
        "2",
        "--time-basis",
        "regular_grid",
        "--time-confirmation",
        "Use the hourly grid",
        "--frequency",
        "1h",
        "--output",
        tmp_path / "blocked",
        code=1,
    )
    result = CliRunner().invoke(
        cli,
        [
            "data",
            "time-basis",
            "--input",
            str(source),
            "--sample-id",
            "station",
            "--features",
            "x",
            "--frequency",
            "1h",
            "--json",
        ],
    )
    assert result.exit_code == 1, result.output
    response = json.loads(result.stdout)
    assert response["next_steps"] == []
    assert [step["command"] for step in response["diagnostics"][0]["fix_commands"]] == [
        f"ai4ts-cli data time-basis --result {quote(str(composition))} --sample-id station --features x --json"
    ]
    recovery = response["data"]
    assert set(recovery) == {"artifacts", "entities", "roles", "finite_support", "requires_normalization"}
    assert recovery["entities"] and recovery["finite_support"][0]["column"] == "x"
    assert response["diagnostics"][0]["reason"] == "RESOURCE_LIMIT_EXCEEDED"
    details = response["diagnostics"][0]["details"]
    assert details["limit"] == limit and details["maximum"] == 23
    record = json.loads(Path(recovery["artifacts"][0]["path"]["path"]).read_bytes())
    for reply in (plan, record):
        error = reply["errors"][0]
        assert "limit exceeded" in error
        assert f"--result {quote(str(composition))}" in error
        assert error.index("--result") < error.index("Select fewer features") < error.index("entity groups")
        assert error.endswith("only if separate models per group are intended.")


def test_window_limit_keeps_smallest_stride_after_handoff(tmp_path, composition, monkeypatch):
    from ai4ts.data_protocols import forecast_windows

    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 30)
    summary = run_json(
        "data",
        "plan",
        "--input",
        composition / "data.csv",
        "--sample-id",
        "station",
        "--features",
        "x",
        "--task",
        "forecasting",
        "--target-features",
        "x",
        "--split-policy",
        "entity_chronological",
        "--window-size",
        "2",
        "--n-pred-steps",
        "1",
        "--output",
        tmp_path / "blocked",
        code=1,
    )
    error = summary["errors"][0]
    assert error.count("--window-stride 3") == 1
    assert summary["status"] == "blocked"
    assert f"--result {quote(str(composition))}" in error
    assert error.index("--result") < error.index("--window-stride 3")


@pytest.mark.parametrize(
    "command",
    [
        "data profile",
        "data plan",
        "data plan-summary",
        "data time-basis",
        "data export-tsfm",
        "data compose",
        "data inspect",
        "data temporal plan",
        "data temporal run",
        "data reshape plan",
        "data reshape run",
        "data merge plan",
        "data merge run",
        "analyze capabilities",
        "analyze plan",
        "analyze run",
        "analyze inspect",
    ],
)
def test_all_json_commands_accept_the_json_flag(command):
    reply = CliRunner().invoke(cli, [*command.split(), "--json", "--help"])
    assert reply.exit_code == 0 and "--json" in reply.stderr, reply.output
    assert json.loads(reply.stdout)["status"] == "ok"


def test_saved_time_selection_schema_precedes_conflicts(tmp_path, composition):
    source = composition / "data.csv"
    time_args = ("data", "time-basis", "--input", source, "--timestamp", "timestamp", "--features", "x")
    preview = tmp_path / "preview.json"
    run_json(*time_args, "--json", "--record-output", preview)
    plan_args = (
        "data",
        "plan",
        "--input",
        source,
        "--task",
        "imputation",
        "--timestamp",
        "timestamp",
        "--features",
        "x",
        "--split-policy",
        "chronological",
        "--window-size",
        "2",
        "--json",
    )
    conflicts = (
        "--time-confirmation",
        "Accepted the hourly grid",
        "--timezone",
        "UTC",
        "--frequency",
        "1h",
        "--origin",
        "epoch",
        "--grid-mode",
        "regularize",
    )
    error = machine_error(
        *plan_args,
        "--output",
        tmp_path / "wrong",
        "--time-selection",
        preview,
        *conflicts,
        "--reducers",
        "invalid",
        code=1,
    )
    assert "time preview (timeseries-time-preview-v1)" in error
    assert "time_selection" in error and "data plan" in error
    assert "drop --time-selection" in error and "--time-basis" in error and "--time-confirmation" in error
    for supplied, description in (({"schema": "another-v1"}, "another-v1"), ({}, "no schema")):
        preview.write_text(json.dumps(supplied))
        error = machine_error(*plan_args, "--output", tmp_path / "wrong", "--time-selection", preview, code=1)
        assert description in error and "drop --time-selection" in error

    ready = run_json(
        *plan_args,
        "--output",
        tmp_path / "confirmed",
        "--time-basis",
        "regular_grid",
        *conflicts,
    )
    selection = tmp_path / "selection.json"
    # The saved plan holds the complete selection to reuse (round 8b data plans, Gate A).
    saved = json.loads(Path(plan_file(ready)).read_text())["time_selection"]
    selection.write_text(json.dumps(saved))
    error = machine_error(
        *plan_args,
        "--output",
        tmp_path / "wrong",
        "--time-selection",
        selection,
        *conflicts,
        code=2,
    )
    human = CliRunner().invoke(
        cli,
        list(map(str, [*plan_args[:-1], "--output", tmp_path / "wrong", "--time-selection", selection, *conflicts])),
    )
    assert human.exit_code == 2 and "Remove --time-confirmation" in human.output
    machine = CliRunner().invoke(
        cli, list(map(str, [*plan_args, "--output", tmp_path / "wrong", "--time-selection", selection, *conflicts]))
    )
    assert json.loads(machine.stdout)["diagnostics"][0]["category"] == "USAGE"
    for option in ("--time-confirmation", "--timezone", "--frequency", "--origin", "--grid-mode"):
        assert option in error
    seen = run_json(*plan_args, "--output", tmp_path / "reused", "--time-selection", selection)
    assert json.loads(Path(plan_file(seen)).read_text())["time_selection"] == saved

    # A hand-written declaration has no schema; it must keep working as before.
    declared = tmp_path / "declared.json"
    declared.write_text(
        json.dumps({"kind": "observation_index", "reason": "Use record steps", "impact_acknowledged": True})
    )
    assert run_json(*plan_args, "--output", tmp_path / "declared", "--time-selection", declared)["stage"] == "ready"


def test_other_plan_commands_take_the_result_as_input(tmp_path):
    source = tmp_path / "long.csv"
    source.write_text("id,time,metric,value\n" + "".join(f"a,2024-02-01T{i:02}:00:00Z,x,{i}\n" for i in range(24)))
    planned = run_json(
        "data",
        "reshape",
        "plan",
        "--input",
        source,
        "--output",
        tmp_path / "reshape-plan",
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--variable",
        "metric",
        "--value",
        "value",
        "--feature",
        "x",
    )
    root = tmp_path / "wide"
    run_json("data", "reshape", "run", "--input", source, "--plan", plan_file(planned), "--output", root)
    for command in (("data", "temporal", "plan", "--mode", "normalize"), ("analyze", "plan")):
        out = tmp_path / command[0]
        reply = CliRunner().invoke(cli, list(map(str, [*command, "--result", root, "--output", out, "--json"])))
        response = load_child(reply.stdout)
        # An active command reports its notices as info diagnostics; an inactive one keeps them in data.
        notices = response["data"].get("notices") or [d for d in response["diagnostics"] if d["severity"] == "info"]
        assert reply.exit_code == 0 and not notices, response
        plan = json.loads(Path(plan_file(response["data"])).read_text())
        assert plan["reshape_result"]["derived_sha256"] == file_sha256(root / "data.csv")
        reply = run_json(*command, "--result", root, "--input", source, "--output", out, code=2)
        assert "--input" in reply["error"] and "--result" in reply["error"]


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [("--rows", "oops", "Use --rows START:STOP"), ("--period-range", "oops", "Use --period-range LOWER,UPPER")],
)
def test_analysis_malformed_explicit_option_is_usage(tmp_path, composition, flag, value, message):
    args = list(
        map(str, ["analyze", "plan", "--input", composition / "data.csv", "--output", tmp_path / "plan", flag, value])
    )
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*args, *mode])
        assert reply.exit_code == 2, reply.output
        assert message in reply.output
        if mode:
            assert json.loads(reply.stdout)["diagnostics"][0]["category"] == "USAGE"


@pytest.mark.parametrize("content", [b"{", b'{"units": NaN}', b"\xff"])
def test_analysis_units_file_that_does_not_decode_is_a_unit_declaration(tmp_path, composition, content):
    units = tmp_path / "units.json"
    units.write_bytes(content)
    args = ["analyze", "plan", "--input", composition / "data.csv", "--output", tmp_path / "plan", "--units", units]
    for mode in ([], ["--json"]):
        reply = CliRunner().invoke(cli, [*map(str, args), *mode])
        assert reply.exit_code == 1, reply.output
        if mode:
            diagnostic = json.loads(reply.stdout)["diagnostics"][0]
            assert (diagnostic["category"], diagnostic["reason"]) == ("INPUT", "UNIT_DECLARATION_INVALID")
            assert diagnostic["details"] == {"field": "feature_units"}
