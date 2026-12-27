"""A saved result reaches every downstream command with its lineage and units, or is refused; never read as raw data."""

import errno
import json
import shlex
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.tsa_cli_core import from_error, load_child
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

HOURS = [f"2024-02-01T{hour:02}:00:00Z" for hour in range(24)]
UNITS = {"x": "kPa", "y": "degC"}
KINDS = ("compose", "temporal", "reshape", "merge")
PARENT = {
    "compose": "temporal_result",
    "temporal": "temporal_result",
    "reshape": "reshape_result",
    "merge": "merge_result",
}
ROLES = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["x", "y"], "label_col": None}


def run(*args, code=0):
    reply = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert reply.exit_code == code, reply.output
    return load_child(reply.stdout)


def notices(reply):
    """The handoff notices: informational diagnostics of the response."""
    return [item["message"] for item in reply["diagnostics"] if item["severity"] == "info"]


def saved_plan(folder):
    return json.loads((Path(folder) / "plan.json").read_text())


def schema(root):
    return json.loads((root / "result.json").read_text())["schema"]


def source(source_id, path, features):
    roles = dict(ROLES, feature_cols=features)
    return {"source_id": source_id, "path": str(path), "roles": roles, "retain_columns": [], "drop_columns": []}


def sources_file(folder, *items):
    path = folder / "sources.json"
    path.write_text(json.dumps({"sources": list(items)}))
    return path


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """One real result of each kind; the reshape and temporal results carry confirmed units."""
    root = tmp_path_factory.mktemp("a6")
    long = root / "long.csv"
    long.write_text(
        "id,time,metric,value\n"
        + "".join(f"{s},{h},{m},{i}\n" for s in "ab" for i, h in enumerate(HOURS) for m in "xy")
    )
    wide = root / "wide.csv"
    wide.write_text("id,time,x,y\n" + "".join(f"{s},{h},{i},{i * 2}\n" for s in "ab" for i, h in enumerate(HOURS)))
    units = root / "units.json"
    units.write_text(json.dumps(UNITS))
    for name, column in (("a", "x"), ("b", "y"), ("other", "z")):
        rows = "".join(f"{s},{h},{i}\n" for s in "ab" for i, h in enumerate(HOURS))
        (root / f"{name}.csv").write_text(f"id,time,{column}\n" + rows)

    reshape = ("--sample-id", "id", "--timestamp", "time", "--variable", "metric", "--value", "value")
    run(
        "data",
        "reshape",
        "plan",
        "--input",
        long,
        "--output",
        root / "reshape-plan",
        *reshape,
        "--feature",
        "x",
        "--feature",
        "y",
        "--units",
        units,
    )
    run(
        "data",
        "reshape",
        "run",
        "--input",
        long,
        "--plan",
        root / "reshape-plan" / "plan.json",
        "--output",
        root / "reshape",
    )
    run(
        "data",
        "compose",
        "--input",
        wide,
        "--timestamp-column",
        "time",
        "--sample-id",
        "id",
        "--timezone",
        "UTC",
        "--output",
        root / "compose",
    )
    run(
        "data",
        "temporal",
        "plan",
        "--input",
        wide,
        "--output",
        root / "temporal-plan",
        "--mode",
        "normalize",
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--features",
        "x,y",
        "--units",
        units,
        "--timezone",
        "UTC",
    )
    run(
        "data",
        "temporal",
        "run",
        "--input",
        wide,
        "--plan",
        root / "temporal-plan" / "plan.json",
        "--output",
        root / "temporal",
    )
    declared = sources_file(root, source("a", root / "a.csv", ["x"]), source("b", root / "b.csv", ["y"]))
    run(
        "data",
        "merge",
        "plan",
        "--sources",
        declared,
        "--join",
        "left",
        "--entity-meaning",
        "Same ids",
        "--output",
        root / "merge-plan",
    )
    run("data", "merge", "run", "--plan", root / "merge-plan" / "plan.json", "--output", root / "merge")
    return root


@pytest.mark.parametrize("kind", KINDS)
def test_data_plan_hands_any_result_over(results, tmp_path, kind):
    root = results / kind
    plan = ("data", "plan", "--task", "imputation")
    handed = run(*plan, "--input", root / "data.csv", "--output", tmp_path / "input")
    run(*plan, "--result", root, "--output", tmp_path / "result")
    assert "Resolved --result" in json.dumps(handed)
    via_input, via_result = saved_plan(tmp_path / "input"), saved_plan(tmp_path / "result")
    assert via_input[PARENT[kind]]["path"] == str(root)
    assert via_input[PARENT[kind]] == via_result[PARENT[kind]]
    if kind in ("temporal", "reshape"):
        assert via_input["feature_semantics"]["units"] == UNITS


@pytest.mark.parametrize("command", ["profile", "time-basis", "inspect", "analyze plan", "temporal plan"])
def test_every_result_reader_hands_the_input_over(results, tmp_path, command):
    root = results / "reshape"
    data = ("--input", root / "data.csv")
    if command == "profile":
        reply = run("data", "profile", *data)
        assert reply["data"]["derived_result"]["path"] == {"path": str(root), "base": "absolute"}
    elif command == "time-basis":
        reply = run("data", "time-basis", *data, "--sample-id", "id", "--timestamp", "time", "--features", "x,y")
        assert reply["data"]["derived_result"]["path"] == {"path": str(root), "base": "absolute"}
    elif command == "inspect":
        reply = run("data", "inspect", root / "data.csv")
    else:
        options = ("--mode", "normalize", "--sample-id", "id", "--timestamp", "time", "--features", "x,y")
        command = ("data", "temporal", "plan", *options) if command == "temporal plan" else ("analyze", "plan")
        reply = run(*command, *data, "--output", tmp_path / "plan")
        plan = saved_plan(tmp_path / "plan")
        assert plan["reshape_result"]["path"] == str(root)
        assert plan["feature_semantics"]["units"] == UNITS
    assert "Resolved --result" in json.dumps(reply)


def test_a_composition_is_a_temporal_plan_parent(results, tmp_path):
    root = results / "compose"
    run(
        "data",
        "temporal",
        "plan",
        "--input",
        root / "data.csv",
        "--mode",
        "regularize",
        "--frequency",
        "1h",
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--features",
        "x,y",
        "--output",
        tmp_path / "plan",
    )
    plan = saved_plan(tmp_path / "plan")
    assert plan["status"] == "ready" and plan["temporal_result"]["path"] == str(root)
    grid = tmp_path / "grid"
    run(
        "data",
        "temporal",
        "run",
        "--input",
        root / "data.csv",
        "--plan",
        tmp_path / "plan" / "plan.json",
        "--output",
        grid,
    )
    assert json.loads((grid / "result.json").read_text())["temporal_result"] == plan["temporal_result"]
    run("data", "inspect", "--result", grid)

    # The temporal result, given by path, becomes a merge parent with the composition as its ancestor.
    declared = sources_file(
        tmp_path, source("g", grid / "data.csv", ["x", "y"]), source("o", results / "other.csv", ["z"])
    )
    run(
        "data",
        "merge",
        "plan",
        "--sources",
        declared,
        "--join",
        "left",
        "--entity-meaning",
        "Same ids",
        "--output",
        tmp_path / "merge-plan",
    )
    assert saved_plan(tmp_path / "merge-plan")["sources"][0]["temporal_result"]["path"] == str(grid)
    run("data", "merge", "run", "--plan", tmp_path / "merge-plan" / "plan.json", "--output", tmp_path / "merged")
    run("data", "inspect", "--result", tmp_path / "merged")


def test_a_temporal_run_result_is_not_a_temporal_plan_parent(results, tmp_path):
    root = results / "temporal"
    options = ("--mode", "regularize", "--frequency", "1h", "--sample-id", "id", "--timestamp", "time")
    for given in (("--result", root), ("--input", root / "data.csv")):
        reply = run("data", "temporal", "plan", *given, *options, "--output", tmp_path / given[0], code=1)
        details = {"path": str(root), "schema": "timeseries-temporal-result-v1"}
        assert_produced(reply, REGISTRY, "RESULT_INPUT_UNSUPPORTED", "temporal_parent", details=details)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("command", ["compose", "reshape plan", "convert"])
def test_commands_that_read_original_sources_refuse_a_result(results, tmp_path, kind, command):
    root = results / kind
    data = root / "data.csv"
    out = tmp_path / "out"
    args = {
        "compose": ("data", "compose", "--input", data, "--timestamp-column", "time", "--output", out),
        "reshape plan": (
            "data",
            "reshape",
            "plan",
            "--input",
            data,
            "--output",
            out,
            "--sample-id",
            "id",
            "--timestamp",
            "time",
            "--variable",
            "x",
            "--value",
            "y",
        ),
        "convert": ("data", "convert", data, "--output", out / "data.npy"),
    }[command]
    reply = run(*args, code=1)
    details = {"path": str(root), "schema": schema(root)}
    assert_produced(reply, REGISTRY, "RESULT_INPUT_UNSUPPORTED", "original_source", details=details)
    assert not out.exists()


@pytest.mark.parametrize("kind", KINDS)
def test_merge_sources_given_by_path(results, tmp_path, kind):
    root = results / kind
    declared = sources_file(
        tmp_path, source("r", root / "data.csv", ["x", "y"]), source("o", results / "other.csv", ["z"])
    )
    args = ("data", "merge", "plan", "--sources", declared, "--join", "left", "--entity-meaning", "Same ids")
    if kind in ("compose", "merge"):
        reply = run(*args, "--output", tmp_path / "plan", code=1)
        details = {"path": str(root), "schema": schema(root)}
        assert_produced(reply, REGISTRY, "RESULT_INPUT_UNSUPPORTED", "merge_parent", details=details)
        return
    reply = run(*args, "--output", tmp_path / "plan")
    # An active plan reports its handoff notices as info diagnostics (round 8 §8).
    assert any(str(root) in item["message"] for item in reply["diagnostics"] if item["severity"] == "info")
    # A verified parent's features report their missing reasons, even none; a raw source's have none.
    features = {item["column"]: item for item in reply["data"]["impact"]["features"]}
    assert all(isinstance(features[name]["parent_missing"], list) for name in ("x", "y"))
    assert "parent_missing" not in features["z"]
    bound = saved_plan(tmp_path / "plan")["sources"][0]
    assert bound[PARENT[kind]]["path"] == str(root)
    assert bound["feature_semantics"]["units"] == UNITS


def test_array_preparation_needs_a_plan_bound_to_the_result(results, tmp_path):
    from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots

    root = results / "reshape"
    with pytest.raises(ValueError) as caught:
        prepare_for_pypots(root / "data.csv", schema_mapping=ROLES, window_size=2)
    details = {"path": str(root), "schema": schema(root)}
    assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "RESULT_INPUT_UNSUPPORTED", "prepare_plan", details=details
    )

    run(
        "data",
        "plan",
        "--result",
        root,
        "--task",
        "imputation",
        "--split-policy",
        "entity_chronological",
        "--window-size",
        "2",
        "--sample-id",
        "id",
        "--timestamp",
        "time",
        "--features",
        "x,y",
        "--output",
        tmp_path / "plan",
    )
    plan = saved_plan(tmp_path / "plan")
    assert plan["status"] == "ready", plan
    prepared = prepare_for_pypots(
        root / "data.csv",
        schema_mapping=plan["roles"],
        row_indices=plan["split"]["rows"]["train"],
        split_info=plan["split"],
        window_size=2,
        ingestion_plan=plan,
    )
    assert prepared["registry"].entries


def broken_receipt_cases(results, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(results / "reshape", root)
    data = root / "data.csv"
    roles = ("--sample-id", "id", "--timestamp", "time")
    declared = sources_file(tmp_path, source("r", data, ["x", "y"]), source("o", results / "other.csv", ["z"]))
    commands = {
        "data plan": ("data", "plan", "--input", data, "--task", "imputation", "--output", tmp_path / "p"),
        "data profile": ("data", "profile", "--input", data),
        "data inspect": ("data", "inspect", data),
        "data time-basis": ("data", "time-basis", "--input", data, *roles, "--features", "x,y"),
        "analyze plan": ("analyze", "plan", "--input", data, "--output", tmp_path / "a"),
        "data temporal plan": (
            "data",
            "temporal",
            "plan",
            "--input",
            data,
            "--mode",
            "normalize",
            *roles,
            "--features",
            "x,y",
            "--output",
            tmp_path / "t",
        ),
        "data compose": ("data", "compose", "--input", data, "--timestamp-column", "time", "--output", tmp_path / "c"),
        "data export-tsfm": (
            "data",
            "export-tsfm",
            "--input",
            data,
            "--timestamp",
            "time",
            "--features",
            "x",
            "--targets",
            "x",
            "--n-pred-steps",
            "1",
            "--output",
            tmp_path / "e",
        ),
        "data reshape plan": (
            "data",
            "reshape",
            "plan",
            "--input",
            data,
            "--output",
            tmp_path / "r",
            *roles,
            "--variable",
            "x",
            "--value",
            "y",
        ),
        "data convert": ("data", "convert", data, "--output", tmp_path / "data.npy"),
        "data merge plan": (
            "data",
            "merge",
            "plan",
            "--sources",
            declared,
            "--join",
            "left",
            "--entity-meaning",
            "Same ids",
            "--output",
            tmp_path / "m",
        ),
    }
    return root / "result.json", commands


COMMANDS = [
    "data plan",
    "data profile",
    "data inspect",
    "data time-basis",
    "analyze plan",
    "data temporal plan",
    "data compose",
    "data export-tsfm",
    "data reshape plan",
    "data convert",
    "data merge plan",
]


@pytest.mark.parametrize("fault", ["decode", "denied"])
@pytest.mark.parametrize("command", COMMANDS)
def test_a_broken_receipt_is_refused_everywhere(results, tmp_path, monkeypatch, fault, command):
    receipt, commands = broken_receipt_cases(results, tmp_path)
    if fault == "decode":
        receipt.write_text("{")
    else:
        original = Path.open

        def denied(path, *args, **kwargs):
            if path == receipt:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", denied)
    reply = run(*commands[command], code=1)
    if fault == "decode":
        assert_produced(reply, REGISTRY, "RESULT_RECEIPT_INVALID", "restore", details={"path": "result.json"})
    else:
        assert_produced(reply, REGISTRY, "FILE_INACCESSIBLE", "restore_access", details={"path": "result.json"})


def test_benign_look_alikes_stay_raw_data(results, tmp_path):
    # A result.json of another kind beside a data.csv is not a saved result.
    folder = tmp_path / "own"
    folder.mkdir()
    shutil.copy(results / "wide.csv", folder / "data.csv")
    (folder / "result.json").write_text(json.dumps({"schema": "my-experiment-v1", "score": 0.5}))
    reply = run("data", "plan", "--input", folder / "data.csv", "--task", "imputation", "--output", tmp_path / "p")
    assert "Resolved --result" not in json.dumps(reply)
    assert not any(key.endswith("_result") for key in saved_plan(tmp_path / "p"))
    # The original source copied into a result is an original source; a recognized result cannot bypass verification.
    run("data", "profile", "--input", results / "reshape" / "source.csv")
    broken = tmp_path / "broken"
    shutil.copytree(results / "reshape", broken)
    (broken / "result.json").write_text("{")
    reply = run("data", "inspect", broken / "data.csv", code=1)
    assert_produced(reply, REGISTRY, "RESULT_RECEIPT_INVALID", "restore", details={"path": "result.json"})


CHANGED = ["data plan", "data time-basis", "analyze plan", "data temporal plan", "data profile", "data inspect"]


@pytest.mark.parametrize("given", ["--input", "--result"])
@pytest.mark.parametrize("command", CHANGED)
@pytest.mark.parametrize("kind", KINDS)
def test_a_changed_result_is_refused_the_same_way_in_both_forms(results, tmp_path, kind, command, given):
    root = tmp_path / "copy"
    shutil.copytree(results / kind, root)
    with (root / "data.csv").open("a") as stream:
        stream.write("\n")  # a blank line: the file no longer parses as the recorded table
    source = ("--input", root / "data.csv") if given == "--input" else ("--result", root)
    if command == "data inspect" and given == "--input":
        source = (root / "data.csv",)
    roles = ("--sample-id", "id", "--timestamp", "time", "--features", "x,y")
    args = {
        "data plan": ("data", "plan", *source, "--task", "imputation", "--output", tmp_path / "p"),
        "data time-basis": ("data", "time-basis", *source, *roles),
        "analyze plan": ("analyze", "plan", *source, "--output", tmp_path / "a"),
        "data temporal plan": (
            "data",
            "temporal",
            "plan",
            *source,
            "--mode",
            "normalize",
            *roles,
            "--output",
            tmp_path / "t",
        ),
        "data profile": ("data", "profile", *source),
        "data inspect": ("data", "inspect", *source),
    }[command]
    reply = run(*args, code=1)
    assert_produced(reply, REGISTRY, "ARTIFACT_DIGEST_MISMATCH", "recover", details={"path": "data.csv"})


@pytest.mark.parametrize("kind", KINDS)
def test_inspecting_a_result_file_is_inspecting_the_result(results, kind):
    root = results / kind
    handed = run("data", "inspect", root / "data.csv")
    explicit = run("data", "inspect", "--result", root)
    assert any("Resolved --result" in notice for notice in notices(handed))
    handed, explicit = handed["data"], explicit["data"]
    for reply in (handed, explicit):
        reply["unstable"].pop("worker_seconds", None)  # elapsed time of the verification worker
    assert handed == explicit
    if kind in ("temporal", "reshape"):
        assert "kPa" in json.dumps(handed)
    # The same options apply: a zero verification time is refused in both forms.
    for source in ((root / "data.csv",), ("--result", root)):
        reply = run("data", "inspect", *source, "--seconds", "0", code=2)
        assert reply["diagnostics"][0]["reason"] == "RESOURCE_OPTIONS_INVALID"


def test_a_saved_composition_supplies_the_future_covariates(results, tmp_path):
    history = tmp_path / "history.csv"
    history.write_text("id,time,x,y\n" + "".join(f"a,{h},{i},{i}\n" for i, h in enumerate(HOURS[:4])))
    future = tmp_path / "future.csv"
    future.write_text(f"id,time,y\na,{HOURS[4]},4\n")
    run("data", "compose", "--input", future, "--timestamp-column", "time", "--sample-id", "id", "--timezone", "UTC",
        "--output", tmp_path / "future-result")  # fmt: skip
    covariates = tmp_path / "covariates.json"
    covariates.write_text(
        json.dumps(
            {"y": {"role": "known", "kind": "numeric", "evidence": {"origin": "source", "reference": "Schedule"}}}
        )
    )
    reply = run("data", "export-tsfm", "--input", history, "--future", tmp_path / "future-result" / "data.csv",
                "--sample-id", "id", "--timestamp", "time", "--features", "x,y", "--targets", "x",
                "--covariates", covariates, "--n-pred-steps", "1", "--output", tmp_path / "export")  # fmt: skip
    assert notices(reply) == [
        f"Read --future as the saved result in {tmp_path / 'future-result'}, verified, with its recorded readings."
    ], reply
    assert (tmp_path / "export" / "future.csv").read_text().splitlines()[1].endswith(",4")


def test_a_recorded_original_source_and_a_link_stay_raw_data(results, tmp_path):
    # Normalizing an already normalized table records an original source.csv with the bytes of data.csv.
    raw = tmp_path / "raw.csv"
    raw.write_bytes((results / "temporal" / "data.csv").read_bytes())
    roles = ("--sample-id", "id", "--timestamp", "time", "--features", "x,y")
    run("data", "temporal", "plan", "--input", raw, "--mode", "normalize", *roles, "--output", tmp_path / "plan")
    root = tmp_path / "noop"
    run("data", "temporal", "run", "--input", raw, "--plan", tmp_path / "plan" / "plan.json", "--output", root)
    assert (root / "source.csv").read_bytes() == (root / "data.csv").read_bytes()
    (root / "alias.csv").symlink_to("data.csv")
    for path in (root / "source.csv", root / "alias.csv"):
        for args in (("data", "profile", "--input", path), ("data", "inspect", path)):
            reply = run(*args)
            assert "Resolved --result" not in json.dumps(reply) and not reply["diagnostics"], (path, args)
    # Read as raw data: its clock is a role column a feature table cannot hold, not a saved result.
    reply = run("data", "convert", root / "source.csv", "--output", tmp_path / "source.npy", code=1)
    assert_produced(
        reply, REGISTRY, "TABLE_ROLE_COLUMNS_UNSUPPORTED", "layout", details={"columns": ["time"], "columns_total": 1}
    )


def export(data, out, *, future=None, code=0):
    options = ("--sample-id", "id", "--timestamp", "time", "--features", "x,y", "--targets", "x", "--n-pred-steps", "1")
    return run(
        "data",
        "export-tsfm",
        "--input",
        data,
        *options,
        *(("--future", future) if future else ()),
        "--output",
        out,
        code=code,
    )


@pytest.mark.parametrize("kind", KINDS)
def test_export_tsfm_reads_a_saved_result_as_it_recorded_its_values(results, tmp_path, kind):
    root = results / kind
    reply = export(root / "data.csv", tmp_path / "frames")
    assert reply["status"] == "ok" and notices(reply) == [
        f"Read --input as the saved result in {root}, verified, with its recorded readings."
    ], reply
    assert (tmp_path / "frames" / "manifest.json").is_file()

    copy = root / "copy.csv"
    shutil.copyfile(root / "data.csv", copy)
    try:
        reply = export(copy, tmp_path / "copied", code=1)
    finally:
        copy.unlink()
    details = {"path": str(root), "schema": schema(root)}
    assert_produced(reply, REGISTRY, "RESULT_INPUT_UNSUPPORTED", "result_copy", details=details)
    assert not (tmp_path / "copied").exists()


def test_export_tsfm_refuses_a_changed_result_before_reading_it(results, tmp_path):
    root = tmp_path / "changed"
    shutil.copytree(results / "compose", root)
    with (root / "data.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    reply = export(root / "data.csv", tmp_path / "frames", code=1)
    assert reply["diagnostics"][0]["reason"] == "ARTIFACT_DIGEST_MISMATCH", reply
    assert not (tmp_path / "frames").exists()


def result_reader(command, source, tmp_path):
    roles = ("--sample-id", "id", "--timestamp", "time", "--features", "x,y")
    if command == "data inspect" and source[0] == "--input":
        source = source[1:]
    return {
        "data plan": ("data", "plan", *source, "--task", "imputation", "--output", tmp_path / "p"),
        "data time-basis": ("data", "time-basis", *source, *roles),
        "analyze plan": ("analyze", "plan", *source, "--output", tmp_path / "a"),
        "data temporal plan": (
            "data",
            "temporal",
            "plan",
            *source,
            "--mode",
            "normalize",
            *roles,
            "--output",
            tmp_path / "t",
        ),
        "data profile": ("data", "profile", *source),
        "data inspect": ("data", "inspect", *source),
    }[command]


@pytest.mark.parametrize("given", ["--input", "--result"])
@pytest.mark.parametrize("fault", ["outside link", "over the bound", "composition over its bound"])
def test_the_digest_check_reads_only_a_safe_bounded_artifact(results, tmp_path, monkeypatch, fault, given):
    from ai4ts.data_protocols.contracts import limits
    from ai4ts.data_protocols.preparation import registry
    from ai4ts.data_protocols.temporal import artifact_files

    root = tmp_path / "copy"
    shutil.copytree(results / ("compose" if fault.startswith("composition") else "reshape"), root)
    data = root / "data.csv"
    if fault == "outside link":
        data.unlink()
        data.symlink_to(results / "other.csv")
        reason, variant = "ANALYSIS_FILE_UNSAFE", "restore"
    else:
        # A smaller bound than the real file stands in for a file over the real bound.
        bound = (limits, "MAX_CSV_BYTES") if fault.startswith("composition") else (artifact_files, "MAX_ARTIFACT_BYTES")
        monkeypatch.setattr(*bound, data.stat().st_size - 1)
        reason, variant = "RESOURCE_LIMIT_EXCEEDED", "artifact_limit"
    hashed = []
    original = registry.file_sha256

    def recorded(path, *args, **kwargs):
        hashed.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(registry, "file_sha256", recorded)
    source = ("--input", data) if given == "--input" else ("--result", root)
    for command in ("data plan", "data profile", "data inspect"):
        reply = run(*result_reader(command, source, tmp_path / command.replace(" ", "-")), code=1)
        assert_produced(reply, REGISTRY, reason, variant)
    assert "data.csv" not in hashed  # refused before the derived CSV is read


@pytest.mark.parametrize("command", CHANGED)
def test_an_unreadable_result_csv_is_an_access_refusal(results, tmp_path, command):
    # Through --input, Click's own path check refuses an unreadable file first, as for any input.
    import os

    root = tmp_path / "copy"
    shutil.copytree(results / "reshape", root)
    data = root / "data.csv"
    data.chmod(0)
    if os.access(data, os.R_OK):
        pytest.skip("this user can read any file")
    try:
        source = ("--result", root)
        args = [*map(str, result_reader(command, source, tmp_path))]
        human = CliRunner().invoke(cli, args)
        assert human.exit_code == 1 and isinstance(human.exception, SystemExit), human.output
        assert "restore read access" in " ".join(human.output.split())  # the fix, not only the message
        reply = run(*result_reader(command, source, tmp_path / "json"), code=1)
        assert_produced(reply, REGISTRY, "FILE_INACCESSIBLE", "restore_access", details={"path": "data.csv"})
    finally:
        data.chmod(0o644)


@pytest.mark.parametrize("given", ["--input", "--result"])
@pytest.mark.parametrize("command", CHANGED)
def test_human_mode_shows_how_to_recover_a_broken_receipt(results, tmp_path, command, given):
    root = tmp_path / "copy"
    shutil.copytree(results / "reshape", root)
    (root / "result.json").write_text("{not json")
    source = (given, root / "data.csv" if given == "--input" else root)
    human = CliRunner().invoke(cli, [*map(str, result_reader(command, source, tmp_path))])
    assert human.exit_code == 1 and "Traceback" not in human.output, human.output
    assert "Restore the result's original result.json" in " ".join(human.output.split())
    diagnostic = run(*result_reader(command, source, tmp_path / "json"), code=1)["diagnostics"][0]
    assert diagnostic["reason"] == "RESULT_RECEIPT_INVALID"
    assert "Restore" not in diagnostic["message"] and diagnostic["fix"].startswith("Restore")


def test_human_profile_says_which_result_it_resolved(results):
    root = results / "reshape"
    human = CliRunner().invoke(cli, ["data", "profile", "--input", str(root / "data.csv")])
    assert human.exit_code == 0, human.output
    assert f"Resolved --result {shlex.quote(str(root))} from --input." in human.output


@pytest.mark.parametrize("kind", KINDS)
def test_export_tsfm_keeps_the_entity_a_saved_result_records(results, tmp_path, kind):
    options = ("--timestamp", "time", "--features", "x,y", "--targets", "x", "--n-pred-steps", "2")
    reply = run("data", "export-tsfm", "--input", results / kind / "data.csv", *options, "--output", tmp_path / "x")
    assert reply["status"] == "ok", reply
    manifest = json.loads((tmp_path / "x" / "manifest.json").read_text())
    assert manifest["sample_id_col"] == "id"
    assert not any("generated_entity_id" in item for item in manifest["consequences"])
    future = (tmp_path / "x" / "future.csv").read_text().splitlines()
    assert sorted({row.split(",")[0] for row in future[1:]}) == ["a", "b"] and len(future) == 5


@pytest.mark.parametrize("kind", KINDS)
def test_every_saved_result_kind_supplies_the_future(results, tmp_path, kind):
    """A saved future is checked against its known covariates, never against the targets it must not hold."""
    days = [f"2024-01-31T{hour:02}:00:00Z" for hour in range(24)]
    history = tmp_path / "history.csv"
    history.write_text("id,time,t,x,y\n" + "".join(f"{s},{h},{i},{i},{i}\n" for s in "ab" for i, h in enumerate(days)))
    evidence = {"origin": "source", "reference": "Schedule"}
    covariates = tmp_path / "covariates.json"
    covariates.write_text(json.dumps({c: {"role": "known", "kind": "numeric", "evidence": evidence} for c in "xy"}))
    root = results / kind
    reply = run("data", "export-tsfm", "--input", history, "--future", root / "data.csv", "--sample-id", "id",
                "--timestamp", "time", "--features", "t,x,y", "--targets", "t", "--covariates", covariates,
                "--n-pred-steps", "24", "--output", tmp_path / "x")  # fmt: skip
    assert notices(reply) == [f"Read --future as the saved result in {root}, verified, with its recorded readings."]
    assert len((tmp_path / "x" / "future.csv").read_text().splitlines()) == 49


@pytest.mark.parametrize("kind", KINDS)
def test_the_library_composition_refuses_a_saved_result(results, tmp_path, kind):
    from ai4ts.data_protocols.preparation.composition import compose_sources

    root = results / kind
    with pytest.raises(ValueError) as caught:
        compose_sources([root / "data.csv"], timestamp_column="time", output=tmp_path / "composed")
    details = {"path": str(root), "schema": schema(root)}
    assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "RESULT_INPUT_UNSUPPORTED", "original_source", details=details
    )
    assert not (tmp_path / "composed").exists()


@pytest.mark.parametrize("wrap", [list, iter, lambda paths: (path for path in paths)])
def test_the_library_composition_reads_its_sources_once_and_keeps_earlier_refusals(results, tmp_path, wrap):
    """Any iterable of sources composes; the saved-result check comes in source order, after the output's."""
    from ai4ts.data_protocols.preparation.composition import compose_sources

    saved, original = results / "compose" / "data.csv", results / "wide.csv"
    options = {"timestamp_column": "time", "sample_id": "id"}
    compose_sources(wrap([original]), output=tmp_path / "composed", **options)
    assert (tmp_path / "composed" / "result.json").is_file()
    for sources, output, reason, variant in (
        ([tmp_path / "absent.csv", saved], tmp_path / "unused", "SOURCE_PATH_UNSAFE", "rerun"),
        ([saved], tmp_path / "composed", "OUTPUT_OCCUPIED", "rerun"),
        ([original, saved], tmp_path / "unused", "RESULT_INPUT_UNSUPPORTED", "original_source"),
    ):
        with pytest.raises((ValueError, FileExistsError)) as caught:  # an occupied output is a FileExistsError
            compose_sources(wrap(sources), output=output, **options)
        assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, reason, variant)
    assert not (tmp_path / "unused").exists()


def test_only_a_composition_records_its_clock_zone(results, tmp_path):
    """recorded_timezone reads the receipt as AI4TS does: a composition's own data.csv gives the zone it recorded."""
    from ai4ts.derived_sources import recorded_timezone

    assert recorded_timezone(results / "compose" / "data.csv", "time") == "UTC"
    assert recorded_timezone(results / "compose" / "data.csv", "clock") is None
    for kind in ("temporal", "reshape", "merge"):
        assert recorded_timezone(results / kind / "data.csv", "time") is None
    assert recorded_timezone(results / "wide.csv", "time") is None


def test_a_composition_zone_is_read_with_the_bytes_its_plan_verified(results, tmp_path):
    import shutil

    from ai4ts.data_protocols.registry import file_sha256
    from ai4ts.derived_sources import recorded_timezone
    from ai4ts.tsa_cli_core import from_error

    root = shutil.copytree(results / "compose", tmp_path / "compose")
    data = root / "data.csv"
    binding = {
        "path": str(root),
        "result_sha256": file_sha256(root / "result.json"),
        "derived_sha256": file_sha256(data),
    }
    assert recorded_timezone(data, "time", plan={"temporal_result": binding}) == "UTC"
    (root / "result.json").write_text((root / "result.json").read_text() + "\n")
    with pytest.raises(ValueError) as caught:
        recorded_timezone(data, "time", plan={"temporal_result": binding})
    assert from_error(caught.value, "ai4ts-cli")["reason"] == "RESULT_BINDING_MISMATCH"
    assert recorded_timezone(data, "time") == "UTC"  # without a plan, the receipt beside its own data is read as before
