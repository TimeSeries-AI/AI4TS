"""Real fingerprint/binding refusal producers, including direct option and replay boundaries."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.metadata.feature_semantics import (
    prepare_feature_semantics,
    resolve_covariates,
    validate_semantic_binding,
)
from ai4ts.data_protocols.preparation.composition import compose_sources, verify_composition
from ai4ts.data_protocols.preparation.covariates import export_tsfm_frames
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan, validate_ingestion_plan
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.data_protocols.temporal.plans import create_temporal_plan, validate_temporal_plan
from ai4ts.evaluation.receipts import check_artifacts
from ai4ts.evaluation.sample_data import validate_source
from ai4ts.evaluation.samples import create_plan
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced, assert_producing_coverage, fix_reference_problems

ROLES = {"sample_id_col": None, "timestamp_col": "clock", "feature_cols": ["x"], "label_col": None}


def _source(path):
    path.write_text(
        "clock,x\n"
        + "".join(
            f"{t.isoformat()},{i}\n" for i, t in enumerate(pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC"))
        )
    )
    return path


def _plan(source):
    plan = create_ingestion_plan(
        source, "imputation", roles=ROLES, split_policy="chronological", window_size=4, missing_rate=0.1
    )
    assert plan["status"] == "ready", plan
    return plan


def _library(call, reason, variant, details=None):
    with pytest.raises((ValueError, OSError)) as raised:
        call()
    result = from_error(raised.value, "ai4ts-cli")
    assert_produced(result, REGISTRY, reason, variant, details=details)
    assert_produced(from_error(raised.value, "pypots-cli"), REGISTRY, reason, variant, wrapped=True)
    assert not fix_reference_problems(result, {"ai4ts-cli": cli})
    return reason, variant


def _cli(args, reason, variant, code, details=None, *, separate_output=False):
    args = list(map(str, args))
    human = CliRunner().invoke(cli, args)
    machine_args = args.copy()
    if separate_output:
        # Worker failures may publish bounded partial evidence; use fresh output
        # for the second mode, not a replay into the occupied first directory.
        machine_args[machine_args.index("--output") + 1] += "-machine"
    machine = CliRunner().invoke(cli, [*machine_args, "--json"])
    assert human.exit_code == machine.exit_code == code, (human.output, machine.output, machine.exception)
    result = json.loads(machine.stdout)
    assert_produced(result, REGISTRY, reason, variant, details=details)
    assert not fix_reference_problems(result, {"ai4ts-cli": cli})
    return reason, variant


@pytest.mark.parametrize(
    "case,check",
    [
        ("neither_clock", "clock"),
        ("both_clocks", "clock"),
        ("reading", "reading"),
        ("columns", "clock"),
        ("empty_timestamp", "output_name"),
        ("timezone", "timezone"),
        ("entities", "entity"),
        ("duplicate", "duplicate_source"),
    ],
)
def test_composition_option_and_library_replay_boundary(tmp_path, case, check):
    source = _source(tmp_path / "source.csv")
    output = tmp_path / "output"
    opts = {"timestamp_column": "clock", "timezone": "UTC", "output_timestamp": "clock", "single_series": True}
    args = ["--timestamp-column", "clock", "--timezone", "UTC", "--single-series"]
    sources = [source]
    if case == "neither_clock":
        opts.pop("timestamp_column")
        args = args[2:]
    elif case == "both_clocks":
        opts["date_parts"] = ["year", "month", "day", "hour"]
        args += ["--date-parts", "year,month,day,hour"]
    elif case == "reading":
        opts["timestamp_rule"] = {"format": "%Y", "epoch_unit": "s"}
        args += ["--timestamp-format", "%Y", "--epoch-unit", "s"]
    elif case == "columns":
        opts.pop("timestamp_column")
        opts["date_parts"] = ["year", "year", "day", "hour"]
        args = args[2:] + ["--date-parts", "year,year,day,hour"]
    elif case == "empty_timestamp":
        opts["output_timestamp"] = ""
        args += ["--output-timestamp", ""]
    elif case == "timezone":
        opts["timezone"] = "invalid/zone"
        args[3] = opts["timezone"]
    elif case == "entities":
        opts["sample_id"] = "entity"
        args += ["--sample-id", "entity"]
    else:
        sources.append(source)
    command = ["data", "compose", "--output", output, *[arg for file in sources for arg in ("--input", file)], *args]
    if case == "timezone":
        _cli(command, "TIMEZONE_INVALID", "rerun", 2, {"option": "--timezone", "timezone": opts["timezone"]})
    else:
        _cli(command, "COMPOSITION_OPTIONS_INVALID", "rerun", 2, {"check": check})
    _library(
        lambda: compose_sources(sources, output=output, **opts),
        "COMPOSITION_DECLARATION_INVALID",
        "correct",
        {"check": check},
    )
    assert not output.exists()


def test_missing_composition_sources_is_not_cli_usage_in_library(tmp_path):
    _library(
        lambda: compose_sources([], output=tmp_path / "output", timestamp_column="clock", single_series=True),
        "COMPOSITION_DECLARATION_INVALID",
        "correct",
        {"check": "source_count"},
    )


def test_horizon_boundary(tmp_path):
    source = _source(tmp_path / "source.csv")
    output = tmp_path / "output"
    _cli(
        [
            "data",
            "export-tsfm",
            "--input",
            source,
            "--timestamp",
            "clock",
            "--features",
            "x",
            "--targets",
            "x",
            "--n-pred-steps",
            "0",
            "--output",
            output,
        ],
        "RESOURCE_OPTIONS_INVALID",
        "rerun",
        2,
        {"option": "--n-pred-steps", "actual": 0, "minimum": 1},
    )
    _library(
        lambda: export_tsfm_frames(
            source, output, timestamp_col="clock", feature_columns=["x"], target_features=["x"], n_pred_steps=0
        ),
        "CONTEXT_LENGTH_INVALID",
        "rerun",
        {"field": "n_pred_steps", "actual": 0, "minimum": 1},
    )
    assert not output.exists()


def test_fingerprint_binding_producers(tmp_path, monkeypatch):
    pairs = set()
    source = _source(tmp_path / "source.csv")
    plan = _plan(source)
    changed = copy.deepcopy(plan)
    changed["source"]["sha256"] = "0" * 64
    pairs.add(_library(lambda: validate_ingestion_plan(changed, source), "PLAN_CHANGED", "bound_or_unknown"))
    pairs.add(
        _library(
            lambda: prepare_for_pypots(source, window_size=5, ingestion_plan=plan), "PLAN_OVERRIDE_MISMATCH", "inherit"
        )
    )
    semantics = prepare_feature_semantics({"x": "m"}, ["x"], file_sha256(source))
    _library(
        lambda: validate_semantic_binding(semantics, "0" * 64),
        "DECLARATION_INVALID",
        "recover",
        {"field": "feature_semantics", "check": "units"},
    )
    # The separate recorded-evidence consumer still produces the retained STATE reason.
    pairs.add(
        _library(
            lambda: resolve_covariates({"z": {"role": "known", "kind": "numeric"}}, ["x", "z"], ["x"], saved=True),
            "FEATURE_SEMANTICS_MISMATCH",
            "restore_or_match",
            {"check": "covariates"},
        )
    )
    temporal = create_temporal_plan(source, mode="normalize", roles=ROLES, timezone="UTC")
    assert temporal["status"] == "ready", temporal
    # test_duplicate_policy.py: test_a_text_column_is_told_that_it_cannot_pass_a_temporal_plan
    pairs.add(("PLAN_OVERRIDE_MISMATCH", "not_a_measurement"))
    temporal["producer"]["code_sha256"] = "invalid"
    pairs.add(
        _library(
            lambda: validate_temporal_plan(temporal, source),
            "PRODUCER_IDENTITY_INVALID",
            "recover",
            {"field": "producer"},
        )
    )

    root = tmp_path / "composition"
    compose_sources([source], output=root, timestamp_column="clock", single_series=True)
    data = root / "data.csv"
    saved = json.loads((root / "result.json").read_text())
    original = data.read_bytes()
    data.write_bytes(original + b"\n")
    pairs.add(
        _library(
            lambda: verify_composition(root, data, saved), "ARTIFACT_DIGEST_MISMATCH", "recover", {"path": "data.csv"}
        )
    )
    changed = copy.deepcopy(saved)
    changed["derived_sha256"] = file_sha256(data)
    pairs.add(
        _library(
            lambda: verify_composition(root, data, changed),
            "RESULT_BINDING_MISMATCH",
            "bound",
            {"field": "composition", "check": "rows"},
        )
    )
    # Actual CLI uses the independent worker rather than the in-process verifier.
    _cli(["data", "inspect", "--result", root], "ARTIFACT_DIGEST_MISMATCH", "recover", 1, {"path": "data.csv"})
    run = tmp_path / "run"
    run.mkdir()
    for name in ("plan.json", "a-note.json", "b-note.json", "c-note.json", "d-note.json"):
        (run / name).write_text("{}\n")
    pairs.add(
        _library(
            lambda: check_artifacts(run, {"artifacts": {"plan.json": file_sha256(run / "plan.json")}}),
            "ARTIFACT_DIGEST_MISMATCH",
            "unrecorded",
            {"path": "a-note.json", "check": "unrecorded_file"},
        )
    )
    # Moving the scores of a test away would hide that the test was used.
    (run / "test.json").write_text("{}\n")
    _library(
        lambda: check_artifacts(run, {"artifacts": {"plan.json": file_sha256(run / "plan.json")}}),
        "ARTIFACT_DIGEST_MISMATCH",
        "recover",
        {"path": "test.json", "check": "run_artifact"},
    )
    data.write_bytes(original)
    changed = copy.deepcopy(saved)
    changed["date_parts"] = ["year", "month", "day", "hour"]
    pairs.add(
        _library(
            lambda: verify_composition(root, data, changed),
            "COMPOSITION_RECEIPT_INVALID",
            "restore",
            {"check": "clock"},
        )
    )

    (root / "result.json").write_text(json.dumps(changed))
    _cli(["data", "inspect", "--result", root], "COMPOSITION_RECEIPT_INVALID", "restore", 1, {"check": "clock"})

    _cli(
        [
            "data",
            "plan",
            "--result",
            root,
            "--task",
            "imputation",
            "--features",
            "x",
            "--timestamp",
            "clock",
            "--split-policy",
            "chronological",
            "--window-size",
            "2",
            "--output",
            tmp_path / "handoff",
        ],
        "COMPOSITION_RECEIPT_INVALID",
        "restore",
        1,
        {"check": "clock"},
        separate_output=True,
    )

    # Real sample source fingerprint changes, not a fabricated diagnostic.
    samples = tmp_path / "samples.json"
    values = tmp_path / "values.npy"
    np.save(values, np.arange(48).reshape(24, 2, 1))
    samples.write_text(
        json.dumps({"values": "values.npy", "labels": ["a", "b"] * 12, "split": ["train"] * 20 + ["test"] * 4})
    )
    sample_plan = create_plan(samples, "classification")
    np.save(values, np.arange(48).reshape(24, 2, 1) + 1)
    pairs.add(
        _library(
            lambda: validate_source(samples, sample_plan),
            "SOURCE_CHANGED",
            "bound",
            {"check": "digest", "stage": "samples"},
        )
    )

    # A real read race after the first fingerprint and before publication.
    from ai4ts.data_protocols.preparation import covariates

    read = covariates.pd.read_csv

    def changed_read(*args, **kwargs):
        frame = read(*args, **kwargs)
        source.write_bytes(source.read_bytes() + b"\n")
        return frame

    with monkeypatch.context() as patch:
        patch.setattr(covariates.pd, "read_csv", changed_read)
        pairs.add(
            _library(
                lambda: export_tsfm_frames(
                    source,
                    tmp_path / "export",
                    timestamp_col="clock",
                    feature_columns=["x"],
                    target_features=["x"],
                    n_pred_steps=2,
                ),
                "SOURCE_CHANGED",
                "during_read",
                {"check": "during_read", "stage": "forecast_frames"},
            )
        )
    assert not (tmp_path / "export").exists()
    source = _source(source)
    selected = create_ingestion_plan(
        source,
        "imputation",
        roles=ROLES,
        split_policy="chronological",
        window_size=4,
        time_selection={
            "kind": "observation_index",
            "reason": "Use observation positions",
            "impact_acknowledged": True,
        },
    )
    assert selected["status"] == "ready", selected
    selection = copy.deepcopy(selected["time_selection"])
    selection["sha256"] = "0" * 64
    blocked = create_ingestion_plan(
        source, "imputation", roles=ROLES, split_policy="chronological", window_size=4, time_selection=selection
    )
    assert blocked["status"] == "blocked"
    assert_produced(blocked, REGISTRY, "TIME_SELECTION_MISMATCH", "restore_or_match", details={"field": "digest"})
    pairs.add(("TIME_SELECTION_MISMATCH", "restore_or_match"))
    from ai4ts.derived_sources import result_receipt

    saved = tmp_path / "saved-result"
    saved.mkdir()
    (saved / "result.json").write_text("{")
    pairs.add(_library(lambda: result_receipt(saved), "RESULT_RECEIPT_INVALID", "restore", {"path": "result.json"}))
    (saved / "result.json").write_text('{"schema": "timeseries-future-v2"}')
    pairs.add(_library(lambda: result_receipt(saved), "RESULT_RECEIPT_INVALID", "upgrade", {"path": "result.json"}))
    (saved / "result.json").write_text('{"schema": "other-v2"}')
    assert result_receipt(saved) is None
    from ai4ts.data_protocols import create_reshape_plan, validate_reshape_plan
    from ai4ts.data_protocols.preparation import values

    long = tmp_path / "long.csv"
    long.write_text(
        "time,metric,value\n" + "".join(f"2024-01-01T{h:02d}:00:00Z,x,{-999 if h % 4 == 0 else h}\n" for h in range(12))
    )
    reshape_roles = {"sample_id_col": None, "timestamp_col": "time", "variable_col": "metric", "value_col": "value"}
    with monkeypatch.context() as patch:  # the reader of an earlier version, which read -999 without asking
        patch.setattr(values, "candidate_rules", lambda raw: [])
        legacy = create_reshape_plan(long, roles=reshape_roles, variables=["x"])
    assert legacy["status"] == "ready", legacy
    pairs.add(
        _library(
            lambda: validate_reshape_plan(legacy, long),
            "PLAN_CHANGED",
            "reading_open",
            {"plan_kind": "reshape", "path": "plan.json", "check": "reading", "column": "value"},
        )
    )
    # The plan of an earlier planner, which treated two composed sources as one series without asking.
    from ai4ts.data_protocols.preparation import ingestion_plans

    hours = pd.date_range("2024-01-01", periods=96, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    for index in (0, 1):
        segment = pd.DataFrame({"time": hours[48 * index : 48 * (index + 1)], "x": np.arange(48) % 7})
        segment.to_csv(tmp_path / f"segment-{index}.csv", index=False)
    segments = tmp_path / "segments"
    compose_sources([tmp_path / "segment-0.csv", tmp_path / "segment-1.csv"], timestamp_column="time", output=segments)
    roles = {"timestamp_col": "time", "feature_cols": ["x"], "sample_id_col": None, "label_col": None}
    with monkeypatch.context() as patch:
        patch.setattr(ingestion_plans, "pending", lambda plan, texts, items: None)
        earlier = create_ingestion_plan(
            segments / "data.csv", "imputation", roles=roles, split_policy="chronological", window_size=6,
            temporal_result=segments,
        )  # fmt: skip
    assert earlier["status"] == "ready", earlier
    pairs.add(
        _library(
            lambda: validate_ingestion_plan(earlier, segments / "data.csv"),
            "PLAN_CHANGED",
            "question_open",
            {
                "plan_kind": "ingestion",
                "path": "plan.json",
                "check": "question",
                "question": "SOURCE_SEGMENTS_AMBIGUOUS",
            },
        )
    )
    # The plan of an earlier planner, where an explicit split policy stood in for rows declared as time.
    clockless = tmp_path / "clockless.csv"
    clockless.write_text("x\n" + "".join(f"{i % 7}\n" for i in range(96)))
    original = ingestion_plans.account_columns
    with monkeypatch.context() as patch:
        patch.setattr(ingestion_plans, "account_columns", lambda *a, **k: original(*a, **dict(k, rows_are_time=True)))
        positional = create_ingestion_plan(
            clockless, "imputation", roles={"feature_cols": ["x"]}, split_policy="chronological", window_size=6
        )
    assert positional["status"] == "ready", positional
    pairs.add(
        _library(
            lambda: validate_ingestion_plan(positional, clockless),
            "PLAN_CHANGED",
            "time_open",
            {"plan_kind": "ingestion", "path": "plan.json", "check": "question", "question": "CLOCK_UNDECLARED"},
        )
    )
    assert_producing_coverage(REGISTRY, pairs, ["fingerprints_bindings"])


def test_unit_and_covariate_evidence_contexts():
    _library(
        lambda: prepare_feature_semantics({"units": {"x": "m"}, "origin": "source"}, ["x"], "a" * 64),
        "UNIT_EVIDENCE_MISSING",
        "choice",
        {"field": "source_sha256"},
    )
    _library(
        lambda: resolve_covariates({"z": {"role": "known", "kind": "numeric"}}, ["x", "z"], ["x"]),
        "COVARIATE_EVIDENCE_MISSING",
        "choice",
        {"field": "evidence"},
    )
    _library(
        lambda: resolve_covariates({"z": {"role": "known", "kind": "numeric"}}, ["x", "z"], ["x"], saved=True),
        "FEATURE_SEMANTICS_MISMATCH",
        "restore_or_match",
        {"check": "covariates"},
    )


@pytest.mark.parametrize("kind", ["temporal", "reshape", "merge"])
def test_actual_worker_run_preserves_plan_refusal(tmp_path, kind):
    from ai4ts.data_protocols.tabular.merge import create_merge_plan
    from ai4ts.data_protocols.tabular.reshape import create_reshape_plan

    source = _source(tmp_path / "source.csv")
    if kind == "temporal":
        plan = create_temporal_plan(source, roles=ROLES, mode="normalize", timezone="UTC")
    elif kind == "reshape":
        source.write_text(
            "id,clock,metric,value\n001,2024-01-01T00:00:00Z,x,1\n001,2024-01-01T00:00:00Z,y,2\n001,2024-01-02T00:00:00Z,x,3\n"
        )
        roles = {"sample_id_col": "id", "timestamp_col": "clock", "variable_col": "metric", "value_col": "value"}
        plan = create_reshape_plan(source, roles=roles, variables=["x", "y"])
    else:
        source.write_text("id,clock,x\n001,2024-01-01T00:00:00Z,1\n001,2024-01-02T00:00:00Z,2\n")
        aux = tmp_path / "aux.csv"
        aux.write_text("id,clock,y\n001,2024-01-01T00:00:00Z,3\n001,2024-01-02T00:00:00Z,4\n")
        declarations = [
            {
                "source_id": name,
                "path": str(path),
                "roles": {**ROLES, "sample_id_col": "id", "feature_cols": [feature]},
                "retain_columns": [],
                "drop_columns": [],
            }
            for name, path, feature in (("first", source, "x"), ("second", aux, "y"))
        ]
        plan = create_merge_plan(declarations, join="outer", entity_meaning="Same series")
    assert plan["status"] == "ready", plan
    plan["producer"]["code_sha256"] = "invalid"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    args = ["data", kind, "run", "--plan", plan_path, "--output", tmp_path / "output"]
    if kind != "merge":
        args.extend(["--input", source])
    _cli(args, "PRODUCER_IDENTITY_INVALID", "recover", 1, {"field": "producer"}, separate_output=True)
    assert not (tmp_path / "output/result.json").exists()
    assert not (tmp_path / "output-machine/result.json").exists()


def test_fingerprint_ast_coverage():
    from pathlib import Path

    from tests.round7b_fingerprint_coverage import snapshot
    from tests.test_tsa_cli_reasons import PACKAGE, core, coverage_problems

    actual, required = snapshot(PACKAGE, REGISTRY)
    expected = json.loads(Path(__file__).with_name("round7b_fingerprint_sites.json").read_text())
    assert actual == expected
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "fingerprints_bindings" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path


def test_diagnostic_budget_declaration_vs_replay(tmp_path):
    from ai4ts.data_protocols.profiling.analysis_plans import create_analysis_plan, validate_analysis_plan

    source = _source(tmp_path / "source.csv")
    plan = create_analysis_plan(source, kind="diagnostics", roles=ROLES)
    assert plan["status"] == "ready", plan
    for kind, seconds, check in (("diagnostics", 30, "tier"), ("forecast-baselines", 60, "kind")):
        invalid = create_analysis_plan(source, kind=kind, roles=ROLES, diagnostic_compute_seconds=seconds)
        assert invalid["status"] == "blocked"
        assert_produced(
            invalid,
            REGISTRY,
            "RESOURCE_DECLARATION_INVALID",
            "correct_request",
            details={"parameter": "diagnostic_compute_seconds", "check": check},
        )
        bound = copy.deepcopy(plan)
        bound["request"].update(kind=kind, diagnostic_compute_seconds=seconds)
        _library(lambda bound=bound: validate_analysis_plan(bound, source), "PLAN_CHANGED", "bound_or_unknown")


def test_click_still_owns_required_and_missing_compose_input(tmp_path):
    source = tmp_path / "absent.csv"
    for extra in ([], ["--input", str(source)]):
        args = ["data", "compose", "--output", str(tmp_path / "output"), "--timestamp-column", "clock", *extra]
        human = CliRunner().invoke(cli, args)
        machine = CliRunner().invoke(cli, [*args, "--json"])
        assert human.exit_code == machine.exit_code == 2
        result = json.loads(machine.stdout)
        assert result["diagnostics"][0]["category"] == "USAGE"
        assert not (tmp_path / "output").exists()


def test_recorded_source_missing_is_state(tmp_path):
    from ai4ts.evaluation.receipts import read_run, write_json, write_manifest

    source = _source(tmp_path / "source.csv")
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "plan.json", _plan(source))
    write_json(run / "run.json", {"source": str(source)})
    state = {
        "task": "forecasting",
        "commands": [],
        "identity": {
            "versions": {},
            "device": "cpu",
            "seed": 1,
            "source_sha256": file_sha256(source),
            "plan_sha256": file_sha256(run / "plan.json"),
        },
    }
    write_manifest(run, state, None, [], {})
    source.unlink()
    _library(lambda: read_run(run), "SOURCE_CHANGED", "bound", {"check": "missing", "stage": "run"})
