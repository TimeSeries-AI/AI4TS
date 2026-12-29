"""A chronological split of several series: one pair of cutoff times, windows on one clock, untrained series."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli.main import cli
from ai4ts.data_protocols import create_ingestion_plan, prepare_for_pypots
from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
from ai4ts.data_protocols.preparation.ingestion_preview import render_ingestion_preview
from ai4ts.data_protocols.temporal.plans import create_temporal_plan
from ai4ts.data_protocols.temporal.results import run_temporal_preprocessing
from ai4ts.evaluation.positions import build_positions, forecast_bootstrap_grid

ROLES = {"sample_id_col": "unit", "timestamp_col": "time", "feature_cols": ["level"], "label_col": None}
OPTIONS = {"roles": ROLES, "split_policy": "chronological", "window_size": 12, "horizon": 4, "targets": ["level"]}


def _table(path, *series, step="1h"):
    """SERIES are (name, first step, rows, minutes off the grid) on one clock."""
    frames = []
    for name, first, rows, *minutes in series:
        start = pd.Timestamp("2031-03-01", tz="UTC") + first * pd.Timedelta(step)
        times = pd.date_range(start + pd.Timedelta(minutes=sum(minutes)), periods=rows, freq=step)
        level = np.sin(np.arange(first, first + rows) / 5) + len(name)
        frames.append(pd.DataFrame({"unit": name, "time": times.strftime("%Y-%m-%dT%H:%M:%SZ"), "level": level}))
    pd.concat(frames).to_csv(path, index=False)
    return path


def _plan(path, **options):
    return create_ingestion_plan(path, "forecasting", **{**OPTIONS, **options})


def _times(path, plan):
    clock = pd.to_datetime(pd.read_csv(path)["time"])
    return {role: clock.iloc[rows] for role, rows in plan["split"]["rows"].items()}


def _origins(path, plan, role):
    clock = pd.to_datetime(pd.read_csv(path)["time"])
    registry = build_positions(path, plan, role).registry
    return {
        name: {clock[entry.row_indices[-1]] for entry in registry.entries if entry.original_sample_id == name}
        for name in registry.original_sample_ids
    }


def _prepared(path, plan):
    """Every role through the real preparation, which checks its windows against the plan."""
    train = prepare_for_pypots(path, "forecasting", set_type="train", ingestion_plan=plan, preprocessing="standard-v1")
    options = {"ingestion_plan": plan, "preprocessing": "standard-v1", "task_state": train["task_state"]}
    results = {"train": train}
    for role in ("val", "test", "full"):
        results[role] = prepare_for_pypots(path, "forecasting", set_type=role, **options)
    for result in results.values():
        registry = result["registry"]
        registry.validate_task_binding(path, registry.prediction_binding(), train["task_state"])
    return results


@pytest.mark.parametrize("rows", [60, 101, 137])
def test_series_on_one_clock_keep_the_split_of_each_series(tmp_path, rows):
    path = _table(tmp_path / "t.csv", ("a", 0, rows), ("b", 0, rows), ("c", 0, rows))
    options = {"window_size": 3, "horizon": 1}
    shared, own = _plan(path, **options), _plan(path, split_policy="entity_chronological", **options)
    assert shared["status"] == own["status"] == "ready"
    assert shared["split"]["rows"] == own["split"]["rows"]
    assert shared["preview"] == own["preview"]


def test_no_series_trains_on_a_period_that_another_is_tested_on(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 150, 300))
    times = _times(path, _plan(path, split_policy="entity_chronological"))
    assert times["train"].max() > times["test"].min()  # each series over its own time: the periods overlap

    plan = _plan(path)
    times = _times(path, plan)
    assert times["train"].max() < times["val"].min() <= times["val"].max() < times["test"].min()
    assert plan["split"]["cutoffs"] == {"val": times["val"].min().isoformat(), "test": times["test"].min().isoformat()}
    assert "series_without_windows" not in plan["preview"]["train"]
    assert validate_ingestion_plan(json.loads(json.dumps(plan)), path)
    _prepared(path, plan)


@pytest.mark.parametrize("first", [100, 103, 151])
@pytest.mark.parametrize("policy", ["chronological", "entity_chronological"])
def test_aligned_windows_of_series_that_start_apart_share_one_grid(tmp_path, first, policy):
    path = _table(tmp_path / "t.csv", ("a", 0, 500), ("b", first, 500 - first))
    plan = _plan(path, split_policy=policy, window_stride=5, window_phase="aligned")
    for role in ("val", "test"):
        origins = _origins(path, plan, role)
        hours = {at.timestamp() / 3600 % 5 for times in origins.values() for at in times}
        assert len(hours) == 1
    if policy == "chronological":
        assert origins["a"] == origins["b"]
    forecast_bootstrap_grid(path, plan)
    _prepared(path, plan)


def test_a_series_off_the_grid_is_refused_with_its_fix(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400, 30))
    plan = _plan(path, window_stride=5, window_phase="aligned")
    with pytest.raises(ValueError, match="one time grid") as caught:
        forecast_bootstrap_grid(path, plan)
    assert caught.value.reason == "DEPENDENCE_GRID_INVALID"
    assert "data temporal plan --frequency" in caught.value.fix


# "late" starts after the training cutoff, "brief" shortly before it, "early" ends long before the test.
UNEVEN = (("a", 0, 500), ("b", 0, 500), ("early", 0, 200), ("brief", 385, 115), ("late", 420, 80))


def test_a_series_of_one_row_leaves_the_common_step(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400), ("single", 100, 1))
    plan = _plan(path, untrained_series="leave-out")
    assert {item["regular_step_seconds"] for item in plan["sampling"]} == {3600}
    assert _plan(path, untrained_series="leave-out", window_size="12h")["parameters"]["window_size"] == 12


def test_series_without_a_training_window_are_asked_about(tmp_path):
    path = _table(tmp_path / "t.csv", *UNEVEN)
    args = ["data", "plan", "--input", str(path), "--task", "forecasting", "--sample-id", "unit", "--timestamp", "time",
            "--features", "level", "--target-features", "level", "--split-policy", "chronological", "--window-size", "12",
            "--n-pred-steps", "4", "--json"]  # fmt: skip
    asked = json.loads(CliRunner().invoke(cli, [*args, "--output", str(tmp_path / "asked")]).output)
    assert asked["status"] == "needs_input"
    (question,) = asked["questions"]
    assert question["reason"] == "UNTRAINED_SERIES_UNDECLARED"
    assert "brief, late" in question["question"] and "early" not in question["question"]
    assert [choice["value"] for choice in question["choices"]] == ["test-only", "leave-out"]

    for choice in ("test-only", "leave-out"):
        done = json.loads(
            CliRunner().invoke(cli, [*args, "--untrained-series", choice, "--output", str(tmp_path / choice)]).output
        )
        assert done["status"] == "ok", done
        shared = done["data"]["shared_split"]
        without = {item["role"]: item["series"] for item in shared["without_windows"]}
        assert without["test"] == ["early"]
        assert without.get("train", []) == (["brief", "late"] if choice == "test-only" else [])
        assert shared.get("left_out", []) == (["brief", "late"] if choice == "leave-out" else [])
        preview = (tmp_path / choice / "preview.md").read_text()
        assert "All series share these cutoffs" in preview and "Series without a test window: early." in preview


@pytest.mark.parametrize("phase,stride", [("split", 1), ("aligned", 7)])
def test_the_choice_for_untrained_series_reaches_every_role(tmp_path, phase, stride):
    path = _table(tmp_path / "t.csv", *UNEVEN)
    options = {"window_phase": phase, "window_stride": stride}
    plan = _plan(path, untrained_series="test-only", **options)
    tested = _prepared(path, plan)
    # The evaluation counts the same windows from the same origins, with the history of every tested series.
    assert set(_origins(path, plan, "val")) == {"a", "b"}
    assert set(_origins(path, plan, "test")) == {"a", "b", "brief", "late"}
    assert forecast_bootstrap_grid(path, plan)
    names = {role: set(result["registry"].original_sample_ids) for role, result in tested.items()}
    assert names["train"] == {"a", "b", "early"} and names["test"] == {"a", "b", "brief", "late"}
    assert names["full"] == {"a", "b", "early", "brief", "late"}
    # No row of a series that is only tested reaches what is fitted or selected on.
    assert names["val"] == {"a", "b"}
    history = _plan(path, untrained_series="test-only", **options)["split"]["rows"]["history_only"]
    # Before pandas 3 the default parser can change the last digit, and so the rows that must stay the same.
    frame = pd.read_csv(path, float_precision="round_trip")
    assert set(frame["unit"].iloc[history]) == {"brief", "late"}
    frame.loc[history, "level"] += 10000
    frame.to_csv(path, index=False)
    changed = _prepared(path, _plan(path, untrained_series="test-only", **options))
    assert changed["train"]["task_state"]["scaler_state"] == tested["train"]["task_state"]["scaler_state"]

    plan = _plan(path, untrained_series="leave-out", **options)
    dropped = _prepared(path, plan)
    assert set(dropped["full"]["registry"].original_sample_ids) == {"a", "b", "early"}
    assert plan["split"]["left_out"] == ["brief", "late"]
    assert forecast_bootstrap_grid(path, plan)
    assert set(_origins(path, plan, "test")) == {"a", "b"}
    assert "Series left out of every role" in render_ingestion_preview(plan)


def test_untrained_series_take_covariates_by_the_pooled_training_values(tmp_path):
    path = _table(tmp_path / "t.csv", *UNEVEN)
    frame = pd.read_csv(path)
    frame["load"] = np.arange(len(frame)) % 24 / 24
    frame["mode"] = np.where(np.arange(len(frame)) % 3, "slow", "fast")
    frame["size"] = frame["unit"].map(len).astype(float)
    frame.to_csv(path, index=False)
    evidence = {"origin": "source", "reference": "declared in the test"}
    covariates = {
        "load": {"role": "known", "kind": "numeric", "evidence": evidence},
        "mode": {"role": "past", "kind": "categorical", "evidence": evidence},
        "size": {"role": "static", "kind": "numeric", "evidence": evidence},
    }
    roles = dict(ROLES, feature_cols=["level", *covariates])
    plan = _plan(path, roles=roles, covariates=covariates, untrained_series="test-only")
    train = prepare_for_pypots(path, "forecasting", set_type="train", ingestion_plan=plan)
    for role in ("val", "test"):
        result = prepare_for_pypots(
            path, "forecasting", set_type=role, ingestion_plan=plan, task_state=train["task_state"]
        )
        assert list(result["X"].shape) == plan["preview"][role]["X_shape"]


def test_a_new_time_grid_keeps_the_shared_cutoffs(tmp_path):
    path = _table(tmp_path / "t.csv", *UNEVEN)
    donor = _plan(path, untrained_series="test-only")
    plan = create_temporal_plan(path, "regularize", roles=ROLES, frequency="1h", split_plan=donor)
    assert plan["status"] == "ready", plan["errors"]
    assert run_temporal_preprocessing(path, plan, tmp_path / "grid")["status"] == "success"
    derived = tmp_path / "grid" / "data.csv"
    replanned = create_ingestion_plan(
        derived, "forecasting", temporal_result=str(tmp_path / "grid"), window_size=12, horizon=4, targets=["level"],
        untrained_series="test-only",
    )  # fmt: skip
    assert replanned["split"]["cutoffs"] == donor["split"]["cutoffs"]
    for role, rows in donor["split"]["rows"].items():
        assert sorted(replanned["split"]["rows"][role]) == sorted(rows)

    left = create_temporal_plan(
        path, "regularize", roles=ROLES, frequency="1h", split_plan=_plan(path, untrained_series="leave-out")
    )
    assert left["diagnostics"][0]["reason"] == "SPLIT_POLICY_UNSUPPORTED"


@pytest.mark.parametrize("choice", ["test-only", "leave-out"])
def test_a_validation_period_of_untrained_series_only_is_refused(tmp_path, choice):
    path = _table(tmp_path / "t.csv", ("a", 0, 700), ("b", 750, 300))
    plan = _plan(path, untrained_series=choice)
    assert plan["status"] == "blocked"
    (found,) = plan["diagnostics"]
    assert found["reason"] == "SPLIT_SUPPORT_TOO_SHORT" and found["details"]["role"] == "val"


def test_values_of_untrained_series_do_not_stand_in_for_training_values(tmp_path):
    """The scaler is fitted on the training rows, which hold nothing of a series that is only tested."""
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400), ("late", 300, 100))
    table, rows = pd.read_csv(path), _plan(path, untrained_series="test-only")["split"]["rows"]
    table.loc[rows["train"], "level"] = np.nan
    table.to_csv(path, index=False)
    plan = _plan(path, untrained_series="test-only")
    assert plan["status"] == "blocked"
    (found,) = plan["diagnostics"]
    assert found["reason"] == "SPLIT_SUPPORT_TOO_SHORT" and found["details"]["columns"] == ["level"]


def test_a_series_that_can_train_on_the_new_windows_is_no_longer_only_tested(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400), ("late", 300, 100))
    donor = _plan(path, untrained_series="test-only")
    assert donor["split"]["test_only"] == ["late"]
    grid = create_temporal_plan(path, "regularize", roles=ROLES, frequency="1h", split_plan=donor)
    run_temporal_preprocessing(path, grid, tmp_path / "grid")
    options = {**OPTIONS, "window_size": 2, "horizon": 1}
    source = tmp_path / "grid" / "data.csv"
    plan = create_ingestion_plan(source, "forecasting", temporal_result=str(tmp_path / "grid"), **options)
    assert plan["status"] == "ready" and not {"test_only", "left_out"} & plan["split"].keys()
    assert "late" in set(pd.read_csv(source)["unit"].iloc[plan["split"]["rows"]["train"]])


def test_a_role_that_no_series_fills_is_refused(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 60), ("b", 0, 60))
    plan = _plan(path)
    assert plan["status"] == "blocked"
    assert plan["diagnostics"][0]["reason"] == "SPLIT_SUPPORT_TOO_SHORT"


def test_shared_cutoffs_need_a_clock(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400))
    plan = _plan(path, roles=dict(ROLES, timestamp_col=None), rows_are_time=True)
    assert plan["diagnostics"][0]["reason"] == "SPLIT_POLICY_UNSUPPORTED"
    assert "--timestamp" in plan["diagnostics"][0]["fix"]


@pytest.mark.parametrize("task", ["imputation", "anomaly_detection"])
def test_tasks_with_padded_windows_share_the_cutoffs(tmp_path, task):
    """Any row fills a window here, so only a series without rows misses a role, and nothing is asked."""
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 150, 300), ("late", 385, 60), ("early", 0, 200))
    options = {"roles": ROLES, "window_size": 12}
    if task == "anomaly_detection":
        options["anomaly_rate"] = 0.1
    plan = create_ingestion_plan(path, task, split_policy="chronological", **options)
    assert plan["status"] == "ready", plan
    times = _times(path, plan)
    assert times["train"].max() < times["val"].min() and times["val"].max() < times["test"].min()
    without = {role: facts.get("series_without_windows") for role, facts in plan["preview"].items()}
    assert without.pop("full", None) is None
    assert without == {"train": ["late"], "val": ["early", "late"], "test": ["early"]}
    state = {}
    for role in ("train", "val", "test", *(("full",) if task == "imputation" else ())):
        result = prepare_for_pypots(
            path, task, set_type=role, ingestion_plan=plan, preprocessing="standard-v1", **state
        )
        assert len(result["X"]) == plan["preview"][role]["windows"]
        present = {"a", "b", "late", "early"} - set(without.get(role) or ())
        assert {entry.original_sample_id for entry in result["registry"].entries} == present
        if role == "train":
            key = "scaler_state" if task == "imputation" else "task_state"
            state = {key: result[key]}
    refused = create_ingestion_plan(path, task, split_policy="chronological", untrained_series="leave-out", **options)
    assert refused["diagnostics"][0]["reason"] == "PLAN_OPTIONS_INVALID"


def test_an_imputation_is_scored_on_the_shared_test_period(tmp_path):
    from ai4ts.evaluation.imputation import build_positions as imputed_positions
    from ai4ts.evaluation.imputation import prepare_training
    from ai4ts.evaluation.imputation_bootstrap import plan_bootstrap

    path = _table(tmp_path / "t.csv", ("a", 0, 500), ("new", 450, 50))
    plan = create_ingestion_plan(
        path, "imputation", roles=ROLES, split_policy="chronological", window_size=12, missing_rate=0.2
    )
    assert plan["preview"]["train"]["series_without_windows"] == ["new"]
    training, _ = prepare_training(path, plan)
    assert set(training.entities) == {"a"}
    positions, _ = imputed_positions(path, plan, "test")
    assert set(positions.frame["entity"]) == {"a", "new"}
    assert set(positions.frame["time_row"]) <= set(plan["split"]["rows"]["test"])
    settings, _ = plan_bootstrap(path, plan, replicates=200, block=2, seed=0)
    assert settings["replicates"] == 200


def test_the_untrained_choice_belongs_to_a_shared_split(tmp_path):
    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 0, 400))
    for options in (
        {"split_policy": "entity_chronological", "untrained_series": "test-only"},
        {"untrained_series": "x"},
    ):
        plan = _plan(path, **options)
        assert plan["diagnostics"][0]["reason"] == "PLAN_OPTIONS_INVALID"
    assert _plan(path, untrained_series="leave-out")["status"] == "ready"  # nothing to leave out


def test_tampered_roles_that_overlap_in_time_are_refused(tmp_path):
    from ai4ts.data_protocols.preparation.source_splits import validate_source_split

    path = _table(tmp_path / "t.csv", ("a", 0, 400), ("b", 150, 300))
    shared, own = _plan(path)["split"], _plan(path, split_policy="entity_chronological")["split"]
    frame = pd.read_csv(path)
    with pytest.raises(ValueError, match="overlaps in time") as caught:
        validate_source_split(frame, ROLES, dict(shared, rows=own["rows"]), "forecasting", set_type="full", strict=True)
    assert caught.value.reason == "SPLIT_ISOLATION_INVALID"
