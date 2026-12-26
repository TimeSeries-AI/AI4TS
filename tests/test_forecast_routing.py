"""Forecast input order, lead availability and training-only categorical encoding."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols import (
    WindowRegistry,
    create_ingestion_plan,
    prepare_for_pypots,
)
from ai4ts.data_protocols.forecast_inputs import prepare_live_future
from ai4ts.data_protocols.preprocessing import transform_targets
from ai4ts.data_protocols.registry import file_sha256
from ai4ts.data_protocols.task_data import export_forecasts


def declaration(role, kind):
    return {"role": role, "kind": kind, "evidence": {"origin": "user-confirmed", "reference": "Fixture"}}


def test_live_future_groups_multiple_entities(tmp_path):
    times = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    history = pd.DataFrame(
        {
            "id": ["a", "a", "b", "b"],
            "time": times[[0, 1, 0, 1]],
            "y": [1, 2, 3, 4],
            "promo": [0, 0, 1, 1],
        }
    )
    future, source = tmp_path / "future.csv", tmp_path / "history.csv"
    history.to_csv(source, index=False)
    pd.DataFrame({"id": ["b", "a", "a", "b"], "time": times[[3, 3, 2, 2]], "promo": [22, 12, 11, 21]}).to_csv(
        future, index=False
    )
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["y", "promo"]}
    groups, binding = prepare_live_future(
        history, roles, ["y"], 2, {"promo": declaration("known", "numeric")}, future, "D", history_csv=source
    )
    assert list(groups) == ["a", "b"]
    assert pd.to_numeric(groups["a"]["promo"]).tolist() == [11, 12]
    assert pd.to_numeric(groups["b"]["promo"]).tolist() == [21, 22]
    assert binding == {
        "source_sha256": file_sha256(future),
        "timestamps": {entity: [time.isoformat() for time in times[2:]] for entity in ("a", "b")},
    }


def test_a_live_future_may_hold_the_entities_that_the_caller_leaves_out(tmp_path):
    """The user makes one future table for the whole source; a series too short to forecast is no fault of it."""
    times = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    history = pd.DataFrame({"id": ["a", "a", "b"], "time": times[[0, 1, 1]], "y": [1, 2, 3], "promo": [0, 0, 1]})
    future, source = tmp_path / "future.csv", tmp_path / "history.csv"
    history.to_csv(source, index=False)
    pd.DataFrame({"id": ["a", "a", "b", "b"], "time": times[[2, 3, 2, 3]], "promo": [11, 12, 21, 22]}).to_csv(
        future, index=False
    )
    roles = {"sample_id_col": "id", "timestamp_col": "time", "feature_cols": ["y", "promo"]}
    arguments = (history[history.id == "a"], roles, ["y"], 2, {"promo": declaration("known", "numeric")}, future, "D")
    groups, _ = prepare_live_future(*arguments, history_csv=source, left_out={"b"})
    assert list(groups) == ["a"]
    assert pd.to_numeric(groups["a"]["promo"]).tolist() == [11, 12]
    with pytest.raises(ValueError, match=r"1 extra \(b\)"):
        prepare_live_future(*arguments, history_csv=source)


@pytest.mark.parametrize(("preprocessing", "frequency"), [(None, "D"), ("standard-v1", "D"), (None, "MS")])
def test_lead_never_uses_values_after_origin_plus_horizon(tmp_path, preprocessing, frequency):
    dates = pd.date_range("2024-01-01", periods=33, freq=frequency)
    history, future = tmp_path / "history.csv", tmp_path / "future.csv"
    frame = pd.DataFrame(
        {
            "time": dates[:30],
            "past": np.arange(30) + 100,
            "promo": np.arange(30) + 1000,
            "units": np.arange(30) * 10,
            "revenue": np.arange(30) + 400,
            "capacity": 12.0,
        }
    )
    frame.to_csv(history, index=False)
    pd.DataFrame({"time": dates[30:], "promo": np.arange(30, 33) + 1000}).to_csv(future, index=False)
    rows = {"train": list(range(10)), "val": list(range(10, 20)), "test": list(range(20, 30))}
    options = {
        "task": "forecasting",
        "window_size": 4,
        "n_pred_steps": 3,
        "target_features": ["revenue", "units"],
        "schema_mapping": {"timestamp_col": "time", "feature_cols": list(frame.columns[1:])},
        "covariates": {"promo": declaration("known", "numeric"), "capacity": declaration("static", "numeric")},
        "feature_units": {"promo": "count"},
        "split_info": {"rows": rows},
        "missing_rate": 0,
        "preprocessing": preprocessing,
        "allow_irregular": frequency == "MS",
    }
    train = prepare_for_pypots(history, row_indices=rows["train"], **options)
    state = train["task_state"]
    outcomes = [train] + [
        prepare_for_pypots(history, row_indices=rows[role], set_type=role, task_state=state, **options)
        for role in ("val", "test")
    ]
    full = prepare_for_pypots(
        history, set_type="full", task_state=state, future_csv=future, frequency=frequency, **options
    )
    for result in [*outcomes, full]:
        reg = WindowRegistry.from_dict(result["registry"].to_dict())
        assert reg.feature_columns == ["revenue", "units", "past", "promo@lead", "capacity"]
        assert reg.column_roles["feature_cols"] == list(frame.columns[1:])
        reg.validate_task_binding(history, reg.prediction_binding(), state)
        for entry in reg.entries:
            x = result["X"][entry.window_id]
            if preprocessing:
                x = transform_targets(
                    x, state["scaler_state"], ["revenue", "units", "past", "promo", "capacity"], inverse=True
                )
            source_rows = np.asarray(entry.row_indices)
            np.testing.assert_allclose(x[:, :3], frame.loc[source_rows, ["revenue", "units", "past"]])
            np.testing.assert_allclose(x[:, 3], 1000 + source_rows + 3)
            np.testing.assert_allclose(
                x[-3:, 3], 1000 + np.arange(entry.forecast_origin + 1, entry.forecast_origin + 4)
            )
            assert np.isclose(max(x[:, 3] - 1000), entry.forecast_origin + 3, rtol=0, atol=1e-9)
            assert np.all(x[:, 4] == 12)
    assert np.isnan(full["X_pred"][-1]).all() and not full["X_pred_valid_mask"][-1].any()
    reg = full["registry"]
    assert reg.split_info["future_covariates"]["source_sha256"] == file_sha256(future)
    predictions = np.broadcast_to([91, 24], full["X_pred"].shape)
    if preprocessing:
        predictions = transform_targets(predictions, state["scaler_state"], options["target_features"])
    table = export_forecasts(predictions, reg, history, reg.prediction_binding(), state)
    assert table.iloc[-6:].target.tolist() == ["revenue", "units"] * 3
    np.testing.assert_allclose(table.iloc[-6:].prediction, [91, 24] * 3)
    assert table.time_basis.eq("regular_timestamp").all()
    assert not table.iloc[-6:].evaluated.any()
    times = dates[30:].tz_localize("UTC").repeat(2)
    assert pd.to_datetime(table.iloc[-6:].target_time, utc=True).tolist() == times.tolist()
    assert table.iloc[:2].truth.tolist() == [404, 40]
    with pytest.raises(ValueError, match="future"):
        prepare_for_pypots(history, set_type="full", task_state=state, **options)
    with pytest.raises(ValueError, match="future"):
        prepare_for_pypots(history, row_indices=rows["train"], future_csv=future, **options)
    pd.DataFrame({"time": dates[30:] + pd.Timedelta(days=1), "promo": [1030, 1031, 1032]}).to_csv(future, index=False)
    with pytest.raises(ValueError, match="continue"):
        prepare_for_pypots(
            history, set_type="full", task_state=state, future_csv=future, frequency=frequency, **options
        )
    with pytest.raises(ValueError, match="contiguous"):
        prepare_for_pypots(history, row_indices=[*range(5), *range(6, 10)], **dict(options, split_info=None))
    with pytest.raises(ValueError, match="window.*horizon"):
        prepare_for_pypots(history, row_indices=rows["train"], **dict(options, window_size=2))


@pytest.mark.parametrize(("targets", "preprocessing"), [(["y"], None), (["z", "y"], None), (["z", "y"], "standard-v1")])
def test_categorical_encoding_per_target_uses_only_training_rows(tmp_path, targets, preprocessing):
    history, held_out = tmp_path / "history.csv", tmp_path / "held.csv"
    train_data = pd.DataFrame(
        {
            "id": ["a"] * 4 + ["b"] * 6,
            "tag": ["001", "001", None, "NA"] + ["001"] * 6,
            "y": [2, 6, 8, 4] + [10] * 6,
            "z": [20, 40, 80, 60] + [100] * 6,
        }
    )
    eval_data = pd.DataFrame(
        {
            "id": ["a"] * 4 + ["new"] * 4,
            "tag": ["001", None, "unseen", "NA"] * 2,
            "y": [900] * 8,
            "z": [999] * 8,
        }
    )
    pd.concat([train_data, eval_data]).to_csv(history, index=False)
    eval_data.to_csv(held_out, index=False)
    options = {
        "task": "forecasting",
        "window_size": 3,
        "n_pred_steps": 1,
        "target_features": targets,
        "missing_rate": 0,
        "schema_mapping": {"sample_id_col": "id", "feature_cols": ["tag", "y", "z"]},
        "covariates": {"tag": declaration("known", "categorical")},
        "preprocessing": preprocessing,
    }
    train = prepare_for_pypots(history, row_indices=list(range(len(train_data))), **options)
    state = json.loads(json.dumps(train["task_state"], allow_nan=False))
    features = targets + [f"tag@te:{target}" for target in targets] + [c for c in ("y", "z") if c not in targets]
    assert train["registry"].feature_columns == features
    entity = {"y": [13 / 3, 13 / 2, 5], "z": [110 / 3, 130 / 2, 50]}
    global_means = {"y": 8.0, "z": 80.0}
    if preprocessing:
        assert state["scaler_state"]["feature_columns"] == ["y", "z"]
    for role in ("val", "test", "full"):
        result = prepare_for_pypots(
            held_out, task="forecasting", set_type=role, task_state=state, preprocessing=preprocessing, missing_rate=0
        )
        assert result["task_state"] == state
        reg = result["registry"]
        assert reg.feature_columns == features
        reg.validate_task_binding(held_out, reg.prediction_binding(), state)
        for sid, expected in (("a", entity), ("new", {t: [global_means[t]] * 3 for t in targets})):
            entry = reg.get_entries_for_sample(sid)[0]
            encoded = result["X"][entry.window_id, :, len(targets) : 2 * len(targets)]
            if preprocessing:
                encoded = transform_targets(encoded, state["scaler_state"], targets, inverse=True)
            np.testing.assert_allclose(
                encoded,
                np.array([expected[target] for target in targets]).T,
            )
        if role == "full":
            entry = reg.get_entries_for_sample("a")[-1]
            encoded = result["X"][entry.window_id, -1, len(targets) : 2 * len(targets)]
            if preprocessing:
                encoded = transform_targets(encoded, state["scaler_state"], targets, inverse=True)
            literal_na = {"y": 4.5, "z": 55}
            np.testing.assert_allclose(encoded, [literal_na[target] for target in targets])
    changed = copy.deepcopy(state)
    changed["categorical_encoding"][targets[0]]["global_mean"] += 1
    with pytest.raises(ValueError, match="binding"):
        reg.validate_task_binding(held_out, reg.prediction_binding(), changed)


@pytest.mark.parametrize(("kind", "value", "conflict"), [("numeric", 8, 9), ("categorical", "east", "west")])
def test_static_broadcast_does_not_read_beyond_origin(tmp_path, kind, value, conflict):
    history = tmp_path / "history.csv"
    pd.DataFrame({"y": range(7), "capacity": [np.nan] * 4 + [value, np.nan, value]}).to_csv(history, index=False)
    options = {
        "task": "forecasting",
        "window_size": 2,
        "n_pred_steps": 1,
        "target_features": ["y"],
        "covariates": {"capacity": declaration("static", kind)},
        "missing_rate": 0,
    }
    result = prepare_for_pypots(history, **options)
    capacity = result["X"][:, :, 1]
    if kind == "numeric":
        assert np.isnan(capacity[:3]).all()
        np.testing.assert_array_equal(capacity[3:], 8)
    else:
        np.testing.assert_allclose(capacity[:3], 14 / 6)
        np.testing.assert_allclose(capacity[3:], 13 / 3)
    pd.DataFrame({"y": range(7), "capacity": [value] * 6 + [conflict]}).to_csv(history, index=False)
    with pytest.raises(ValueError, match="Static covariate"):
        prepare_for_pypots(history, row_indices=list(range(6)), **options)


def test_forecast_routing_preserves_ingestion_plan_window_mapping(tmp_path):
    path = tmp_path / "source.csv"
    pd.DataFrame({"flag": ["red", "blue"] * 20, "y": range(40), "z": np.arange(40) * 10}).to_csv(path, index=False)
    roles = {"sample_id_col": None, "timestamp_col": None, "label_col": None, "feature_cols": ["flag", "y", "z"]}
    plan = create_ingestion_plan(
        path,
        "forecasting",
        roles=roles,
        split_policy="row_order",
        window_size=2,
        horizon=1,
        targets=["z", "y"],
        missing_rate=0,
        covariates={"flag": declaration("past", "categorical")},
    )
    assert plan["status"] == "ready", plan
    result = prepare_for_pypots(
        path,
        task="forecasting",
        missing_rate=0,
        ingestion_plan=plan,
    )
    assert result["registry"].feature_columns == ["z", "y", "flag@te:z", "flag@te:y"]
    assert list(result["X"].shape) == plan["preview"]["train"]["X_shape"]
    assert result["X"].shape[-1] == 4
    with pytest.raises(ValueError, match="Plan/covariate override"):
        prepare_for_pypots(path, task="forecasting", missing_rate=0, ingestion_plan=plan, covariates={})


def test_short_sample_is_rejected_before_compiling_leads(tmp_path, monkeypatch):
    from ai4ts.data_protocols import task_data

    history = tmp_path / "history.csv"
    pd.DataFrame({"y": range(6), "promo": range(6)}).to_csv(history, index=False)
    monkeypatch.setattr(task_data, "forecast_sample", lambda *args: pytest.fail("compiled before checking the window"))
    with pytest.raises(ValueError, match="Sample too short"):
        prepare_for_pypots(
            history,
            task="forecasting",
            window_size=10**9,
            n_pred_steps=10**9,
            target_features=["y"],
            covariates={"promo": declaration("known", "numeric")},
        )


@pytest.mark.parametrize("spelling", ["", "NaN", "NA", "null", "None"])
def test_a_live_future_reads_the_standard_missing_spellings_as_missing(tmp_path, spelling):
    """One value reader (A5): a known covariate's live future reads every standard missing spelling as missing."""
    times = pd.date_range("2024-01-01", periods=33, freq="h")
    history, future = tmp_path / "history.csv", tmp_path / "future.csv"
    pd.DataFrame({"time": times[:30], "y": np.arange(30) + 100, "k": np.arange(30) + 1000}).to_csv(history, index=False)
    pd.DataFrame({"time": times[30:], "k": [spelling, "102", "103"]}).to_csv(future, index=False)
    evidence = {"origin": "user-confirmed", "reference": "Schedule"}
    options = {
        "task": "forecasting",
        "window_size": 4,
        "n_pred_steps": 3,
        "target_features": ["y"],
        "schema_mapping": {"timestamp_col": "time", "feature_cols": ["y", "k"]},
        "covariates": {"k": {"role": "known", "kind": "numeric", "evidence": evidence}},
        "split_info": {"rows": {"train": list(range(10)), "val": list(range(10, 20)), "test": list(range(20, 30))}},
        "missing_rate": 0,
    }
    train = prepare_for_pypots(history, row_indices=list(range(10)), **options)
    full = prepare_for_pypots(
        history, set_type="full", task_state=train["task_state"], future_csv=future, frequency="h", **options
    )
    np.testing.assert_array_equal(full["X"][-1][1:, 1], [np.nan, 102, 103])


def compose(tmp_path, name, header, rows, *options):
    """A composition of ROWS under HEADER, single series, in Asia/Shanghai: its data.csv."""
    from click.testing import CliRunner

    from ai4ts.cli import cli

    source = tmp_path / f"{name}.csv"
    source.write_text(header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows))
    argv = ["data", "compose", "--input", str(source), "--timestamp-column", "time", "--timezone", "Asia/Shanghai",
            "--single-series", *options, "--output", str(tmp_path / name), "--json"]  # fmt: skip
    reply = CliRunner().invoke(cli, argv)
    assert reply.exit_code == 0, reply.output
    return tmp_path / name / "data.csv"


LOCAL = pd.date_range("2024-01-01", periods=38, freq="h").strftime("%Y-%m-%dT%H:%M:%S")
HORIZON = 8  # long enough for a repeated code to stand out from the future's bulk
ROLES = {"sample_id_col": None, "timestamp_col": "time", "feature_cols": ["y", "k"]}
KNOWN = {"k": declaration("known", "numeric")}


def live_future(history_csv, future, plan=None):
    history = pd.read_csv(history_csv, dtype=str, keep_default_na=False)
    return prepare_live_future(history, ROLES, ["y"], HORIZON, KNOWN, future, "h", history_csv=history_csv, plan=plan)


@pytest.fixture
def composed(tmp_path):
    """A history whose clock was local time in Asia/Shanghai and whose k recorded -999 as missing."""
    rows = [(time, i, -999 if i == 4 else 1000 + i) for i, time in enumerate(LOCAL[:30])]
    return compose(tmp_path, "history", "time,y,k", rows, "--reading", "k", '{"missing": ["-999"]}')


def write_future(path, times, codes):
    path.write_text("time,k\n" + "".join(f"{time},{k}\n" for time, k in zip(times, codes, strict=True)))
    return path


def read_k(part):
    return part["k"].replace("", np.nan).astype(float).tolist()


SEEN = ["1030", "-999", "1032", "-999", "1034", "-999", "1036", "1037"]  # the code the history recorded, repeated
UNSEEN = ["1030", "-9999", "1032", "-9999", "1034", "-9999", "1036", "1037"]


def test_a_live_future_inherits_the_readings_the_history_recorded(tmp_path, composed):
    """Recorded once, applied everywhere (A1): the history's zone reads naive times and its codes read as missing."""
    groups, binding = live_future(composed, write_future(tmp_path / "future.csv", LOCAL[30:], SEEN))
    (part,) = groups.values()
    assert read_k(part) == pytest.approx([1030, np.nan, 1032, np.nan, 1034, np.nan, 1036, 1037], nan_ok=True)
    utc = pd.date_range("2024-01-01T22:00", periods=HORIZON, freq="h", tz="UTC")
    assert list(binding["timestamps"].values()) == [[time.isoformat() for time in utc]]
    once = ["1030", "-999", *SEEN[2:]]  # too rare to be asked about, and still read by the recorded reading
    (part,) = live_future(composed, write_future(tmp_path / "future.csv", LOCAL[30:], once))[0].values()
    assert np.isnan(read_k(part)[1])


@pytest.mark.parametrize(
    ("times", "codes", "column"),
    [
        (LOCAL[30:], UNSEEN, "k"),  # a code the history never saw is not read by the history's reading
        (pd.date_range("2024-01-02 06:00", periods=HORIZON, freq="h").strftime("%d/%m/%Y %H:%M"), SEEN, "time"),
    ],
    ids=["unseen-code", "another-clock-format"],
)
def test_a_live_future_reading_the_history_did_not_record_is_refused(tmp_path, composed, times, codes, column):
    from ai4ts.tsa_cli_core import from_error
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    future = write_future(tmp_path / "future.csv", times, codes)
    with pytest.raises(ValueError) as caught:
        live_future(composed, future)
    document = from_error(caught.value, "ai4ts-cli")
    assert_produced(document, REGISTRY, "FUTURE_TABLE_MISMATCH", "reading_open")
    assert document["details"]["columns"] == [column] and str(future) in str(caught.value)


def test_a_naive_live_future_is_refused_when_the_history_recorded_instants(tmp_path):
    history = tmp_path / "history.csv"
    utc = pd.date_range("2024-01-01", periods=38, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    history.write_text("time,y,k\n" + "".join(f"{time},{i},{i}\n" for i, time in enumerate(utc[:30])))
    with pytest.raises(ValueError, match="needs a reading of 'time'"):
        live_future(history, write_future(tmp_path / "future.csv", LOCAL[30:], ["1"] * HORIZON))
    (part,) = live_future(history, write_future(tmp_path / "future.csv", utc[30:], ["1"] * HORIZON))[0].values()
    assert part["k"].tolist() == ["1"] * HORIZON


def test_a_composed_live_future_is_handed_over_as_it_recorded(tmp_path, composed):
    """The fix the refusal names: the future composed with its own reading is verified and read as it recorded."""
    rows = zip(LOCAL[30:], UNSEEN)
    future = compose(tmp_path, "future", "time,k", rows, "--reading", "k", '{"missing": ["-9999"]}')
    (part,) = live_future(composed, future)[0].values()
    assert read_k(part) == pytest.approx([1030, np.nan, 1032, np.nan, 1034, np.nan, 1036, 1037], nan_ok=True)


@pytest.mark.parametrize(
    ("column", "reason"), [("z", "FUTURE_TABLE_MISMATCH"), ("y", "HELDOUT_READING_UNSAFE")], ids=["extra", "target"]
)
def test_a_future_whose_columns_are_refused_keeps_that_refusal_before_its_readings(tmp_path, composed, column, reason):
    from ai4ts.tsa_cli_core import from_error

    future = tmp_path / "future.csv"
    future.write_text(f"time,k,{column}\n" + "".join(f"{time},{k},1\n" for time, k in zip(LOCAL[30:], UNSEEN)))
    with pytest.raises(ValueError) as caught:
        live_future(composed, future)
    assert from_error(caught.value, "ai4ts-cli")["reason"] == reason


def test_a_finished_history_is_read_through_its_plan_without_its_original_sources(tmp_path, composed):
    """The plan verified the composition once; delivery checks its digests and never replays moved sources."""
    from ai4ts.tsa_cli_core import from_error

    root = composed.parent
    plan = {
        "temporal_result": {
            "path": str(root),
            "result_sha256": file_sha256(root / "result.json"),
            "derived_sha256": file_sha256(composed),
        }
    }
    (tmp_path / "history.csv").rename(tmp_path / "history-moved.csv")
    future = write_future(tmp_path / "future.csv", LOCAL[30:], SEEN)
    (part,) = live_future(composed, future, plan)[0].values()
    assert read_k(part) == pytest.approx([1030, np.nan, 1032, np.nan, 1034, np.nan, 1036, 1037], nan_ok=True)
    with pytest.raises(ValueError) as caught:  # without the plan, the composition is verified by replay
        live_future(composed, future)
    assert from_error(caught.value, "ai4ts-cli")["reason"] == "SOURCE_PATH_UNSAFE"
    (root / "result.json").write_text((root / "result.json").read_text().replace('"-999"', '"-9999"'))
    with pytest.raises(ValueError) as caught:
        live_future(composed, future, plan)
    assert from_error(caught.value, "ai4ts-cli")["reason"] == "RESULT_BINDING_MISMATCH"


@pytest.mark.parametrize("receipt", ["changed", "malformed", "not-an-object"])
@pytest.mark.parametrize("kind", ["original", "saved"])
def test_a_history_receipt_its_plan_did_not_verify_is_refused_before_it_is_read(tmp_path, composed, kind, receipt):
    """Whatever the future is, the history is read only as its plan verified it: a changed receipt is a STATE refusal."""
    from ai4ts.tsa_cli_core import from_error

    root = composed.parent
    plan = {
        "temporal_result": {
            "path": str(root),
            "result_sha256": file_sha256(root / "result.json"),
            "derived_sha256": file_sha256(composed),
        }
    }
    if kind == "saved":
        future = compose(tmp_path, "future", "time,k", zip(LOCAL[30:], SEEN), "--reading", "k", '{"missing": ["-999"]}')
    else:
        future = write_future(tmp_path / "future.csv", LOCAL[30:], SEEN)
    live_future(composed, future, plan)
    text = (root / "result.json").read_text()
    changed = {"changed": text.replace('"Asia/Shanghai"', '"UTC"'), "malformed": "{", "not-an-object": "[]"}[receipt]
    (root / "result.json").write_text(changed)
    with pytest.raises(ValueError) as caught:
        live_future(composed, future, plan)
    document = from_error(caught.value, "ai4ts-cli")
    assert (document["reason"], document["category"]) == ("RESULT_BINDING_MISMATCH", "STATE")


def test_an_exported_future_inherits_the_history_readings_and_asks_what_stays_open(tmp_path, composed):
    """data export-tsfm reads an original future as the live future does; only what stays open is asked."""
    from ai4ts.data_protocols import export_tsfm_frames
    from ai4ts.data_protocols.contracts.entries import Clarification
    from ai4ts.tsa_cli_core import from_error
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    def export(history, name, times, codes):
        future = write_future(tmp_path / f"{name}.csv", times, codes)
        options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}
        export_tsfm_frames(
            history,
            tmp_path / name,
            **options,
            n_pred_steps=HORIZON,
            covariates=KNOWN,
            future_csv=future,
            frequency="h",
        )
        return pd.read_csv(tmp_path / name / "future.csv", keep_default_na=False)

    # Naive local times are read in the composition's zone, and the code it recorded reads as missing.
    exported = export(composed, "seen", LOCAL[30:], SEEN)
    assert exported["time"].iloc[0] == "2024-01-01 22:00:00+00:00"
    assert exported["k"].tolist() == ["1030", "", "1032", "", "1034", "", "1036", "1037"]
    # A code the history never saw is asked about, with an answer that composes the future table.
    with pytest.raises(Clarification) as asked:
        export(composed, "unseen", LOCAL[30:], UNSEEN)
    assert [(item["reason"], item["details"]["column"]) for item in asked.value.questions] == [
        ("VALUE_READING_UNDECLARED", "k")
    ]
    # No question reads naive times against a history that recorded instants: they are refused, as for the live future.
    history = tmp_path / "history.csv"
    utc = pd.date_range("2024-01-01", periods=38, freq="h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    history.write_text("time,y,k\n" + "".join(f"{time},{i},{i}\n" for i, time in enumerate(utc[:30])))
    with pytest.raises(ValueError) as caught:
        export(history, "naive", LOCAL[30:], ["1"] * HORIZON)
    assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "FUTURE_TABLE_MISMATCH", "reading_open")
    assert export(history, "aware", utc[30:], ["1"] * HORIZON)["time"].iloc[0] == "2024-01-02 06:00:00+00:00"


def test_an_exported_future_keeps_the_checks_and_questions_its_inheritance_cannot_answer(tmp_path):
    """A recorded clock format is inherited only where it reads the future's clock, and inherited readings are applied
    only after the tables' columns and open readings are checked."""
    from ai4ts.data_protocols import export_tsfm_frames
    from ai4ts.data_protocols.contracts.entries import Clarification

    def outcome(history, name, header, rows):
        future = tmp_path / f"{name}.csv"
        future.write_text(header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows))
        options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}
        try:
            export_tsfm_frames(
                history, tmp_path / name, **options, n_pred_steps=HORIZON, covariates=KNOWN, future_csv=future
            )
        except Clarification as error:
            return [(item["reason"], item["details"].get("source")) for item in error.questions]
        except ValueError as error:
            return error.reason
        return pd.read_csv(tmp_path / name / "future.csv")["time"].iloc[0]

    written = "%d-%b-%Y %H:%M"
    rows = [(time, i, 1000 + i) for i, time in enumerate(pd.to_datetime(LOCAL[:30]).strftime(written))]
    formatted = compose(tmp_path, "formatted", "time,y,k", rows, "--timestamp-format", written)
    utc = pd.date_range("2024-01-01T22:00", periods=HORIZON, freq="h").strftime("%Y-%m-%dT%H:%M:%SZ")
    other = pd.to_datetime(LOCAL[30:]).strftime("%Y/%m/%d %H:%M")
    codes = [1030 + i for i in range(HORIZON)]
    # Aligned instants need no recorded format; another format is asked about, as without inheritance.
    assert outcome(formatted, "instants", "time,k", zip(utc, codes)) == "2024-01-01 22:00:00+00:00"
    assert outcome(formatted, "other", "time,k", zip(other, codes)) == [("TIMESTAMP_FORMAT_UNDECLARED", "--future")]
    (part,) = live_future(formatted, write_future(tmp_path / "live.csv", utc, map(str, codes)))[0].values()
    assert read_k(part) == codes
    # Refusals of the future's columns and the history's own questions come before a naive clock is refused.
    aware = pd.date_range("2024-01-01", periods=30, freq="h").strftime("%Y-%m-%dT%H:%M:%S+00:00")
    raw = tmp_path / "raw.csv"
    raw.write_text("time,y,k\n" + "".join(f"{time},{i},{1000 + i}\n" for i, time in enumerate(aware)))
    naive = pd.date_range("2024-01-02 06:00", periods=HORIZON, freq="h").strftime("%Y-%m-%dT%H:%M:%S")
    assert outcome(raw, "target", "time,k,y", zip(naive, codes, codes)) == "HELDOUT_READING_UNSAFE"
    assert outcome(raw, "extra", "time,k,z", zip(naive, codes, codes)) == "FUTURE_TABLE_MISMATCH"
    coded = tmp_path / "coded.csv"
    coded.write_text("time,y,k\n" + "".join(f"{t},{i},{-999 if i % 5 == 0 else i}\n" for i, t in enumerate(aware)))
    assert outcome(coded, "history", "time,k", zip([*naive[:-1], "later"], codes)) == [
        ("VALUE_READING_UNDECLARED", None)
    ]
    clockless = tmp_path / "clockless.csv"
    clockless.write_text(raw.read_text().replace("time,", "when,", 1))
    assert outcome(clockless, "clockless", "time,k", zip(naive, codes)) == "SOURCE_COLUMNS_MISSING"


def test_a_recorded_clock_format_reads_future_cells_written_with_different_offsets(tmp_path):
    """The format is kept when it reads every cell on its own, as it is applied, even when the column mixes offsets."""
    from ai4ts.data_protocols import export_tsfm_frames

    written = "%d-%b-%Y %H:%M %z"
    utc = pd.date_range("2024-01-01", periods=30 + HORIZON, freq="h", tz="UTC")
    rows = [(time.strftime(written), i, 1000 + i) for i, time in enumerate(utc[:30])]
    history = compose(tmp_path, "history", "time,y,k", rows, "--timestamp-format", written)
    mixed = [time.tz_convert("Asia/Kolkata" if i % 2 else "UTC").strftime(written) for i, time in enumerate(utc[30:])]
    assert {cell[-5:] for cell in mixed} == {"+0000", "+0530"}
    codes = [str(1030 + i) for i in range(HORIZON)]
    future = write_future(tmp_path / "future.csv", mixed, codes)
    options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}
    export_tsfm_frames(history, tmp_path / "out", **options, n_pred_steps=HORIZON, covariates=KNOWN, future_csv=future)
    exported = pd.read_csv(tmp_path / "out" / "future.csv")
    assert exported["time"].tolist() == [str(time) for time in utc[30:]]
    (part,) = live_future(history, future)[0].values()
    assert read_k(part) == [float(code) for code in codes]


@pytest.mark.parametrize("bound", ["bytes", "cells"])
def test_a_future_over_the_source_bounds_is_refused_before_it_is_read(tmp_path, monkeypatch, bound):
    """The inherited clock format is checked on the admitted table, never by reading an unadmitted one."""
    from ai4ts.data_protocols import export_tsfm_frames
    from ai4ts.data_protocols.preparation import ingestion_plans

    written = "%d-%b-%Y %H:%M"
    rows = [(time, i, 1000 + i) for i, time in enumerate(pd.to_datetime(LOCAL[:30]).strftime(written))]
    history = compose(tmp_path, "history", "time,y,k", rows, "--timestamp-format", written)
    times = pd.to_datetime(LOCAL[30:]).strftime(written)
    future = write_future(tmp_path / "future.csv", times, [str(1030 + i) for i in range(HORIZON)])
    if bound == "bytes":  # blank lines: past the byte bound, without a cell to read
        future.write_text(future.read_text() + "\n" * 4096)
        monkeypatch.setattr(ingestion_plans, "MAX_CSV_BYTES", history.stat().st_size + 1024)
    else:
        future.write_text(future.read_text() + "".join(f"{times[0]},1\n" for _ in range(100)))
        monkeypatch.setattr(ingestion_plans, "MAX_SOURCE_CELLS", 30 * 3)
    reads, original = [], pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path, *a, **k: reads.append(str(path)) or original(path, *a, **k))
    options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}
    for call in (
        lambda: export_tsfm_frames(
            history, tmp_path / "out", **options, n_pred_steps=HORIZON, covariates=KNOWN, future_csv=future
        ),
        lambda: live_future(history, future),
    ):
        with pytest.raises(ValueError) as caught:
            call()
        assert caught.value.reason == "RESOURCE_LIMIT_EXCEEDED"
    assert str(future) not in reads


def test_a_recorded_epoch_unit_reads_only_futures_it_is_a_candidate_reading_of(tmp_path):
    """Any unit parses whole numbers, so an inherited unit fits only when it is a candidate reading of the future."""
    from ai4ts.data_protocols import export_tsfm_frames
    from ai4ts.data_protocols.contracts.entries import Clarification

    utc = pd.date_range("2024-01-01", periods=30 + HORIZON, freq="h", tz="UTC")
    seconds = [int(time.timestamp()) for time in utc]
    history = compose(
        tmp_path, "history", "time,y,k", [(s, i, i) for i, s in enumerate(seconds[:30])], "--epoch-unit", "s"
    )
    codes = [str(1030 + i) for i in range(HORIZON)]
    options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}

    def export(name, times):
        future = write_future(tmp_path / f"{name}.csv", times, codes)
        export_tsfm_frames(
            history, tmp_path / name, **options, n_pred_steps=HORIZON, covariates=KNOWN, future_csv=future
        )
        return pd.read_csv(tmp_path / name / "future.csv")["time"].tolist()

    assert export("seconds", seconds[30:]) == [str(time) for time in utc[30:]]
    # Whole numbers no reading proposes keep the recorded unit.
    assert export("decimal", [f"{s}.0" for s in seconds[30:]]) == [str(time) for time in utc[30:]]
    assert export("signed", [f"+{s}" for s in seconds[30:]]) == [str(time) for time in utc[30:]]
    with pytest.raises(Clarification) as asked:
        export("milliseconds", [s * 1000 for s in seconds[30:]])  # read as seconds, these would be in year 55973
    assert {item["details"].get("source") for item in asked.value.questions} == {"--future"}


def test_a_recorded_epoch_unit_reads_dates_outside_the_candidates_window(tmp_path):
    from ai4ts.data_protocols import export_tsfm_frames

    utc = pd.date_range("1995-01-01", periods=30 + HORIZON, freq="h", tz="UTC")
    seconds = [int(time.timestamp()) for time in utc]
    history = compose(
        tmp_path, "history", "time,y,k", [(s, i, i) for i, s in enumerate(seconds[:30])], "--epoch-unit", "s"
    )
    future = write_future(tmp_path / "future.csv", seconds[30:], [str(1030 + i) for i in range(HORIZON)])
    options = {"timestamp_col": "time", "feature_columns": ["y", "k"], "target_features": ["y"]}
    export_tsfm_frames(history, tmp_path / "out", **options, n_pred_steps=HORIZON, covariates=KNOWN, future_csv=future)
    assert pd.read_csv(tmp_path / "out" / "future.csv")["time"].tolist() == [str(time) for time in utc[30:]]
    (part,) = live_future(history, future)[0].values()
    assert read_k(part) == [float(1030 + i) for i in range(HORIZON)]
