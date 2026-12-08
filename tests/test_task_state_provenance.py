"""A supplied task state is input; a task state recorded in a run is recorded state."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest

from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.evaluation.receipts import read_recorded_task_state
from ai4ts.tsa_cli_core import from_error

ROLES = {"sample_id_col": "id", "feature_cols": ["a", "b"]}
FORECAST = {"task": "forecasting", "window_size": 4, "n_pred_steps": 2, "target_features": ["b", "a"]}


def _forecast_state(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("id,a,b\n" + "".join(f"{i // 8},{i},{i * 2}\n" for i in range(32)))
    train = prepare_for_pypots(
        source,
        schema_mapping=ROLES,
        preprocessing="standard-v1",
        missing_rate=0,
        feature_units={"a": "m", "b": "s"},
        **FORECAST,
    )
    return source, json.loads(json.dumps(train["task_state"]))


def _refused(call, expected=ValueError):
    with pytest.raises(expected) as caught:
        call()
    return from_error(caught.value, "ai4ts-cli")


@pytest.mark.parametrize("check", ["preprocessing", "scaler", "units"])
def test_supplied_state_that_disagrees_with_the_request_is_input(tmp_path, check):
    source, state = _forecast_state(tmp_path)
    options = {"schema_mapping": ROLES, "preprocessing": "standard-v1", "missing_rate": 0, **FORECAST}
    if check == "preprocessing":
        state = {**state, "preprocessing": None, "scaler_state": None}
    elif check == "scaler":
        scaler = copy.deepcopy(state["scaler_state"])
        scaler["mean"] = [value + 1 for value in scaler["mean"]]
        options["scaler_state"] = scaler
    else:
        units = copy.deepcopy(state["feature_semantics"])
        units["units"]["a"] = "km"
        options["unit_state"] = units
    diagnostic = _refused(lambda: prepare_for_pypots(source, set_type="test", task_state=state, **options))
    assert (diagnostic["category"], diagnostic["reason"]) == ("INPUT", "DECLARATION_INVALID")
    assert diagnostic["details"] == {"field": "task_state", "check": check}


def test_unseen_held_out_class_is_typed(tmp_path):
    source = tmp_path / "labelled.csv"
    source.write_text("id,label,a,b\n001,zebra,1,2\n001,zebra,3,4\n002,ant,5,6\n002,ant,7,8\n003,bee,9,9\n")
    options = {
        "task": "classification",
        "schema_mapping": {**ROLES, "label_col": "label"},
        "preprocessing": None,
        "missing_rate": 0,
    }
    train = prepare_for_pypots(source, row_indices=[0, 1, 2, 3], **options)
    diagnostic = _refused(
        lambda: prepare_for_pypots(source, row_indices=[4], set_type="test", task_state=train["task_state"], **options)
    )
    assert (diagnostic["category"], diagnostic["reason"]) == ("INPUT", "TRAINING_CLASS_MISSING")
    assert diagnostic["details"] == {"role": "test", "classes": ["bee"], "classes_total": 1}


def test_recorded_task_state_reader(tmp_path):
    _, state = _forecast_state(tmp_path)
    path = tmp_path / "task_state.json"
    path.write_text(json.dumps(state))
    assert read_recorded_task_state(path, "forecasting") == state
    cases = {
        "structure": {**state, "roles": []},
        "preprocessing": {**state, "preprocessing": "other"},
        "decode": "{",
    }
    for check, content in cases.items():
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        diagnostic = _refused(lambda: read_recorded_task_state(path, "forecasting"))
        assert (diagnostic["category"], diagnostic["reason"]) == ("STATE", "ANALYSIS_RECORD_INVALID"), check
        assert diagnostic["details"]["path"] == "task_state.json"
        assert diagnostic["details"]["check"] == check
    path.unlink()
    diagnostic = _refused(lambda: read_recorded_task_state(path, "forecasting"), FileNotFoundError)
    assert (diagnostic["category"], diagnostic["reason"]) == ("STATE", "ANALYSIS_ARTIFACT_MISSING")
