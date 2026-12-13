"""The Python ingestion plan asks what ``ai4ts-cli data plan`` asks, and replays ask it again."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan, validate_ingestion_plan
from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

ROLES = {"sample_id_col": None, "timestamp_col": "time", "label_col": None, "feature_cols": ["x"]}


@pytest.fixture
def coded(tmp_path):
    """A clock and one measurement whose -999 cells may be a missing-value code."""
    path = tmp_path / "coded.csv"
    rows = "".join(f"2024-02-01T{h:02}:00:00Z,{-999 if h % 6 == 0 else h % 7}\n" for h in range(24))
    path.write_text("time,x\n" + rows)
    return path


def test_the_python_plan_asks_the_reading_the_cli_plan_asks(coded, tmp_path):
    """A caller of the library, such as an agent's prepare command, never gets -999 read as a number."""
    planned = create_ingestion_plan(coded, "imputation", roles=ROLES, split_policy="chronological", window_size=4)
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(coded), "--task", "imputation", "--timestamp", "time", "--features", "x",
        "--split_policy", "chronological", "--window_size", "4", "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 0, reply.output
    saved = json.loads((tmp_path / "p" / "plan.json").read_text())
    assert planned["status"] == saved["status"] == "needs_clarification"
    assert planned["questions"] == saved["questions"]
    (question,) = planned["questions"]
    assert (question["reason"], question["target"]) == ("VALUE_READING_UNDECLARED", "x")


def test_a_python_plan_that_read_codes_as_numbers_is_planned_again(coded, monkeypatch):
    """A ready plan of an earlier library, which never asked, is refused on replay with the column to answer for."""
    from ai4ts.data_protocols.preparation import values

    with monkeypatch.context() as patch:
        patch.setattr(values, "candidate_rules", lambda raw: [])  # the earlier reader: no reading is ever asked
        earlier = create_ingestion_plan(coded, "imputation", roles=ROLES, split_policy="chronological", window_size=4)
    assert earlier["status"] == "ready", earlier
    with pytest.raises(ValueError) as caught:
        prepare_for_pypots(coded, task="imputation", window_size=4, ingestion_plan=earlier)
    details = {"plan_kind": "ingestion", "path": "plan.json", "check": "reading", "column": "x"}
    assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "PLAN_CHANGED", "reading_open", details=details)


HOURS = [f"2024-02-{1 + h // 24:02}T{h % 24:02}:00:00Z" for h in range(144)]
OPEN = {"sample_id_col": None, "timestamp_col": None, "label_col": None}
# Sources whose roles and order the caller declared; the CLI, which may infer roles, asks more about each.
DECLARED = {
    "a 0/1 measurement in anomaly detection": (
        "time,x,flag",
        lambda h, t: f"{t},{h % 7},{h % 2}",
        "anomaly_detection",
        {"timestamp_col": "time", "feature_cols": ["x", "flag"]},
        {"split_policy": "chronological", "anomaly_rate": 0.1},
    ),
    "a 0/1 column left out": (
        "time,x,flag",
        lambda h, t: f"{t},{h % 7},{h % 2}",
        "anomaly_detection",
        {"timestamp_col": "time", "feature_cols": ["x"]},
        {"split_policy": "chronological", "anomaly_rate": 0.1},
    ),
    "two clocks under declared row order": (
        "time,time2,x",
        lambda h, t: f"{t},{t},{h % 7}",
        "imputation",
        {"feature_cols": ["x"]},
        {"split_policy": "row_order"},
    ),
    "an unused clock that is not ISO": (
        "time,other,x",
        lambda h, t: f"{t},{h % 28 + 1:02}/02/2024 01:00,{h % 7}",
        "imputation",
        {"timestamp_col": "time", "feature_cols": ["x"]},
        {"split_policy": "chronological"},
    ),
}


@pytest.mark.parametrize("case", DECLARED)
def test_a_library_plan_asks_only_how_to_read_the_columns_it_uses(tmp_path, case):
    """Declared roles and order stay declared: a ready plan, as earlier versions made it, which replays."""
    header, row, task, roles, options = DECLARED[case]
    path = tmp_path / "source.csv"
    path.write_text(header + "\n" + "".join(row(h, t) + "\n" for h, t in enumerate(HOURS)))
    planned = create_ingestion_plan(path, task, roles={**OPEN, **roles}, window_size=6, **options)
    assert planned["status"] == "ready", planned.get("questions")
    assert validate_ingestion_plan(planned, path) is planned


def test_a_split_role_shorter_than_one_forecast_window_names_the_role(tmp_path):
    """The refusal names the role, the entity and the rows it needs, with a fix that changes one of them."""
    path = tmp_path / "short.csv"
    path.write_text("time,x\n" + "".join(f"2024-01-01T{h:02}:00:00Z,{h % 7}\n" for h in range(20)))
    reply = CliRunner().invoke(cli, [
        "data", "plan", "--input", str(path), "--task", "forecasting", "--timestamp", "time", "--features", "x",
        "--target_features", "x", "--split_policy", "chronological", "--window_size", "4", "--n_pred_steps", "2",
        "--output", str(tmp_path / "p"), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 1, reply.output
    details = {"role": "val", "entity": "0", "measured": 2, "minimum": 6, "unit": "rows"}
    assert_produced(json.loads(reply.stdout), REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "window", details=details)


def test_a_saved_result_handed_to_a_library_plan_keeps_its_readings(coded, tmp_path):
    """-999 kept as a value by compose is not asked about again when its data.csv is planned as that result."""
    import shutil

    from ai4ts.derived_sources import result_reference

    composed = tmp_path / "kept"
    reply = CliRunner().invoke(cli, [
        "data", "compose", "--input", str(coded), "--timestamp-column", "time", "--single-series",
        "--reading", "x", '{"missing": []}', "--output", str(composed), "--json",
    ])  # fmt: skip
    assert reply.exit_code == 0, reply.output
    shutil.copy(composed / "data.csv", composed / "copy.csv")
    assert result_reference(composed / "data.csv") == {"temporal_result": str(composed)}
    assert result_reference(composed / "copy.csv") == result_reference(coded) == {}
    reference = result_reference(composed / "data.csv")
    planned = create_ingestion_plan(
        composed / "data.csv", "imputation", roles=ROLES, split_policy="chronological", window_size=4, **reference
    )
    assert planned["status"] == "ready", planned.get("questions")
    arrays = prepare_for_pypots(composed / "data.csv", task="imputation", window_size=4, ingestion_plan=planned)
    assert float(np.nanmin(arrays["X"])) == -999.0  # holdout positions are NaN
