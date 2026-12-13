"""The Python ingestion plan asks what ``ai4ts-cli data plan`` asks, and replays ask it again."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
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
