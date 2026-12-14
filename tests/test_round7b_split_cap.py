"""Exercise both A-0584 branches without changing the forecast comparison predicate."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.profiling import analysis_plans
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced, fix_reference_problems

ROLES = {"sample_id_col": None, "timestamp_col": "clock", "feature_cols": ["x"], "label_col": None}
OPTIONS = {
    "kind": "forecast-baselines",
    "targets": ["x"],
    "split_policy": "chronological",
    "candidates": ["last-value"],
}
OLD_MESSAGE = "Nonempty splits and at most 128 post-training forecast steps required"


def source_file(tmp_path, n):
    source = tmp_path / "series.csv"
    pd.DataFrame({"clock": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"), "x": range(n)}).to_csv(
        source, index=False
    )
    return source


def plan_cli(source, output, machine):
    args = [
        "analyze",
        "plan",
        "--input",
        str(source),
        "--output",
        str(output),
        "--kind",
        "forecast-baselines",
        "--timestamp",
        "clock",
        "--features",
        "x",
        "--targets",
        "x",
        "--split-policy",
        "chronological",
        "--candidates",
        "last-value",
    ]
    return CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])


@pytest.mark.parametrize("n,steps", [(428, 127), (429, 127), (430, 129)])
def test_post_training_step_cap(tmp_path, n, steps):
    source = source_file(tmp_path, n)
    before = source.read_bytes()
    plan = analysis_plans.create_analysis_plan(source, roles=ROLES, **OPTIONS)
    count = len(plan["split"]["rows"]["val"]) + len(plan["split"]["rows"]["test"])
    assert count == steps
    expected = int(steps > 128)
    for machine in (False, True):
        output = tmp_path / f"plan-{machine}"
        result = plan_cli(source, output, machine)
        assert result.exit_code == expected, (result.output, result.exception)
        saved = json.loads((output / "plan.json").read_text())
        if expected:
            assert saved["errors"] == [OLD_MESSAGE]
            details = {"limit": "post_training_forecast_steps", "measured": steps, "maximum": 128, "unit": "steps"}
            actual = assert_produced(saved, REGISTRY, "RESOURCE_LIMIT_EXCEEDED", "forecast_steps", details=details)
            assert actual["requires_approval"] is True
            assert "ai4ts-cli data plan" in actual["fix"] and "another forecasting workflow" in actual["fix"]
            assert "budget" not in actual["fix"] and "add" not in actual["fix"]
            if machine:
                doc = json.loads(result.stdout)
                assert_produced(doc, REGISTRY, "RESOURCE_LIMIT_EXCEEDED", "forecast_steps", details=details)
                assert not fix_reference_problems(doc, {"ai4ts-cli": cli})
        else:
            assert saved["status"] == "ready"
            assert analysis_plans.validate_analysis_plan(saved, source) == saved
            assert "diagnostics" not in saved
    assert source.read_bytes() == before


@pytest.mark.parametrize("both", [False, True])
def test_empty_partition_takes_precedence(tmp_path, monkeypatch, both):
    source = source_file(tmp_path, 430 if both else 100)
    before = source.read_bytes()
    original = analysis_plans.split_source_rows

    def missing_role(*args, **kwargs):
        split = original(*args, **kwargs)
        # Simulate the actual planner's input at the split boundary, not a manufactured diagnostic.
        split["rows"]["train"] = []
        return split

    monkeypatch.setattr(analysis_plans, "split_source_rows", missing_role)
    plan = analysis_plans.create_analysis_plan(source, roles=ROLES, **OPTIONS)
    assert plan["errors"] == [OLD_MESSAGE]
    details = {"role": "train", "measured": 0, "minimum": 1, "unit": "rows"}
    assert_produced(plan, REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "choice", details=details)
    for machine in (False, True):
        output = tmp_path / f"empty-{machine}"
        result = plan_cli(source, output, machine)
        assert result.exit_code == 1, (result.output, result.exception)
        saved = json.loads((output / "plan.json").read_text())
        assert saved["errors"] == [OLD_MESSAGE]
        assert_produced(saved, REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "choice", details=details)
        if machine:
            assert_produced(json.loads(result.stdout), REGISTRY, "SPLIT_SUPPORT_TOO_SHORT", "choice", details=details)
    assert source.read_bytes() == before
