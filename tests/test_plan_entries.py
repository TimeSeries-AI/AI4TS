"""Plans that are not ready store structured entries beside their texts; ready plans keep their format."""

from ai4ts.data_protocols.preparation import forecast_windows
from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan


def forecast_plan(tmp_path, stride=None):
    path = tmp_path / "series.csv"
    if not path.exists():
        path.write_text(
            "time,x\n" + "".join(f"2024-01-{1 + hour // 24:02}T{hour % 24:02}:00:00Z,{hour}\n" for hour in range(240))
        )
    roles = {"sample_id_col": None, "timestamp_col": "time", "feature_cols": ["x"], "label_col": None}
    return create_ingestion_plan(
        str(path),
        "forecasting",
        roles=roles,
        split_policy="chronological",
        window_size=2,
        horizon=1,
        targets=["x"],
        window_stride=stride,
    )


def test_a_ready_plan_gains_no_keys(tmp_path):
    plan = forecast_plan(tmp_path)
    assert plan["status"] == "ready"
    assert "diagnostics" not in plan and "questions" not in plan


def test_a_window_budget_stores_its_stride_search(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 200)
    plan = forecast_plan(tmp_path)
    assert plan["status"] == "blocked"
    (entry,) = plan["diagnostics"]
    assert plan["errors"][0].startswith(entry["message"])
    assert "Use --window-stride" in plan["errors"][0] and "Use --window-stride" not in entry["message"]
    assert (entry["origin"], entry["category"], entry["reason"]) == ("ai4ts-cli", "INPUT", "RESOURCE_LIMIT_EXCEEDED")
    details = entry["details"]
    assert details["limit"] == "forecast_window_cells" and details["unit"] == "cells"
    assert details["measured"] > details["maximum"] == 200
    assert details["stride_search"] == "found" and details["min_stride"] > 1
    assert "fix_commands" not in entry
    retried = forecast_plan(tmp_path, stride=details["min_stride"])
    assert retried["status"] == "ready"


def test_no_stride_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast_windows, "MAX_FORECAST_WINDOW_CELLS", 1)
    details = forecast_plan(tmp_path)["diagnostics"][0]["details"]
    assert details["stride_search"] == "no_fit" and "min_stride" not in details
