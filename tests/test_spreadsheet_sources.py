"""Files as people save them from a spreadsheet: each refusal names the cause and what to do."""

import pandas as pd
import pytest

from ai4ts.data_protocols import create_ingestion_plan, reads_calendar_days
from ai4ts.data_protocols.preparation.composition import compose_sources
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

DAYS = pd.date_range("2024-01-01", periods=80)


def _table(days=None):
    days = DAYS.strftime("%Y-%m-%d") if days is None else days
    return pd.DataFrame({"shop": "tea", "day": days, "sold": range(len(days))})


def _plan(path, target="sold"):
    roles = {"sample_id_col": "shop", "timestamp_col": "day", "feature_cols": [target], "label_col": None}
    return create_ingestion_plan(path, "forecasting", roles, "chronological", 4, 2, [target])


def _refused(plan, reason, variant, *texts):
    assert plan["status"] == "blocked", plan
    found = next(item for item in plan["diagnostics"] if item["reason"] == reason)
    assert_produced(found, REGISTRY, reason, variant)
    for text in texts:
        assert text in plan["errors"][0]


def test_calendar_days_are_recorded(tmp_path):
    path = tmp_path / "sales.csv"
    _table().to_csv(path, index=False)
    assert reads_calendar_days(_plan(path))
    _table(DAYS.strftime("%Y-%m-%dT06:00:00Z")).to_csv(path, index=False)
    assert not reads_calendar_days(_plan(path))


@pytest.mark.parametrize("head", [b"PK\x03\x04", b"\xd0\xcf\x11\xe0"])
def test_a_spreadsheet_under_a_csv_name(tmp_path, head):
    path = tmp_path / "sales.csv"
    path.write_bytes(head + bytes(range(256)))
    _refused(_plan(path), "CSV_UNREADABLE", "spreadsheet", "spreadsheet file, not a CSV")


@pytest.mark.parametrize(("mark", "name"), [(";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")])
def test_columns_separated_by_another_character(tmp_path, mark, name):
    path = tmp_path / "sales.csv"
    _table().to_csv(path, index=False, sep=mark)
    _refused(_plan(path), "CSV_UNREADABLE", "separator", f"separated by {name}, not by commas")


def test_a_column_that_the_file_does_not_have(tmp_path):
    path = tmp_path / "sales.csv"
    _table().to_csv(path, index=False)
    _refused(_plan(path, "units"), "COLUMN_ROLES_INVALID", "absent", "no column 'units'. Its columns: shop, day, sold")


@pytest.mark.parametrize("written", ["%Y-%m-%d", "%m/%d/%Y"])
def test_a_total_line_is_named(tmp_path, written):
    path = tmp_path / "sales.csv"
    pd.concat([_table(DAYS.strftime(written)), _table(["Total"])]).to_csv(path, index=False)
    text = "1 of 81 values in 'day' are not times. The first is 'Total' in data row 81."
    _refused(_plan(path), "TIMESTAMP_UNREADABLE", "not_times", text)


def test_a_date_in_another_form_is_not_called_no_time(tmp_path):
    path = tmp_path / "sales.csv"
    pd.concat([_table(DAYS.strftime("%Y-%m-%d")), _table(["01/03/2024"])]).to_csv(path, index=False)
    text = (
        "1 of 81 values in 'day' are not written like the others, which are ISO 8601. The first is '01/03/2024' in data"
    )
    _refused(_plan(path), "TIMESTAMP_UNREADABLE", "not_times", text)


def test_compose_names_the_row_that_is_no_time(tmp_path):
    path = tmp_path / "sales.csv"
    pd.concat([_table(DAYS.strftime("%m/%d/%Y")), _table(["Total"])]).to_csv(path, index=False)
    rule = {"format": "%m/%d/%Y"}
    with pytest.raises(ValueError, match="source row 80: Timestamp 'Total'"):
        compose_sources([path], output=tmp_path / "out", timestamp_column="day", sample_id="shop", timestamp_rule=rule)
