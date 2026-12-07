"""Every reader of user data either reads a column right, asks about it, or refuses it; never a silent default."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli

ROWS = 48
TIMES = [f"2024-01-{1 + hour // 24:02d}T{hour % 24:02d}:00:00Z" for hour in range(ROWS)]


def _column(name):
    """One hostile input class: the column it adds, its cells, and the task that makes it matter."""
    level = [f"{50 + (i * 7) % 11}.{i % 10}" for i in range(ROWS)]
    return {
        "slash-clock": ("time", [f"2024/01/{1 + h // 24:02d} {h % 24:02d}:00:00" for h in range(ROWS)], "forecasting"),
        "day-month-clock": ("time", [f"{1 + h % 9:02d}/{1 + h // 9 % 9:02d}/2024 10:00" for h in range(ROWS)], None),
        "epoch-clock": ("time", [str(1704067200 + 3600 * h) for h in range(ROWS)], "forecasting"),
        "month-name-clock": ("time", [f"{1 + h // 24:02d}-Jan-2024 {h % 24:02d}:00" for h in range(ROWS)], None),
        "sentinel": ("pm", [("-999" if i % 9 == 0 else v) for i, v in enumerate(level)], "forecasting"),
        "missing-token": ("pm", [("-" if i % 9 == 0 else v) for i, v in enumerate(level)], "forecasting"),
        "thousands": ("sales", [f"{1 + i % 8},{100 + i:03d}.5" for i in range(ROWS)], "forecasting"),
        "decimal-comma": ("temp", [v.replace(".", ",") for v in level], "forecasting"),
        "boolean-text": ("holiday", [("yes" if i % 5 == 0 else "no") for i in range(ROWS)], "forecasting"),
        "label-flag": ("is_fault", [str(int(i % 11 == 0)) for i in range(ROWS)], "anomaly_detection"),
        "row-index": ("No", [str(i + 1) for i in range(ROWS)], "forecasting"),
    }[name]


CLASSES = [
    "slash-clock",
    "day-month-clock",
    "epoch-clock",
    "month-name-clock",
    "sentinel",
    "missing-token",
    "thousands",
    "decimal-comma",
    "boolean-text",
    "label-flag",
    "row-index",
]


def _source(tmp_path, name):
    column, values, task = _column(name)
    path = tmp_path / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if column == "time":
            writer.writerow(["time", "y"])
            writer.writerows(zip(values, (str(i % 13) for i in range(ROWS)), strict=True))
        else:
            writer.writerow(["time", "y", column])
            writer.writerows(zip(TIMES, (str(i % 13) for i in range(ROWS)), values, strict=True))
    return path, column, task


def _run(*args):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    return json.loads(result.stdout)


def _named(response, column):
    data = response.get("data", {})
    diagnostics = response.get("diagnostics", [])
    if any(item.get("details", {}).get("column") == column for item in diagnostics):
        return True
    texts = [item.get("message", "") for item in diagnostics]
    texts += data.get("column_account", {}).get("questions", [])
    return any(re.search(rf"\b{re.escape(column)}\b", text) for text in texts)


@pytest.mark.parametrize("name", CLASSES)
def test_profile_never_takes_a_silent_default(tmp_path, name):
    path, column, task = _source(tmp_path, name)
    response = _run("data", "profile", "--input", path, *(("--task", task) if task else ()))
    if name == "row-index":
        item = response["data"]["column_account"]["columns"][column]
        assert item["role"] == "excluded" and item["origin"] == "structural", item
        return
    assert response["status"] in ("needs_input", "error") and _named(response, column), response


@pytest.mark.parametrize("name", [name for name in CLASSES if name not in ("label-flag", "row-index")])
def test_inspect_and_compose_never_take_a_silent_default(tmp_path, name):
    path, column, _ = _source(tmp_path, name)
    inspected = _run("data", "inspect", path)
    assert inspected["status"] in ("needs_input", "error") and _named(inspected, column), inspected
    composed = _run("data", "compose", "--input", path, "--timestamp-column", "time", "--output", tmp_path / "out")
    assert composed["status"] in ("needs_input", "error") and _named(composed, column), composed


def test_temporal_task_without_a_clock_asks(tmp_path):
    path = tmp_path / "steps.csv"
    path.write_text("y,z\n" + "".join(f"{i},{i % 3}\n" for i in range(ROWS)))
    response = _run("data", "profile", "--input", path, "--task", "imputation")
    assert response["status"] == "needs_input" and _named(response, "clock"), response


def test_only_the_reader_modules_interpret_user_time():
    root = Path(__file__).resolve().parents[1] / "ai4ts"
    offenders = [
        f"{path.relative_to(root)}:{number}"
        for path in root.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if 'format="mixed"' in line or re.search(r"\bdateutil\b", line)
    ]
    assert offenders == [], "Read user time with ai4ts.data_protocols.temporal.formats, never by guess"
