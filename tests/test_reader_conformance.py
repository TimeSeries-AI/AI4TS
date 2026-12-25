"""Every reader of user data either reads a column right, asks about it, or refuses it; never a silent default."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation import values as value_readings
from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
from ai4ts.data_protocols.temporal import formats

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
    """The command's response; its exit code is the one its status and categories give."""
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    response = json.loads(result.stdout)
    if not response["complete"] and "detail" in response:  # a response over the stdout bound is in its detail file
        response = json.loads(Path(response["detail"]["path"]).read_text(encoding="utf-8"))
    errors = [item for item in response.get("diagnostics", []) if item.get("severity") == "error"]
    expected = (2 if any(item.get("category") == "USAGE" for item in errors) else 1) if errors else 0
    assert result.exit_code == expected and (response["status"] == "error") == bool(errors), (args, response)
    return response


def _asks_or_refuses(response, column, *, routed=True):
    """An open reading is a question naming COLUMN that says how to answer, or an input refusal naming it with a fix.

    ROUTED is False where the answer is an edit the user makes, such as a merge source's entry in --sources.
    """
    if response["status"] == "needs_input":
        named = [
            item
            for item in response["questions"]
            if column in (item.get("target"), item.get("details", {}).get("column"))
        ]
        assert named, response
        if routed:
            assert all(item.get("answer") or any("argv" in c for c in item.get("choices", ())) for item in named)
        return
    assert response["status"] == "error", response
    refusals = [item for item in response["diagnostics"] if item.get("severity") == "error"]
    assert all(item.get("reason") and item.get("fix") and item["category"] == "INPUT" for item in refusals), response
    assert any(
        column == item.get("details", {}).get("column") or column in item.get("details", {}).get("columns", ())
        for item in refusals
    ), response


def _named(response, column):
    data = response.get("data", {})
    diagnostics = response.get("diagnostics", [])
    if any(item.get("details", {}).get("column") == column for item in diagnostics):
        return True
    if any(
        item.get("target") == column or item.get("details", {}).get("column") == column
        for item in response.get("questions", [])
    ):
        return True
    texts = [item.get("message", "") for item in diagnostics]
    texts += [item["question"] for item in response.get("questions", [])]
    texts += data.get("column_account", {}).get("questions", [])
    return any(re.search(rf"\b{re.escape(column)}\b", text) for text in texts)


@pytest.mark.parametrize("name", CLASSES)
def test_profile_never_takes_a_silent_default(tmp_path, name):
    path, column, task = _source(tmp_path, name)
    response = _run("data", "profile", "--input", path, *(("--task", task) if task else ()))
    if name == "row-index":
        item = next(row for row in response["data"]["columns"] if row["column"] == column)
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


READINGS = [name for name in CLASSES if name not in ("label-flag", "row-index")]
WINDOW = ("--window-size", "4", "--n-pred-steps", "2", "--split-policy", "chronological")


def _long_source(tmp_path, name):
    """The class in a long layout: its clock, or its cells as the value column."""
    column, values, _ = _column(name)
    path = tmp_path / f"long-{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "variable", "value"])
        for i in range(ROWS):
            clock, cell = (values[i], str(i % 13)) if column == "time" else (TIMES[i], values[i])
            writer.writerow([clock, "a", cell])
    return path, "time" if column == "time" else "value"


KEEP = {"retain_columns": [], "drop_columns": []}


def _merge_sources(tmp_path, path, features, clocks=TIMES):
    other = tmp_path / "other.csv"
    other.write_text("time,z\n" + "".join(f"{clock},{i % 5}\n" for i, clock in enumerate(clocks)))
    roles = {"sample_id_col": None, "timestamp_col": "time", "label_col": None}
    sources = tmp_path / "sources.json"
    sources.write_text(
        json.dumps(
            {
                "sources": [
                    {"source_id": "s1", "path": str(path), "roles": {**roles, "feature_cols": features}, **KEEP},
                    {"source_id": "s2", "path": str(other), "roles": {**roles, "feature_cols": ["z"]}, **KEEP},
                ]
            }
        )
    )
    return sources


def _declared(reader, tmp_path, name):
    """READER's arguments with the class's column given its role, and the column a refusal must name."""
    tmp_path = tmp_path.resolve()  # merge refuses linked source paths
    path, column, _ = _source(tmp_path, name)
    features = ["y"] if column == "time" else ["y", column]
    roles = ("--timestamp", "time", "--features", ",".join(features))
    out = tmp_path / "out"
    if reader == "reshape plan":
        path, column = _long_source(tmp_path, name)
        args = (
            "data",
            "reshape",
            "plan",
            "--input",
            path,
            "--timestamp",
            "time",
            "--variable",
            "variable",
            "--value",
            "value",
            "--feature",
            "a",
            "--output",
            out,
        )
        return args, column
    return {
        "time-basis": ("data", "time-basis", "--input", path, *roles),
        "data plan": (
            "data",
            "plan",
            "--input",
            path,
            "--task",
            "forecasting",
            *roles,
            "--target-features",
            "y",
            *WINDOW,
            "--output",
            out,
        ),
        "analyze plan": ("analyze", "plan", "--input", path, *roles, "--output", out),
        "temporal plan": (
            "data",
            "temporal",
            "plan",
            "--input",
            path,
            "--mode",
            "normalize",
            *roles,
            "--timezone",
            "UTC",
            "--output",
            out,
        ),
        "merge plan": (
            "data",
            "merge",
            "plan",
            "--sources",
            _merge_sources(tmp_path, path, features),
            "--join",
            "left",
            "--primary",
            "s1",
            "--single-series",
            "--output",
            out,
        ),
    }[reader], column


DECLARED = ["time-basis", "data plan", "analyze plan", "temporal plan", "reshape plan", "merge plan"]


@pytest.mark.parametrize("name", READINGS)
@pytest.mark.parametrize("reader", DECLARED)
def test_a_declared_column_is_read_by_its_recorded_reading(tmp_path, reader, name):
    """A role says what a column is, not how to read it: the reading is still asked or refused, never defaulted."""
    args, column = _declared(reader, tmp_path, name)
    response = _run(*args)
    _asks_or_refuses(response, column, routed=reader != "merge plan")
    for plan in (tmp_path / "out").rglob("plan.json"):  # the saved plan waits too, so no run reads a default
        assert json.loads(plan.read_text(encoding="utf-8"))["status"] != "ready", plan


INFERRED = {
    "time-basis": lambda path, task, out: ("data", "time-basis", "--input", path),
    "data plan": lambda path, task, out: (
        "data",
        "plan",
        "--input",
        path,
        "--task",
        task or "forecasting",
        "--output",
        out,
    ),
    "analyze plan": lambda path, task, out: ("analyze", "plan", "--input", path, "--output", out),
}


def _plan_path(response):
    """The saved plan file of an active plan response (round 8 §6.1)."""
    return next(item["path"]["path"] for item in response["data"]["artifacts"] if item["role"] == "plan")


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("reader", INFERRED)
def test_an_inferred_reading_is_never_a_silent_default(tmp_path, reader, name):
    path, column, task = _source(tmp_path, name)
    response = _run(*INFERRED[reader](path, task, tmp_path / "out"))
    if reader == "time-basis" or "columns" in response["data"]:
        columns = {row["column"]: row for row in response["data"].get("columns", [])}
    else:
        columns = response["data"].get("column_account", {}).get("columns", {})
    if name == "row-index":
        assert (columns[column]["role"], columns[column]["origin"]) == ("excluded", "structural"), response
    elif name == "label-flag" and reader != "data plan":
        # No task: the flag stays a visible default, and the roles question keeps it undecided.
        assert columns[column]["origin"] == "default" and response["status"] == "needs_input", response
    else:
        assert response["status"] in ("needs_input", "error") and _named(response, column), response


LONG_TIMES = [f"2024-01-{1 + hour // 24:02d}T{hour % 24:02d}:00:00Z" for hour in range(240)]
BENIGN = {
    "offset-clock": ("time", [f"2024-01-{1 + h // 24:02d}T{h % 24:02d}:00:00+08:00" for h in range(240)]),
    "negative-values": ("temp", [f"{-15.3 + (i * 7.1) % 31:.1f}" for i in range(240)]),
    "plain-decimals": ("sales", [f"{1100 + (i * 977) % 7000}.5" for i in range(240)]),
    "measure-named-No": ("No", [f"{5 + (i * 3.7) % 20:.1f}" for i in range(240)]),
    "binary-covariate": ("holiday", [str(int(i % 7 == 0)) for i in range(240)]),
    "small-counts": ("visits", [str((i * 5) % 13) for i in range(240)]),
    # Counter look-alikes: a noise-free trend is hinted, never asked; equal rises are not even hinted.
    "trend": ("drift", [f"{50 + 0.37 * i + (i % 3) * 0.01:.2f}" for i in range(240)]),
    "hour-of-day": ("hod", [str(i % 24) for i in range(240)]),
    "sorted-ids": ("rec", [str(1001 + i) for i in range(240)]),
}


# Declared measurements: their cells are the numbers they read as.
NUMBERS = ("label-flag", "row-index")
# A feature table holds numbers: integers in an epoch or date range are the numbers written, as a clock or not.
CONVERTED = (*NUMBERS, "epoch-clock")


def _table(tmp_path, name):
    """The class's column beside a plain measurement, with no clock: the feature table data convert reads."""
    column, values, _ = _column(name)
    path = tmp_path / f"table-{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["y", column])
        writer.writerows(zip((str(i % 13) for i in range(ROWS)), values, strict=True))
    return path, column, values


def _export(tmp_path, path, column, out):
    features = "y" if column == "time" else f"y,{column}"
    return _run(
        "data",
        "export-tsfm",
        "--input",
        path,
        "--timestamp",
        "time",
        "--features",
        features,
        "--targets",
        "y",
        "--n-pred-steps",
        "2",
        "--output",
        out,
    )


@pytest.mark.parametrize("name", CLASSES)
def test_convert_reads_plain_numbers_or_refuses_the_column(tmp_path, name):
    path, column, values = _table(tmp_path, name)
    response = _run("data", "convert", path, "--output", tmp_path / "table.npy")
    if name in CONVERTED:
        assert response["status"] == "ok", response
        np.testing.assert_array_equal(np.load(tmp_path / "table.npy")[:, 1], [float(cell) for cell in values])
        return
    _asks_or_refuses(response, column)
    assert not (tmp_path / "table.npy").exists()


@pytest.mark.parametrize("name", CLASSES)
def test_export_tsfm_asks_about_the_columns_it_reads(tmp_path, name):
    path, column, _ = _source(tmp_path, name)
    response = _export(tmp_path, path, column, tmp_path / "frames")
    if name in NUMBERS:
        assert response["status"] == "ok", response
        context = pd.read_csv(tmp_path / "frames" / "context.csv", dtype=str, keep_default_na=False)
        assert context[column].tolist() == _column(name)[1]
        return
    _asks_or_refuses(response, column)
    assert not (tmp_path / "frames").exists()


@pytest.mark.parametrize(
    "cells",
    [
        [str(2_000_000_000 + (i * 17 % 37) * 100_000) for i in range(ROWS)],  # an amount in the epoch range
        [str(1_704_067_200 + 3600 * i) for i in range(ROWS)],  # an increasing count in the epoch range
        [str(20_240_101 + i % 28) for i in range(ROWS)],  # codes in the yyyymmdd range
    ],
)
def test_convert_reads_integers_in_clock_ranges_as_the_numbers_written(tmp_path, cells):
    path = tmp_path / "table.csv"
    path.write_text("amount,y\n" + "".join(f"{cell},{i % 13}\n" for i, cell in enumerate(cells)))
    assert _run("data", "convert", path, "--output", tmp_path / "table.npy")["status"] == "ok"
    np.testing.assert_array_equal(np.load(tmp_path / "table.npy")[:, 0], [float(cell) for cell in cells])


def _future_case(tmp_path, cells, history_cells=None):
    """A history with a known covariate k, plain unless HISTORY_CELLS, and a future whose time and k cells are CELLS."""
    history_cells = history_cells or [(f"2024-01-01T{h:02d}:00:00Z", h * 2) for h in range(24)]
    history = tmp_path / "history.csv"
    history.write_text("time,y,k\n" + "".join(f"{time},{i},{k}\n" for i, (time, k) in enumerate(history_cells)))
    covariates = tmp_path / "covariates.json"
    covariates.write_text(
        json.dumps(
            {"k": {"role": "known", "kind": "numeric", "evidence": {"origin": "source", "reference": "Schedule"}}}
        )
    )
    future = tmp_path / "future.csv"
    future.write_text("time,k\n" + "".join(f"{time},{k}\n" for time, k in cells))
    return history, future, covariates


@pytest.mark.parametrize(
    ("cells", "column"),
    [
        ([(f"2024/01/02 {h:02d}:00:00", h) for h in range(12)], "time"),
        ([(f"2024-01-02T{h:02d}:00:00Z", -999 if h % 4 == 0 else h) for h in range(12)], "k"),
    ],
)
def test_a_future_reading_is_asked_of_the_future_and_its_answer_composes_it(tmp_path, cells, column):
    """The question names the --future table, and its emitted answer, followed as given, leads to the export."""
    tmp_path = tmp_path.resolve()
    history, future, covariates = _future_case(tmp_path, cells)
    export = ["data", "export-tsfm", "--input", history, "--timestamp", "time", "--features", "y,k", "--targets", "y"]
    export += ["--covariates", covariates, "--n-pred-steps", "12"]
    response = _run(*export, "--future", future, "--output", tmp_path / "frames")
    (question,) = response["questions"]
    assert question["details"] == {"column": column, "source": "--future"}, question
    root = _follow(question, future)
    exported = _run(*export, "--future", root / "data.csv", "--output", tmp_path / "frames")
    assert exported["status"] == "ok", exported


def _follow(question, source):
    """Follow QUESTION's first choice exactly as emitted, answering a timezone question with UTC.

    The choice must compose SOURCE; returns the composition's directory.
    """
    argv = question["choices"][0]["argv"][1:-1]
    assert argv[argv.index("--input") + 1] == str(source), argv
    for _ in range(3):
        composed = _run(*argv)
        if composed["status"] != "needs_input":
            break
        (zone,) = composed["questions"]
        argv = [*zone["answer"]["argv"][1:-1], zone["answer"]["option"], "UTC"]
    assert composed["status"] == "ok", composed
    return Path(argv[argv.index("--output") + 1])


@pytest.mark.parametrize(
    ("column", "history_cells", "cells"),
    [
        (
            "k",
            [(f"2024-01-01T{h:02d}:00:00Z", -999 if h % 4 == 0 else 100 + h % 7) for h in range(24)],
            [(f"2024-01-02T{h:02d}:00:00Z", -9999 if h % 4 == 0 else 100 + h % 7) for h in range(12)],
        ),
        (
            "time",
            [(f"2024/01/01 {h:02d}:00:00", 100 + h % 7) for h in range(24)],
            [(f"02-Jan-2024 {h:02d}:00", 100 + h % 7) for h in range(12)],
        ),
    ],
)
def test_history_and_future_readings_of_one_column_stay_their_own(tmp_path, column, history_cells, cells):
    """Each table's question offers its own reading; following the future's first, then the history's, exports both."""
    tmp_path = tmp_path.resolve()
    history, future, covariates = _future_case(tmp_path, cells, history_cells)
    export = ["data", "export-tsfm", "--timestamp", "time", "--features", "y,k", "--targets", "y"]
    export += ["--covariates", covariates, "--n-pred-steps", "12"]
    response = _run(*export, "--input", history, "--future", future, "--output", tmp_path / "frames")
    asked = {question["details"].get("source", "--input"): question for question in response["questions"]}
    assert sorted(asked) == ["--future", "--input"], response["questions"]
    assert {question["details"]["column"] for question in asked.values()} == {column}
    future_root = _follow(asked["--future"], future)
    response = _run(*export, "--input", history, "--future", future_root / "data.csv", "--output", tmp_path / "frames")
    (question,) = response["questions"]
    assert "source" not in question["details"], question
    history_root = _follow(question, history)
    inputs = ("--input", history_root / "data.csv", "--future", future_root / "data.csv")
    assert _run(*export, *inputs, "--output", tmp_path / "frames")["status"] == "ok"
    context, ahead = (pd.read_csv(tmp_path / "frames" / name, dtype=str) for name in ("context.csv", "future.csv"))
    hours = pd.date_range("2024-01-01", periods=36, freq="h", tz="UTC")
    assert list(pd.to_datetime(pd.concat([context["time"], ahead["time"]]))) == list(hours)
    written = [str(k) if k > 0 else None for _, k in [*history_cells, *cells]]
    assert [None if pd.isna(k) else k for k in pd.concat([context["k"], ahead["k"]])] == written


def _expected(cells, rule):
    """CELLS as the composition records them under RULE: UTC instants for a clock, normalised text for values."""
    if "format" in rule or "epoch_unit" in rule:
        stamps = formats.parse(pd.Series(cells), rule)
        stamps = stamps.dt.tz_localize("UTC") if stamps.dt.tz is None else stamps.dt.tz_convert("UTC")
        return [stamp.isoformat().replace("+00:00", "Z") for stamp in stamps]
    return [value_readings.apply(cell, rule) for cell in cells]


@pytest.mark.parametrize("name", READINGS)
def test_following_the_answer_reads_the_column_by_it_and_replays(tmp_path, name):
    """The answer is a command, not advice: following it records the reading once, the plan is ready and replays,
    and both the plan and the export read the column as recorded."""
    tmp_path = tmp_path.resolve()
    args, column = _declared("data plan", tmp_path, name)
    (question,) = _run(*args)["questions"]
    choice = question["choices"][0]
    argv = choice["argv"][1:-1]  # compose, with the first candidate reading
    for _ in range(3):
        composed = _run(*argv)
        if composed["status"] != "needs_input":
            break
        (zone,) = composed["questions"]  # a naive clock's zone
        assert zone["reason"] == "TIMEZONE_UNDECLARED", zone
        argv = [*zone["answer"]["argv"][1:-1], zone["answer"]["option"], "UTC"]
    assert composed["status"] == "ok", composed
    root = Path(argv[argv.index("--output") + 1])
    data = pd.read_csv(root / "data.csv", dtype=str, keep_default_na=False)
    assert data[column].tolist() == _expected(_column(name)[1], choice["value"])
    if _column(name)[2] is None:
        return  # an irregular clock: its study design, not its reading, decides the plan

    args = list(args)
    args[args.index("--input") : args.index("--input") + 2] = ["--result", root]
    args[args.index("--output") + 1] = tmp_path / "plan"
    args[args.index("--window-size") + 1], args[args.index("--n-pred-steps") + 1] = "2", "1"  # 48 rows split in time
    planned = _run(*args)
    assert planned["status"] == "ok", planned
    plan = json.loads(Path(_plan_path(planned)).read_text(encoding="utf-8"))
    assert plan["status"] == "ready", plan
    validate_ingestion_plan(plan, root / "data.csv")

    exported = _export(tmp_path, root / "data.csv", column, tmp_path / "frames")
    assert exported["status"] == "ok" and any(d["severity"] == "info" for d in exported["diagnostics"]), exported


def _benign(tmp_path, name):
    column, values = BENIGN[name]
    clocks = values if column == "time" else LONG_TIMES
    path = tmp_path / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "y"] if column == "time" else ["time", "y", column])
        for i, clock in enumerate(clocks):
            writer.writerow([clock, str(i % 13)] if column == "time" else [clock, str(i % 13), values[i]])
    long = tmp_path / f"long-{name}.csv"
    with long.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "variable", "value"])
        for i, clock in enumerate(clocks):
            writer.writerow([clock, "a", str(i % 13) if column == "time" else values[i]])
    return path, long, column, clocks


@pytest.mark.parametrize("name", BENIGN)
def test_benign_look_alikes_are_read_without_questions(tmp_path, name):
    """Rules must not over-fire: an offset clock, negatives, plain decimals, a measurement named No, a binary
    covariate and small counts are ordinary data for every reader."""
    tmp_path = tmp_path.resolve()
    path, long, column, clocks = _benign(tmp_path, name)
    features = ["y"] if column == "time" else ["y", column]
    roles = ("--timestamp", "time", "--features", ",".join(features))
    out = tmp_path / "out"
    calls = {
        "profile": ("data", "profile", "--input", path, "--task", "forecasting"),
        "inspect": ("data", "inspect", path),
        "compose": ("data", "compose", "--input", path, "--timestamp-column", "time", "--output", out / "c"),
        "time-basis": ("data", "time-basis", "--input", path, *roles),
        "data plan": (
            "data",
            "plan",
            "--input",
            path,
            "--task",
            "forecasting",
            *roles,
            "--target-features",
            "y",
            *WINDOW,
            "--output",
            out / "p",
        ),
        "analyze plan": ("analyze", "plan", "--input", path, *roles, "--output", out / "a"),
        "temporal plan": (
            "data",
            "temporal",
            "plan",
            "--input",
            path,
            "--mode",
            "normalize",
            *roles,
            "--timezone",
            "UTC",
            "--output",
            out / "t",
        ),
        "reshape plan": (
            "data",
            "reshape",
            "plan",
            "--input",
            long,
            "--timestamp",
            "time",
            "--variable",
            "variable",
            "--value",
            "value",
            "--feature",
            "a",
            "--output",
            out / "r",
        ),
        "merge plan": (
            "data",
            "merge",
            "plan",
            "--sources",
            _merge_sources(tmp_path, path, features, clocks),
            "--join",
            "left",
            "--primary",
            "s1",
            "--single-series",
            "--output",
            out / "m",
        ),
    }
    for reader, args in calls.items():
        response = _run(*args)
        assert response["status"] in ("ok", "success", "ready"), (reader, response)
        assert not _named(response, column), (reader, response)

    # The values read are the cells as written: an offset clock becomes its UTC instant, numbers stay numbers.
    composed = pd.read_csv(out / "c" / "data.csv", dtype=str, keep_default_na=False)
    expected = _expected(clocks, {"format": "ISO8601"}) if column == "time" else values_of(name)
    assert composed[column].tolist() == expected
    exported = _export(tmp_path, path, column, out / "x")
    assert exported["status"] == "ok", exported
    context = pd.read_csv(out / "x" / "context.csv", dtype=str, keep_default_na=False)
    if column != "time":
        assert context[column].tolist() == expected
        table = tmp_path / "table.csv"
        table.write_text(f"y,{column}\n" + "".join(f"{i % 13},{cell}\n" for i, cell in enumerate(expected)))
        assert _run("data", "convert", table, "--output", out / "table.npy")["status"] == "ok"
        np.testing.assert_array_equal(np.load(out / "table.npy")[:, 1], [float(cell) for cell in expected])


def values_of(name):
    return BENIGN[name][1]


def test_a_saved_analysis_plan_keeps_an_open_reading(tmp_path):
    """The saved plan, not only the reply, waits for the reading, so analyze run cannot read -999 as a number."""
    path, column, _ = _source(tmp_path, "sentinel")
    _run(
        "analyze",
        "plan",
        "--input",
        path,
        "--timestamp",
        "time",
        "--features",
        f"y,{column}",
        "--output",
        tmp_path / "a",
    )
    plan = json.loads((tmp_path / "a" / "plan.json").read_text())
    assert plan["status"] == "needs_clarification"
    assert [(item["reason"], item["details"]) for item in plan["questions"]] == [
        ("VALUE_READING_UNDECLARED", {"column": column})
    ]


def test_analysis_source_reads_standard_missing_cells_and_refuses_free_text(tmp_path):
    from ai4ts.data_protocols.profiling.analysis_source import read_analysis_source

    path = tmp_path / "source.csv"
    rows = "".join(f"{TIMES[i]},{'NULL' if i % 5 == 0 else i},note {i % 7} here\n" for i in range(ROWS))
    path.write_text("time,y,note\n" + rows)
    roles = {"timestamp_col": "time", "feature_cols": ["y"]}
    source, _, _ = read_analysis_source(path, roles)
    assert source["y"].isna().sum() == ROWS // 5 + 1  # the spellings every reader treats as missing
    with pytest.raises(ValueError) as caught:
        read_analysis_source(path, {"timestamp_col": "time", "feature_cols": ["y", "note"]})
    assert (caught.value.reason, caught.value.details) == ("MEASUREMENT_UNREADABLE", {"column": "note"})


def test_reshape_questions_lead_to_a_verified_result(tmp_path):
    """A long table's own declarations answer its questions: clock format, zone and value reading, then a result."""
    path = tmp_path / "long.csv"
    cells = ["1.5", "-999", "2.5", "1.0", "-999", "3.5", "2.0", "-999", "1.5"]
    path.write_text("time,variable,value\n" + "".join(f"2024/01/02 {h:02d}:00:00,a,{c}\n" for h, c in enumerate(cells)))
    argv = ["data", "reshape", "plan", "--input", str(path), "--timestamp", "time", "--variable", "variable"]
    argv += ["--value", "value", "--feature", "a", "--output", str(tmp_path / "plan")]
    asked = []
    for _ in range(4):
        response = _run(*argv)
        if response["status"] != "needs_input":
            break
        question = response["questions"][0]  # all open ones are listed; each run settles one
        asked.append(question["reason"])
        if question.get("choices"):
            argv = question["choices"][0]["argv"][1:-1]  # each choice is the whole command, ending in --json
        else:
            argv = [*question["answer"]["argv"][1:-1], question["answer"]["option"], "UTC"]
    assert asked == ["TIMESTAMP_FORMAT_UNDECLARED", "TIMEZONE_UNDECLARED", "VALUE_READING_UNDECLARED"]
    assert response["status"] == "ok", response
    plan = _plan_path(response)
    run = _run("data", "reshape", "run", "--input", path, "--plan", plan, "--output", tmp_path / "result")
    assert run["status"] == "ok", run
    rows = (tmp_path / "result" / "data.csv").read_text().splitlines()
    assert rows[:3] == ["time,a", "2024-01-02T00:00:00Z,1.5", "2024-01-02T01:00:00Z,"]
    assert _run("data", "inspect", "--result", tmp_path / "result")["status"] == "ok"


def test_temporal_task_without_a_clock_asks(tmp_path):
    path = tmp_path / "steps.csv"
    path.write_text("y,z\n" + "".join(f"{i},{i % 3}\n" for i in range(ROWS)))
    response = _run("data", "profile", "--input", path, "--task", "imputation")
    assert response["status"] == "needs_input", response
    assert response["questions"][0]["reason"] == "CLOCK_UNDECLARED", response


# Guessing readers are forbidden everywhere; every other parse of time text belongs to temporal/formats.py (A3).
GUESSING = re.compile(r'format="mixed"|\bdateutil\b')
DIRECT_TIME = re.compile(
    r"\b(?:to_datetime|Timestamp|DatetimeIndex|datetime|datetime64|strptime|fromisoformat|fromtimestamp)\("
    r"|\bparse_dates\b|[\"']datetime64"
)


def test_only_the_time_reader_parses_time():
    root = Path(__file__).resolve().parents[1] / "ai4ts"
    reader = root / "data_protocols" / "temporal" / "formats.py"
    offenders = [
        f"{path.relative_to(root)}:{number}"
        for path in root.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if GUESSING.search(line) or (path != reader and DIRECT_TIME.search(line))
    ]
    assert offenders == [], "Read time with ai4ts.data_protocols.temporal.formats, never directly or by guess"


def test_the_time_guard_catches_direct_parsing():
    for line in (
        'pd.to_datetime(raw, format="ISO8601")',
        "stamp = pd.Timestamp(value)",
        "pd.DatetimeIndex(values)",
        "datetime(**parts)",
        "datetime.strptime(text, fmt)",
        "datetime.fromisoformat(text)",
        'pd.read_csv(path, parse_dates=["time"])',
        'frame["time"].astype("datetime64[ns]")',
        "np.datetime64(text)",
    ):
        assert DIRECT_TIME.search(line), line
    for line in (
        "pd.Timestamp.min.value",
        "datetime.now(timezone.utc)",
        "is_datetime64_any_dtype(raw)",
        "pd.Timedelta(x)",
    ):
        assert not DIRECT_TIME.search(line), line


# Column semantics (booleans, flags, categorical text, counters): each class with the outcome data plan owes it.
LETTERS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _semantic(name):
    """One class: its column, its cells, whether the source has a clock, and how data plan is run on it."""
    return {
        "boolean-label": ("promo", [("yes" if i % 5 == 0 else "no") for i in range(ROWS)], True),
        "boolean-mixed": ("promo", [["Yes", "TRUE", "y", "no", "FALSE", "n"][i % 6] for i in range(ROWS)], True),
        "boolean-clockless": ("promo", [("yes" if i % 5 == 0 else "no") for i in range(ROWS)], False),
        "flag-with-gaps": ("is_fault", [("" if i % 7 == 3 else str(int(i % 11 == 0))) for i in range(ROWS)], True),
        "categorical-text": ("direction", [LETTERS[(i * 3) % 8] for i in range(ROWS)], True),
        "counter-hint": (
            "meter",
            [
                f"{(1000 + 4.1 * i + (i % 3) * 0.3) if i < 30 else (2.2 * (i - 30) + (i % 2) * 0.1):.1f}"
                for i in range(ROWS)
            ],
            True,
        ),
        "counter-reset": (
            "meter",
            [f"{(500 + 3.5 * i) if i < 20 else (1.5 * (i - 20) - (i == 30) * 2.0):.1f}" for i in range(ROWS)],
            True,
        ),
        "two-level-text": ("door", [("open" if i % 4 else "closed") for i in range(ROWS)], True),
        "free-text": ("note", [f"note {i}" for i in range(ROWS)], True),
        "status-runs": ("state", [["idle", "run", "stop"][i // 16] for i in range(ROWS)], True),
        "constant-flag": ("promo", ["no"] * ROWS, True),
    }[name]


def _semantic_source(tmp_path, name):
    column, cells, clocked = _semantic(name)
    path = tmp_path / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "y", column] if clocked else ["y", column])
        for i, cell in enumerate(cells):
            writer.writerow([TIMES[i], str(i % 13), cell] if clocked else [str(i % 13), cell])
    return path, column


def _plan(path, out, task, *extra):
    window = ("--window-size", "2") if task in ("forecasting", "anomaly_detection") else ()
    forecast = ("--target-features", "y", "--n-pred-steps", "1") if task == "forecasting" else ()
    rate = ("--anomaly-rate", "0.1") if task == "anomaly_detection" else ()
    return _run("data", "plan", "--input", path, "--task", task, *window, *forecast, *rate, *extra, "--output", out)


def _asked(response, reason, column):
    return [
        item
        for item in response.get("questions", [])
        if item["reason"] == reason and column in (item.get("target"), item.get("details", {}).get("column"))
    ]


CLOCK = ("--timestamp", "time", "--split-policy", "chronological")


def test_boolean_label_asks_its_reading_and_its_role_in_one_run(tmp_path):
    path, column = _semantic_source(tmp_path, "boolean-label")
    response = _plan(path, tmp_path / "out", "anomaly_detection", *CLOCK)
    assert _asked(response, "VALUE_READING_UNDECLARED", column) and _asked(response, "LABEL_ROLE_AMBIGUOUS", column)
    account = response["data"]["columns"]
    (item,) = [row for row in account if row["column"] == column]
    assert item["origin"] == "default" and "read as true and false" in item["reason"], item


def test_mixed_boolean_spellings_are_one_reading(tmp_path):
    path, column = _semantic_source(tmp_path, "boolean-mixed")
    response = _plan(path, tmp_path / "out", "forecasting", *CLOCK, "--features", f"y,{column}")
    (question,) = _asked(response, "VALUE_READING_UNDECLARED", column)
    (choice,) = question["choices"]
    assert choice["value"] == {"boolean": {"true": ["TRUE", "Yes", "y"], "false": ["FALSE", "n", "no"]}}, choice


def test_a_clockless_reading_is_recorded_by_compose_with_rows_as_time(tmp_path):
    """Without a clock, the reading's answer composes with --rows-are-time, and the plan of its result is ready."""
    tmp_path = tmp_path.resolve()
    path, column = _semantic_source(tmp_path, "boolean-clockless")
    plan = ("--features", f"y,{column}", "--split-policy", "chronological", "--rows-are-time")
    (question,) = _asked(_plan(path, tmp_path / "out", "forecasting", *plan), "VALUE_READING_UNDECLARED", column)
    argv = question["choices"][0]["argv"][1:-1]
    assert argv[:2] == ["data", "compose"] and "--rows-are-time" in argv, argv
    composed = _run(*argv)
    assert composed["status"] == "ok", composed
    root = Path(argv[argv.index("--output") + 1])
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    assert result["rows_are_time"] is True and result["output_timestamp"] is None
    planned = _run(
        "data", "plan", "--result", root, "--task", "forecasting", "--features", f"y,{column}",
        "--target-features", "y", "--window-size", "2", "--n-pred-steps", "1", "--split-policy", "chronological",
        "--output", tmp_path / "plan",
    )  # fmt: skip
    assert planned["status"] == "ok", planned
    saved = json.loads(Path(_plan_path(planned)).read_text(encoding="utf-8"))
    assert saved["confirmation"]["time"] == "rows declared to stand in for time"
    validate_ingestion_plan(saved, root / "data.csv")
    clocked = _run(
        "data", "plan", "--result", root, "--task", "forecasting", "--features", f"y,{column}", "--timestamp", "y",
        "--target-features", "y", "--window-size", "2", "--n-pred-steps", "1", "--output", tmp_path / "clocked",
    )  # fmt: skip
    assert clocked["diagnostics"][0]["reason"] == "PLAN_OVERRIDE_MISMATCH", clocked


def test_a_flag_with_gaps_is_asked_about_as_a_label(tmp_path):
    path, column = _semantic_source(tmp_path, "flag-with-gaps")
    response = _plan(path, tmp_path / "out", "anomaly_detection", *CLOCK)
    assert _asked(response, "LABEL_ROLE_AMBIGUOUS", column), response


@pytest.mark.parametrize("declared", [False, True])
def test_categorical_text_is_asked_about_in_forecasting_and_its_answer_plans(tmp_path, declared):
    tmp_path = tmp_path.resolve()
    path, column = _semantic_source(tmp_path, "categorical-text")
    features = ("--features", f"y,{column}") if declared else ()
    response = _plan(path, tmp_path / "out", "forecasting", *CLOCK, *features)
    (question,) = _asked(response, "CATEGORICAL_INPUT_UNDECLARED", column)
    assert question["details"] == {"column": column, "levels": 8}, question
    assert [choice["value"] for choice in question["choices"]] == ["past_input", "leave_out"]
    assert all("args" in choice for choice in question["choices"]), question
    argv = question["answer"]["argv"][1:-1] + question["choices"][0]["args"]
    planned = _run(*argv)
    assert planned["status"] == "ok", planned
    plan = json.loads(Path(_plan_path(planned)).read_text(encoding="utf-8"))
    assert plan["parameters"]["input_features"] == ["y", f"{column}@te:y"], plan["parameters"]
    assert planned["data"]["covariate_roles"] == [{"column": column, "role": "past", "kind": "categorical"}]
    again = question["answer"]["argv"][1:-1] + question["choices"][1]["args"]
    again[again.index("--output") + 1] = str(tmp_path / "left")
    left = _run(*again)
    assert left["status"] == "ok" and not _asked(left, "CATEGORICAL_INPUT_UNDECLARED", column), left


@pytest.mark.parametrize("answers", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_each_open_text_column_keeps_its_question_and_earlier_answers_stay(tmp_path, answers):
    """Following one answer never settles another column, and never drops a covariate already declared."""
    tmp_path = tmp_path.resolve()
    path = tmp_path / "two.csv"
    rows = [f"{TIMES[i]},{i % 13},{'NESW'[i % 4]},{('day', 'night', 'swing')[i % 3]}\n" for i in range(ROWS)]
    path.write_text("time,y,wind,shift\n" + "".join(rows), encoding="utf-8")
    response = _plan(path, tmp_path / "out", "forecasting", *CLOCK)
    for position, (column, answer) in enumerate(zip(("wind", "shift"), answers, strict=True)):
        asked = [item for item in response["questions"] if item["reason"] == "CATEGORICAL_INPUT_UNDECLARED"]
        assert [item["target"] for item in asked] == ["wind", "shift"][position:], response
        assert asked[0]["target"] == column
        response = _run(*asked[0]["answer"]["argv"][1:-1], *asked[0]["choices"][answer]["args"])
    assert response["status"] == "ok", response
    kept = [column for column, answer in zip(("wind", "shift"), answers, strict=True) if answer == 0]
    plan = json.loads(Path(_plan_path(response)).read_text(encoding="utf-8"))
    # A plan whose only feature is the target records no separate inputs.
    assert plan["parameters"].get("input_features", ["y"]) == ["y", *(f"{column}@te:y" for column in kept)]
    assert response["data"].get("covariate_roles", []) == [
        {"column": column, "role": "past", "kind": "categorical"} for column in kept
    ]


@pytest.mark.parametrize(
    ("task", "targets"), [("imputation", ()), ("anomaly_detection", ()), ("forecasting", ("--target-features",))]
)
def test_text_in_numeric_features_is_refused_naming_the_column(tmp_path, task, targets):
    path, column = _semantic_source(tmp_path, "categorical-text")
    args = ["--features", f"y,{column}", *CLOCK]
    if targets:
        response = _run(
            "data", "plan", "--input", path, "--task", task, *args, "--target-features", column,
            "--window-size", "2", "--n-pred-steps", "1", "--output", tmp_path / "out",
        )  # fmt: skip
    else:
        response = _plan(path, tmp_path / "out", task, *args)
    (refused,) = [item for item in response["diagnostics"] if item["severity"] == "error"]
    assert refused["reason"] == "ARRAY_VALUES_INVALID" and refused["details"]["check"] == "numeric", refused
    _asks_or_refuses(response, column)
    assert not response.get("questions"), response


def test_a_counter_is_a_hint_and_never_a_question(tmp_path):
    path, column = _semantic_source(tmp_path, "counter-hint")
    response = _plan(path, tmp_path / "out", "forecasting", "--split-policy", "chronological")
    (item,) = [row for row in response["data"]["columns"] if row["column"] == column]
    assert item["reason"] == (
        "Never decreases except at resets: a cumulative counter or a trend. "
        "If it accumulates, data temporal plan --increments adds its increments."
    ), item
    assert item["evidence"]["non_decreasing"] == {"resets": 1, "corrections": 0, "order": "time"}, item
    assert not _named(response, column), response


def test_a_counter_reset_is_asked_before_increments_and_never_read_by_default(tmp_path):
    """A reset is asked about, naming the counter; a small correction is not a reset; each answer gives a plan."""
    path, column = _semantic_source(tmp_path, "counter-reset")
    args = ("data", "temporal", "plan", "--input", path, "--mode", "normalize", "--timestamp", "time",
            "--features", f"y,{column}", "--increments", column)  # fmt: skip
    asked = _run(*args, "--output", tmp_path / "asked")
    (question,) = [item for item in asked["questions"] if item["reason"] == "COUNTER_RESET_UNDECLARED"]
    assert question["details"]["columns"] == [column], question
    assert question["details"]["resets"] == 1 and asked["status"] == "needs_input", asked
    for policy in ("restart", "missing"):
        answered = _run(*args, "--counter-resets", policy, "--output", tmp_path / policy)
        assert answered["status"] == "ok", answered
        (counts,) = answered["data"]["impact"]["increments"]
        assert (counts["resets"], counts["corrections"]) == (1, 1), counts
    rising = tmp_path / "rising.csv"
    rising.write_text("time,y,meter\n" + "".join(f"{TIMES[i]},{i % 13},{10 + i - 2 * (i == 9)}\n" for i in range(ROWS)))
    quiet = _run("data", "temporal", "plan", "--input", rising, "--mode", "normalize", "--timestamp", "time",
                 "--features", "y,meter", "--increments", "meter", "--output", tmp_path / "quiet")  # fmt: skip
    assert quiet["status"] == "ok" and not quiet.get("questions"), quiet
    assert quiet["data"]["impact"]["increments"][0]["corrections"] == 1, quiet


@pytest.mark.parametrize("name", ["trend", "hour-of-day", "sorted-ids"])
def test_only_a_rising_level_is_hinted_as_a_counter(tmp_path, name):
    path, _, column, _ = _benign(tmp_path, name)
    response = _run("data", "profile", "--input", path, "--task", "forecasting")
    (item,) = [row for row in response["data"]["columns"] if row["column"] == column]
    assert ("non_decreasing" in item["evidence"]) == (name == "trend"), item


@pytest.mark.parametrize("name", ["two-level-text", "free-text", "status-runs", "constant-flag"])
def test_benign_text_outside_declared_features_asks_nothing(tmp_path, name):
    """Text that declared features leave out is accounted for, hinted when it repeats, and never asked about."""
    tmp_path = tmp_path.resolve()
    path, column = _semantic_source(tmp_path, name)
    roles = ("--timestamp", "time", "--features", "y")
    out = tmp_path / "out"
    calls = {
        "profile": ("data", "profile", "--input", path, "--task", "forecasting"),
        "inspect": ("data", "inspect", path),
        "compose": ("data", "compose", "--input", path, "--timestamp-column", "time", "--output", out / "c"),
        "time-basis": ("data", "time-basis", "--input", path, *roles),
        "data plan": ("data", "plan", "--input", path, "--task", "forecasting", *roles, "--target-features", "y",
                      "--window-size", "2", "--n-pred-steps", "1", "--split-policy", "chronological", "--output",
                      out / "p"),
        "analyze plan": ("analyze", "plan", "--input", path, *roles, "--output", out / "a"),
        "temporal plan": ("data", "temporal", "plan", "--input", path, "--mode", "normalize", *roles, "--timezone",
                          "UTC", "--output", out / "t"),
    }  # fmt: skip
    for reader, args in calls.items():
        response = _run(*args)
        assert response["status"] in ("ok", "success", "ready"), (reader, response)
        assert not _named(response, column), (reader, response)
    profile = _run("data", "profile", "--input", path)
    (item,) = [row for row in profile["data"]["columns"] if row["column"] == column]
    assert ("categorical" in item["evidence"]) == (name in ("two-level-text", "status-runs")), item


def _clock_source(tmp_path, *, clocked=True, entities=False):
    path = tmp_path / "series.csv"
    units = ("u1", "u2", "u3") if entities else ("u1",)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*(["time"] if clocked else []), *(["unit"] if entities else []), "y"])
        for unit in units:
            for i in range(ROWS):
                writer.writerow([*([TIMES[i]] if clocked else []), *([unit] if entities else []), str(i % 13)])
    return path


def _forecast(path, out, *extra):
    return _run(
        "data", "plan", "--input", path, "--task", "forecasting", "--features", "y", "--target-features", "y",
        "--window-size", "2", "--n-pred-steps", "1", *extra, "--output", out,
    )  # fmt: skip


def _follow_choice(question, index, out):
    argv = question["answer"]["argv"][1:-1] + question["choices"][index]["args"]
    argv[argv.index("--output") + 1] = str(out)
    return _run(*argv)


@pytest.mark.parametrize("policy", ["chronological", "row_order", "entity"])
def test_an_unused_clock_is_asked_about_first(tmp_path, policy):
    """clock-unused: a plan never leaves a clock it was not given unused without asking, whatever its split."""
    tmp_path = tmp_path.resolve()
    path = _clock_source(tmp_path, entities=policy == "entity")
    entity = ("--sample-id", "unit") if policy == "entity" else ()
    response = _forecast(path, tmp_path / "out", "--split-policy", policy, *entity)
    (question,) = [item for item in response["questions"] if item["reason"] == "CLOCK_UNDECLARED"]
    assert [choice["value"] for choice in question["choices"]] == ["time", "rows_are_time"], question
    assert question["details"]["candidates"] == ["time"]
    clocked = _follow_choice(question, 0, tmp_path / "clocked")
    assert clocked["status"] == "ok", clocked
    assert json.loads(Path(_plan_path(clocked)).read_text())["roles"]["timestamp_col"] == "time"
    rows = _follow_choice(question, 1, tmp_path / "rows")
    assert rows["status"] == "ok", rows
    plan = json.loads(Path(_plan_path(rows)).read_text())
    assert plan["roles"]["timestamp_col"] is None and plan["request"]["rows_are_time"] is True


@pytest.mark.parametrize("policy", ["entity", "entity_chronological"])
def test_clockless_entities_need_rows_declared_as_time(tmp_path, policy):
    """clockless-entity: an entity split no longer stands in for the declaration that rows are time."""
    tmp_path = tmp_path.resolve()
    path = _clock_source(tmp_path, clocked=False, entities=True)
    response = _forecast(path, tmp_path / "out", "--sample-id", "unit", "--split-policy", policy)
    (question,) = [item for item in response["questions"] if item["reason"] == "CLOCK_UNDECLARED"]
    assert [choice["value"] for choice in question["choices"]] == ["other_column", "rows_are_time"], question
    declared = _follow_choice(question, 1, tmp_path / "rows")
    assert declared["status"] == "ok", declared
    assert json.loads(Path(_plan_path(declared)).read_text())["request"]["rows_are_time"] is True


def test_row_order_alone_declares_a_clockless_series(tmp_path):
    """row-order-clockless: for one series without a clock, a row_order split is the declaration, unrecorded."""
    tmp_path = tmp_path.resolve()
    path = _clock_source(tmp_path, clocked=False)
    response = _forecast(path, tmp_path / "out", "--split-policy", "row_order")
    assert response["status"] == "ok" and not response.get("questions"), response
    plan = json.loads(Path(_plan_path(response)).read_text())
    assert plan["split"]["policy"] == "row_order" and "rows_are_time" not in plan["request"]
    chronological = _forecast(path, tmp_path / "again", "--split-policy", "chronological")
    assert [item["reason"] for item in chronological["questions"]] == ["CLOCK_UNDECLARED"], chronological
