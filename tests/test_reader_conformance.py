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
    response = json.loads(result.stdout)
    if not response["complete"] and "detail" in response:  # a response over the stdout bound is in its detail file
        response = json.loads(Path(response["detail"]["path"]).read_text(encoding="utf-8"))
    return response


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


READINGS = [name for name in CLASSES if name not in ("label-flag", "row-index")]
WINDOW = ("--window_size", "4", "--n_pred_steps", "2", "--split_policy", "chronological")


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
            "--target_features",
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
    assert response["status"] in ("needs_input", "error") and _named(response, column), response
    for item in response.get("diagnostics", []):
        if item["severity"] == "error":
            assert item.get("reason") or item.get("cause", {}).get("reason"), item  # a refusal states why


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


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("reader", INFERRED)
def test_an_inferred_reading_is_never_a_silent_default(tmp_path, reader, name):
    path, column, task = _source(tmp_path, name)
    response = _run(*INFERRED[reader](path, task, tmp_path / "out"))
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
}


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
            "--target_features",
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
        (question,) = response["questions"]
        asked.append(question["reason"])
        if question.get("choices"):
            argv = question["choices"][0]["argv"][1:-1]  # each choice is the whole command, ending in --json
        else:
            argv = [*question["answer"]["argv"][1:-1], question["answer"]["option"], "UTC"]
    assert asked == ["TIMESTAMP_FORMAT_UNDECLARED", "TIMEZONE_UNDECLARED", "VALUE_READING_UNDECLARED"]
    assert response["status"] == "ok", response
    plan = response["data"]["artifacts"]["plan"]["path"]
    run = _run("data", "reshape", "run", "--input", path, "--plan", plan, "--output", tmp_path / "result")
    assert run["status"] == "ok", run
    rows = (tmp_path / "result" / "data.csv").read_text().splitlines()
    assert rows[:3] == ["time,a", "2024-01-02T00:00:00Z,1.5", "2024-01-02T01:00:00Z,"]
    assert _run("data", "inspect", "--result", tmp_path / "result")["status"] == "ok"


def test_temporal_task_without_a_clock_asks(tmp_path):
    path = tmp_path / "steps.csv"
    path.write_text("y,z\n" + "".join(f"{i},{i % 3}\n" for i in range(ROWS)))
    response = _run("data", "profile", "--input", path, "--task", "imputation")
    assert response["status"] == "needs_input" and _named(response, "clock"), response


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
