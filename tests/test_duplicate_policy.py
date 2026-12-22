"""Repeated times, words in measurements and text columns: each advice leads to a plan, never back to where it started."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import random
import shlex

import pytest

from ai4ts.data_protocols.preparation.duplicates import keep_row
from tests.test_reader_conformance import _run

READ = ("--timestamp-column", "time", "--timestamp-format", "%d/%m/%Y %H:%M", "--timezone", "UTC")
COMMA = ("--reading", "load", '{"decimal": ","}')


def _day_first(path, rows, header="time,load"):
    path.write_text(header + "\n" + "".join(f"{row}\n" for row in rows), encoding="utf-8")
    return path


def _reasons(response, kind="diagnostics"):
    return [item["reason"] for item in response.get(kind, [])]


def _record(root):
    return json.loads((root / "result.json").read_text(encoding="utf-8"))


def test_one_rule_keeps_a_whole_row_and_records_the_others():
    dropped = {"retained": 7, "reason": "unselected-duplicate"}
    assert keep_row([2, 5, 7], "keep-last") == (7, [{"row": 2, **dropped}, {"row": 5, **dropped}])
    assert keep_row([2, 5], "keep-first") == (2, [{"row": 5, "retained": 2, "reason": "unselected-duplicate"}])
    assert keep_row([3], "keep-last") == (3, [])


@pytest.mark.parametrize("policy, kept", [("keep-first", "1.5"), ("keep-last", "9.5")])
def test_a_composition_keeps_one_row_of_a_repeated_time_and_reads_its_values(tmp_path, policy, kept):
    """The refusal of a repeated time and the reading of its cells are answered by one command."""
    rows = ['13/01/2024 00:00,"0,5"', '13/01/2024 01:00,"1,5"', '13/01/2024 01:00,"9,5"', '13/01/2024 02:00,"2,5"']
    path = _day_first(tmp_path / "source.csv", rows)
    base = ("data", "compose", "--input", path, *READ, *COMMA, "--single-series")
    refused = _run(*base, "--output", tmp_path / "refused")
    assert _reasons(refused) == ["SOURCE_TIMESTAMP_MISMATCH"], refused
    assert (
        "--duplicate-policy" in refused["diagnostics"][0]["fix"] and "data compose" in refused["diagnostics"][0]["fix"]
    )
    out = tmp_path / "composed"
    response = _run(*base, "--duplicate-policy", policy, "--output", out)
    assert response["status"] == "ok", response
    facts = {key: response["data"][key] for key in ("rows", "duplicate_policy", "unselected_duplicates")}
    assert facts == {"rows": 3, "duplicate_policy": policy, "unselected_duplicates": 1}
    assert (out / "data.csv").read_text().splitlines()[1:] == [
        "2024-01-13T00:00:00Z,0.5", f"2024-01-13T01:00:00Z,{kept}", "2024-01-13T02:00:00Z,2.5",
    ]  # fmt: skip
    assert _run("data", "inspect", "--result", out)["status"] == "ok"
    planned = _run("data", "temporal", "plan", "--result", out, "--mode", "normalize", "--features", "load",
                   "--output", tmp_path / "plan")  # fmt: skip
    assert planned["status"] == "ok", planned


def test_first_and_last_follow_the_order_of_the_inputs_within_each_entity(tmp_path):
    first = _day_first(tmp_path / "a.csv", ["13/01/2024 00:00,x,1", "13/01/2024 00:00,y,2"], "time,site,load")
    again = _day_first(
        tmp_path / "b.csv", ["13/01/2024 00:00,x,3", "13/01/2024 01:00,x,4", "13/01/2024 00:00,y,5"], "time,site,load"
    )
    wanted = {"keep-first": ["x,1", "y,2", "x,4"], "keep-last": ["x,3", "x,4", "y,5"]}
    counts = {"keep-first": [(2, 0), (1, 2)], "keep-last": [(0, 0), (3, 0)]}
    for policy, rows in wanted.items():
        out = tmp_path / policy
        response = _run("data", "compose", "--input", first, "--input", again, *READ, "--sample-id", "site",
                        "--duplicate-policy", policy, "--output", out)  # fmt: skip
        assert response["status"] == "ok", response
        assert [line.split(",", 1)[1] for line in (out / "data.csv").read_text().splitlines()[1:]] == rows
        record = _record(out)
        assert [(item["rows"], item["output_start"]) for item in record["sources"]] == counts[policy]
        assert [item["row"] for item in record["discarded"]] == ([2, 4] if policy == "keep-first" else [0, 1])
        assert _run("data", "inspect", "--result", out)["status"] == "ok"


@pytest.mark.parametrize("seed", range(4))
def test_compose_temporal_and_reshape_keep_the_same_rows(tmp_path, seed):
    """The three commands share one rule, so a policy means the same rows wherever it is declared."""
    pick = random.Random(seed)
    times = sorted(pick.choices(range(12), k=20))
    pick.shuffle(times)
    wide, long = tmp_path / "wide.csv", tmp_path / "long.csv"
    clock = [f"2024-01-01T{hour:02d}:00:00Z" for hour in times]
    wide.write_text("time,load\n" + "".join(f"{at},{row}\n" for row, at in enumerate(clock)))
    long.write_text("time,name,value\n" + "".join(f"{at},load,{row}\n" for row, at in enumerate(clock)))
    policy = pick.choice(["keep-first", "keep-last"])
    declared = ("--duplicate-policy", policy)
    composed = _run("data", "compose", "--input", wide, "--timestamp-column", "time", "--single-series", *declared,
                    "--output", tmp_path / "composed")  # fmt: skip
    plans = {
        "temporal": (wide, "--mode", "normalize", "--timestamp", "time", "--features", "load"),
        "reshape": (long, "--timestamp", "time", "--variable", "name", "--value", "value", "--feature", "load"),
    }
    kept = {"compose": tmp_path / "composed" / "data.csv"}
    assert composed["status"] == "ok", composed
    for name, (source, *options) in plans.items():
        planned = _run(
            "data", name, "plan", "--input", source, *options, *declared, "--output", tmp_path / f"{name}-plan"
        )
        assert planned["status"] == "ok" and not planned.get("questions"), planned
        ran = _run("data", name, "run", "--input", source, "--plan", tmp_path / f"{name}-plan" / "plan.json",
                   "--output", tmp_path / name)  # fmt: skip
        assert ran["status"] == "ok", ran
        kept[name] = tmp_path / name / "data.csv"
    rows = {name: sorted(path.read_text().splitlines()[1:]) for name, path in kept.items()}
    assert [float(row.split(",")[1]) for row in rows["compose"]] == [
        float(row.split(",")[1]) for row in rows["temporal"]
    ]
    assert [float(row.split(",")[1]) for row in rows["compose"]] == [
        float(row.split(",")[1]) for row in rows["reshape"]
    ]


def test_a_composition_policy_needs_a_timeline_and_leaves_no_trace_when_absent(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("time,load\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n")
    clock = ("data", "compose", "--input", path, "--timestamp-column", "time")
    refused = _run(*clock, "--duplicate-policy", "keep-last", "--output", tmp_path / "none")
    assert _reasons(refused) == ["COMPOSITION_OPTIONS_INVALID"] and not (tmp_path / "none").exists(), refused
    rows = _run("data", "compose", "--input", path, "--rows-are-time", "--single-series", "--duplicate-policy",
                "keep-last", "--output", tmp_path / "rows")  # fmt: skip
    assert _reasons(rows) == ["COMPOSITION_OPTIONS_INVALID"], rows
    plain = _run(*clock, "--single-series", "--output", tmp_path / "plain")
    assert plain["status"] == "ok" and not {"duplicate_policy", "discarded"} & _record(tmp_path / "plain").keys()


def test_a_source_that_changes_between_the_two_passes_is_refused(tmp_path, monkeypatch):
    from ai4ts.data_protocols.preparation import composition

    path = tmp_path / "source.csv"
    path.write_text("time,load\n2024-01-01T00:00:00Z,1\n2024-01-01T00:00:00Z,2\n")

    def swapped(rows, policy):
        path.write_text("time,load\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n")
        return keep_row(rows, policy)

    monkeypatch.setattr(composition, "keep_row", swapped)
    with pytest.raises(ValueError, match="Source changed during composition"):
        composition.compose_sources([path], output=tmp_path / "out", timestamp_column="time", single_series=True,
                                    duplicate_policy="keep-last")  # fmt: skip
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["policy", "discarded"])
def test_a_changed_record_of_the_dropped_rows_is_refused(tmp_path, change):
    path = tmp_path / "source.csv"
    path.write_text("time,load\n2024-01-01T00:00:00Z,1\n2024-01-01T00:00:00Z,2\n2024-01-01T01:00:00Z,3\n")
    out = tmp_path / "composed"
    _run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", "--duplicate-policy",
         "keep-last", "--output", out)  # fmt: skip
    record = _record(out)
    record.update({"policy": {"duplicate_policy": "keep-first"}, "discarded": {"discarded": []}}[change])
    (out / "result.json").write_text(json.dumps(record), encoding="utf-8")
    assert _run("data", "inspect", "--result", out)["status"] == "error"


@pytest.mark.parametrize("mode", [("normalize",), ("regularize", "--frequency", "1h"),
                                  ("aggregate", "--frequency", "2h", "--reducers", "load=mean")])  # fmt: skip
def test_a_declared_policy_settles_the_repeated_times_of_one_series(tmp_path, mode):
    """With the policy the plan is ready and asks nothing; a column that may separate series is still asked about."""
    path = tmp_path / "source.csv"
    rows = ["2024-01-01T00:00:00Z,1", "2024-01-01T01:00:00Z,2", "2024-01-01T01:00:00Z,2", "2024-01-01T02:00:00Z,3"]
    path.write_text("time,load\n" + "\n".join(rows) + "\n")
    options = ("--mode", *mode, "--timestamp", "time", "--features", "load")
    base = ("data", "temporal", "plan", "--input", path, *options)
    assert _reasons(_run(*base, "--output", tmp_path / "none")) == ["SOURCE_TIMESTAMP_MISMATCH"]
    settled = _run(*base, "--duplicate-policy", "keep-last", "--output", tmp_path / "settled")
    assert settled["status"] == "ok" and not settled.get("questions"), settled
    path.write_text("time,load,site\n" + "\n".join(f"{row},{'ab'[i == 2]}" for i, row in enumerate(rows)) + "\n")
    if mode[0] != "aggregate":  # an aggregate refuses metadata that varies within a bucket first
        two = _run(*base, "--duplicate-policy", "keep-last", "--output", tmp_path / "two")
        assert _reasons(two, "questions") == ["ENTITY_AMBIGUOUS"], two


def test_the_question_about_repeated_times_offers_one_series_with_a_policy(tmp_path):
    """Each printed answer runs as it is; for a long table it stays on the reshape plan."""
    wide, long = tmp_path / "wide.csv", tmp_path / "long.csv"
    wide.write_text("time,load\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n2024-01-01T01:00:00Z,2\n")
    asked = _run("data", "plan", "--input", wide, "--task", "imputation", "--timestamp", "time", "--features", "load",
                 "--output", tmp_path / "plan")  # fmt: skip
    (question,) = [item for item in asked["questions"] if item["reason"] == "ENTITY_UNDECLARED"]
    choices = {item["value"]: item for item in question["choices"]}
    for value in ("keep_first", "keep_last"):
        argv = [*choices[value]["argv"][1:-1]]
        argv[argv.index("--output") + 1] = str(tmp_path / value)
        assert _run(*argv)["status"] == "ok", shlex.join(argv)
        assert _record(tmp_path / value)["duplicate_policy"] == value.replace("_", "-")
    long.write_text(
        "time,name,value\n2024-01-01 00:00:00,load,1\n2024-01-01 01:00:00,load,2\n2024-01-01 01:00:00,load,2\n"
    )
    asked = _run("data", "reshape", "plan", "--input", long, "--timestamp", "time", "--variable", "name", "--value",
                 "value", "--feature", "load", "--output", tmp_path / "long-plan")  # fmt: skip
    (question,) = [item for item in asked["questions"] if item["reason"] == "ENTITY_UNDECLARED"]
    (last,) = [item for item in question["choices"] if item["value"] == "keep_last"]
    planned = _run(*last["argv"][1:-1], "--timezone", "UTC")
    assert planned["status"] == "ok" and not planned.get("questions"), planned


def test_a_column_that_differs_between_repeats_may_still_belong_to_one_series(tmp_path):
    """Two observations of one instant differ in some column; answering that there is one series needs no entity."""
    path = tmp_path / "source.csv"
    path.write_text(
        "time,load,mode\n2024-01-01T00:00:00Z,1,low\n2024-01-01T01:00:00Z,2,low\n2024-01-01T01:00:00Z,2,high\n"
    )
    asked = _run("data", "plan", "--input", path, "--task", "imputation", "--timestamp", "time", "--features", "load",
                 "--output", tmp_path / "plan")  # fmt: skip
    (question,) = [item for item in asked["questions"] if item["reason"] == "ENTITY_AMBIGUOUS"]
    choices = {item["value"]: item for item in question["choices"]}
    assert list(choices) == ["mode", "keep_first", "keep_last"], question
    composed = _run(*choices["keep_last"]["argv"][1:-1])
    assert composed["status"] == "ok" and composed["data"]["rows"] == 2, composed


def test_words_beside_numbers_with_separators_are_the_only_ones_named(tmp_path):
    path = tmp_path / "source.csv"
    cells = ["sensor off" if row % 9 == 4 else f'"1.23{row % 10},5"' for row in range(30)]
    path.write_text(
        "time,load\n" + "".join(f"2024-01-{1 + r // 24:02d}T{r % 24:02d}:00:00Z,{c}\n" for r, c in enumerate(cells))
    )
    base = ("--timestamp", "time", "--features", "load", "--output")
    refused = _run("data", "plan", "--input", path, "--task", "imputation", *base, tmp_path / "plan")
    assert refused["diagnostics"][0]["details"]["spellings"] == ["sensor off"], refused
    gridded = _run("data", "temporal", "plan", "--input", path, "--mode", "normalize", *base, tmp_path / "grid")
    assert not gridded["diagnostics"][0]["fix"].startswith("Leave"), gridded


@pytest.mark.parametrize("task", ["imputation", "anomaly_detection", "forecasting"])
def test_words_in_a_measurement_are_named_and_never_drop_it(tmp_path, task):
    path = tmp_path / "source.csv"
    cells = ["sensor off" if row % 9 == 4 else "offline?" if row == 7 else f"{row}.5" for row in range(40)]
    path.write_text(
        "time,load\n" + "".join(f"2024-01-{1 + r // 24:02d}T{r % 24:02d}:00:00Z,{c}\n" for r, c in enumerate(cells))
    )
    refused = _run("data", "plan", "--input", path, "--task", task, "--timestamp", "time", "--features", "load",
                   "--target-features", "load", "--output", tmp_path / "plan") if task == "forecasting" else _run(
                   "data", "plan", "--input", path, "--task", task, "--timestamp", "time", "--features", "load",
                   "--output", tmp_path / "plan")  # fmt: skip
    (item,) = refused["diagnostics"]
    assert item["reason"] == "ARRAY_VALUES_INVALID" and "Never drop a measurement" in item["fix"], item
    assert item["details"] == {
        "check": "numeric", "column": "load", "count": 5, "spellings": ["offline?", "sensor off"], "spellings_total": 2,
    }  # fmt: skip
    rule = json.dumps({"missing": item["details"]["spellings"]})
    composed = _run("data", "compose", "--input", path, "--timestamp-column", "time", "--single-series", "--reading",
                    "load", rule, "--output", tmp_path / "composed")  # fmt: skip
    assert composed["status"] == "ok", composed


def test_a_text_column_is_told_that_it_cannot_pass_a_temporal_plan(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text(
        "time,load,mode\n" + "".join(f"2024-01-01T{h:02d}:00:00Z,{h},{['low', 'high'][h % 2]}\n" for h in (0, 1, 3, 4))
    )
    base = (
        "data",
        "temporal",
        "plan",
        "--input",
        path,
        "--mode",
        "regularize",
        "--frequency",
        "1h",
        "--timestamp",
        "time",
    )
    text = _run(*base, "--features", "load,mode", "--output", tmp_path / "text")
    (item,) = text["diagnostics"]
    assert (item["reason"], item["details"]) == ("MEASUREMENT_UNREADABLE", {"column": "mode"}), item
    assert item["fix"].startswith("Leave details.column out of --features"), item
    planned = _run(*base, "--features", "load", "--drop-columns", "mode", "--output", tmp_path / "plan")
    assert planned["status"] == "ok", planned
    _run(
        "data",
        "temporal",
        "run",
        "--input",
        path,
        "--plan",
        tmp_path / "plan" / "plan.json",
        "--output",
        tmp_path / "grid",
    )
    later = _run("data", "plan", "--result", tmp_path / "grid", "--task", "imputation", "--features", "load,mode",
                 "--output", tmp_path / "later")  # fmt: skip
    (item,) = later["diagnostics"]
    assert (item["reason"], item["details"]["column"]) == ("PLAN_OVERRIDE_MISMATCH", "mode"), item
    assert "text column cannot pass a temporal plan" in item["fix"], item
