"""Counter increments beside their levels: one definition in every temporal mode, asked about at resets, verified."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import math
import random

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.data_protocols.temporal.increments import counter_increments
from ai4ts.data_protocols.temporal.plans import create_temporal_plan
from ai4ts.tsa_cli_core import load_child

NAN = math.nan


def reference(rows, resets):
    """The definition, written once more for one entity: ROWS holds the readings of each output row."""
    out, last, at = [], None, None
    for i, row in enumerate(rows):
        total, usable, seen = [], True, False
        for value in row:
            if math.isnan(value):
                continue
            seen = True
            if last is None:
                usable = False
            else:
                step = value - last
                if at < i - 1:
                    usable = False
                if value < last and value < last / 2:
                    step, usable = (value, usable) if resets == "restart" else (step, False)
                total.append(step)
            last, at = value, i
        out.append(math.fsum(total) if seen and usable else NAN)
    return out


TABLE = [
    ([[1, 3], [4, 6], [9, 10]], [NAN, 3, 4], [NAN, 3, 4]),
    ([[1, 3], [4, NAN, 9], [9, 10]], [NAN, 6, 1], [NAN, 6, 1]),
    ([[1, 3], [], [9, 10], [12]], [NAN, NAN, NAN, 2], [NAN, NAN, NAN, 2]),
    ([[880, 890], [900, 0, 50], [60, 70]], [NAN, 60, 20], [NAN, NAN, 20]),
    ([[1, 3], [2.5, 6], [9, 10]], [NAN, 3, 4], [NAN, 3, 4]),
]
MODES = {
    "normalize": (),
    "regularize": ("--frequency", "10min"),
    "aggregate": ("--frequency", "1h", "--reducers", "load=mean,meter=last"),
}


def same(left, right):
    return len(left) == len(right) and all(a == b or (math.isnan(a) and math.isnan(b)) for a, b in zip(left, right))


def run(*args, code=0):
    reply = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert reply.exit_code == code, reply.output
    return load_child(reply.stdout)


def stamp(minutes):
    return f"2024-01-01T{minutes // 60:02d}:{minutes % 60:02d}:00Z"


def write(path, records, header=("time", "load", "meter")):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)
    return path


def table_source(path, rows, mode):
    """One reading per row in time order: an hour per output row when aggregated, ten minutes per reading otherwise."""
    records = []
    if mode == "aggregate":
        for hour, row in enumerate(rows):
            records += [[stamp(60 * hour + 10 * (j + 1)), 1, "" if math.isnan(v) else v] for j, v in enumerate(row)]
        return write(path, records), rows
    flat = [[v] for row in rows for v in (row or [None])]
    for step, row in enumerate(flat):
        if row != [None]:
            records.append([stamp(10 * step), 1, "" if math.isnan(row[0]) else row[0]])
    if mode == "normalize":
        flat = [row for row in flat if row != [None]]
    return write(path, records), [[] if row == [None] else row for row in flat]


def plan_and_run(tmp_path, path, mode, *extra, name="r"):
    planned = run("data", "temporal", "plan", "--input", path, "--mode", mode, "--timestamp", "time",
                  "--features", "load,meter", *MODES[mode], *extra, "--output", tmp_path / f"{name}-plan")  # fmt: skip
    assert planned["status"] == "ok", planned
    root = tmp_path / f"{name}-result"
    ran = run("data", "temporal", "run", "--input", path, "--plan", tmp_path / f"{name}-plan" / "plan.json",
              "--output", root)  # fmt: skip
    assert ran["status"] == "ok", ran
    assert run("data", "inspect", "--result", root)["status"] == "ok"
    return planned, root


def column(root, name="meter@increment"):
    with (root / "data.csv").open(encoding="utf-8") as stream:
        return [float(row[name]) if row[name] else NAN for row in csv.DictReader(stream)]


@pytest.mark.parametrize("rows, restart, missing", TABLE)
def test_the_definition_table(rows, restart, missing):
    for policy, expected in (("restart", restart), ("missing", missing)):
        values, members = {}, []
        for row in rows:
            members.append(list(range(len(values), len(values) + len(row))))
            values.update({len(values) + i: v for i, v in enumerate(row)})
        cells, _ = counter_increments(members, values, policy)
        assert same([cell[0] for cell in cells], expected)
        assert same(reference(rows, policy), expected)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("policy", ["restart", "missing"])
@pytest.mark.parametrize("case", range(len(TABLE)))
def test_the_table_through_the_cli_in_every_mode(tmp_path, mode, policy, case):
    rows, restart, missing = TABLE[case]
    path, placed = table_source(tmp_path / "meter.csv", rows, mode)
    planned, root = plan_and_run(tmp_path, path, mode, "--increments", "meter", "--counter-resets", policy)
    expected = (restart if policy == "restart" else missing) if mode == "aggregate" else reference(placed, policy)
    assert same(column(root), expected), (column(root), expected)
    (counts,) = planned["data"]["impact"]["increments"]
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    assert result["increments"] == [counts] and counts["missing_increments"] == sum(map(math.isnan, expected))
    assert result["roles"]["feature_cols"] == ["load", "meter", "meter@increment"]
    plan = json.loads((tmp_path / "r-plan" / "plan.json").read_text(encoding="utf-8"))
    assert plan["roles"]["feature_cols"] == ["load", "meter"]
    assert plan["request"]["counter_resets"] == {"meter": policy}
    assert column(root, "meter")  # the level stays beside its increment


def test_two_entities_unsorted_with_duplicates_and_two_counters(tmp_path):
    """Increments are computed inside each entity, in time order, on the rows the duplicate policy keeps."""
    records = []
    readings = {"a": [(5, 10, 100), (25, 12, 104), (70, 15, 20), (95, 16, 22), (190, 20, 30)],
                "b": [(0, 1, 7), (50, 2, 9), (65, 0.5, 11), (130, 3, 12)]}  # fmt: skip
    for entity, items in readings.items():
        records += [[stamp(m), entity, 1, meter, gauge] for m, meter, gauge in items]
    random.Random(3).shuffle(records)
    records.remove([stamp(25), "a", 1, 12, 104])
    records += [[stamp(25), "a", 1, 99, 99], [stamp(25), "a", 1, 12, 104]]  # keep-last keeps the row written last
    path = write(tmp_path / "two.csv", records, ("time", "unit", "load", "meter", "gauge"))
    planned = run("data", "temporal", "plan", "--input", path, "--mode", "aggregate", "--timestamp", "time",
                  "--sample-id", "unit", "--features", "load,meter,gauge", "--frequency", "1h",
                  "--reducers", "load=mean,meter=last,gauge=sum", "--duplicate-policy", "keep-last",
                  "--increments", "gauge,meter", "--counter-resets", "restart", "--output", tmp_path / "p")  # fmt: skip
    assert planned["status"] == "ok", planned
    root = tmp_path / "out"
    assert run("data", "temporal", "run", "--input", path, "--plan", tmp_path / "p" / "plan.json",
               "--output", root)["status"] == "ok"  # fmt: skip
    assert run("data", "inspect", "--result", root)["status"] == "ok"
    with (root / "data.csv").open(encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    assert list(table[0])[-2:] == ["gauge@increment", "meter@increment"]
    for entity, items in readings.items():
        hours = max(m for m, _, _ in items) // 60 + 1
        for position, name in ((1, "meter"), (2, "gauge")):
            rows = [[item[position] for item in items if item[0] // 60 == hour] for hour in range(hours)]
            got = [
                float(r[f"{name}@increment"]) if r[f"{name}@increment"] else NAN for r in table if r["unit"] == entity
            ]
            assert same(got, reference(rows, "restart")), (entity, name, got)
    counts = {item["column"]: item for item in planned["data"]["impact"]["increments"]}
    assert counts["meter"]["resets"] == 1 and counts["gauge"]["resets"] == 1, counts


@pytest.mark.parametrize("seed", range(25))
def test_rising_counters_without_gaps_add_up_to_their_rise(seed):
    draw = random.Random(seed)
    level, rows, values = draw.uniform(0, 1e3), [], {}
    for _ in range(draw.randint(2, 30)):
        row = []
        for _ in range(draw.randint(1, 4)):
            level += draw.choice([0.0, draw.uniform(0, 50)])
            values[len(values)] = level
            row.append(len(values) - 1)
        rows.append(row)
    cells, counts = counter_increments(rows, values, "missing")
    rise = math.fsum(cell[0] for cell in cells[1:])
    first_row_rise = values[rows[0][-1]] - values[rows[0][0]]
    assert math.isclose(rise + first_row_rise, values[len(values) - 1] - values[0], rel_tol=1e-9, abs_tol=1e-6)
    assert counts == {"resets": 0, "corrections": 0, "missing_increments": 1}


@pytest.mark.parametrize("seed", range(25))
def test_a_later_reading_never_changes_an_earlier_increment(seed):
    draw = random.Random(seed)
    rows, values = [], {}
    for _ in range(draw.randint(3, 20)):
        row = []
        for _ in range(draw.randint(0, 3)):
            values[len(values)] = draw.choice([NAN, draw.uniform(0, 100), draw.uniform(0, 5)])
            row.append(len(values) - 1)
        rows.append(row)
    later = [i for i, row in enumerate(rows) if row]
    if not later:
        return
    position = draw.choice(later)
    changed = {**values, rows[position][-1]: draw.uniform(-10, 200)}
    for policy in ("restart", "missing"):
        before, _ = counter_increments(rows, values, policy)
        after, _ = counter_increments(rows, changed, policy)
        assert [str(cell) for cell in before[:position]] == [str(cell) for cell in after[:position]]


def test_a_reset_is_asked_and_each_answer_runs_as_printed(tmp_path):
    path, _ = table_source(tmp_path / "meter.csv", TABLE[3][0], "aggregate")
    args = ("data", "temporal", "plan", "--input", path, "--mode", "aggregate", "--timestamp", "time", "--features",
            "load,meter", *MODES["aggregate"], "--increments", "meter", "--output", tmp_path / "asked")  # fmt: skip
    asked = run(*args)
    assert asked["status"] == "needs_input", asked
    (question,) = asked["questions"]
    assert question["reason"] == "COUNTER_RESET_UNDECLARED"
    assert question["details"] == {"columns": ["meter"], "columns_total": 1, "resets": 1}, question
    assert [(c["value"], c["label"]) for c in question["choices"]] == [
        ("restart", "the counter restarted from zero"),
        ("missing", "leave the increment of that step missing"),
    ]
    for choice, expected in zip(question["choices"], TABLE[3][1:], strict=True):
        argv = question["answer"]["argv"][1:-1] + choice["args"]
        argv[argv.index("--output") + 1] = str(tmp_path / f"answer-{choice['value']}")
        answered = run(*argv)
        assert answered["status"] == "ok", answered
        root = tmp_path / f"run-{choice['value']}"
        plan = tmp_path / f"answer-{choice['value']}" / "plan.json"
        assert run("data", "temporal", "run", "--input", path, "--plan", plan, "--output", root)["status"] == "ok"
        assert same(column(root), expected)


def test_no_reset_asks_nothing_and_a_policy_is_still_accepted(tmp_path):
    path, _ = table_source(tmp_path / "meter.csv", TABLE[0][0], "aggregate")
    _, quiet = plan_and_run(tmp_path, path, "aggregate", "--increments", "meter", name="quiet")
    _, given = plan_and_run(tmp_path, path, "aggregate", "--increments", "meter", "--counter-resets", "missing")
    assert same(column(quiet), column(given)) and same(column(quiet), TABLE[0][1])
    plan = json.loads((tmp_path / "quiet-plan" / "plan.json").read_text(encoding="utf-8"))
    assert plan["request"]["counter_resets"] is None


REFUSALS = {
    "not a feature": (("--increments", "other"), "increments", "Name each counter once in --increments, and only if --features lists it."),
    "named twice": (("--increments", "meter,meter"), "increments", "Name each counter once in --increments, and only if --features lists it."),
    "policy alone": (("--counter-resets", "restart"), "counter_resets_alone",
                     "Add --increments naming the counters whose resets --counter-resets reads, or remove --counter-resets."),
    "column exists": (("--increments", "meter"), "increment_column",
                      "Rename the source column meter@increment, or remove meter from --increments."),
}  # fmt: skip


@pytest.mark.parametrize("case", REFUSALS)
def test_each_refusal_states_its_fix(tmp_path, case):
    extra, check, fix = REFUSALS[case]
    header = ("time", "load", "meter", "meter@increment") if check == "increment_column" else ("time", "load", "meter")
    path = write(tmp_path / "meter.csv", [[stamp(10 * i), 1, i, ""][: len(header)] for i in range(4)], header)
    refused = run("data", "temporal", "plan", "--input", path, "--mode", "normalize", "--timestamp", "time",
                  "--features", "load,meter", *extra, "--output", tmp_path / "p", code=2)  # fmt: skip
    (item,) = [item for item in refused["diagnostics"] if item["severity"] == "error"]
    assert item["reason"] == "PLAN_OPTIONS_INVALID" and item["details"]["check"] == check, item
    assert item["fix"] == fix, item


def test_a_policy_mapping_must_name_each_counter(tmp_path):
    path = write(tmp_path / "meter.csv", [[stamp(10 * i), 1, i] for i in range(4)])
    roles = {"sample_id_col": None, "timestamp_col": "time", "feature_cols": ["load", "meter"], "label_col": None}
    for resets in ({"meter": "later"}, {"load": "restart"}, "restart"):
        plan = create_temporal_plan(path, mode="normalize", roles=roles, increments=["meter"], counter_resets=resets)
        assert plan["status"] == "blocked", plan
        assert plan["diagnostics"][0]["details"] == {"check": "counter_resets"}, plan


def _reseal(root, name):
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    result["files"][name] = file_sha256(root / name)
    if name == "data.csv":
        result["derived_sha256"] = file_sha256(root / name)
    (root / "result.json").write_text(json.dumps(result), encoding="utf-8")


@pytest.mark.parametrize("target", ["data.csv", "lineage.jsonl"])
def test_an_increment_changed_by_hand_fails_verification(tmp_path, target):
    path, _ = table_source(tmp_path / "meter.csv", TABLE[3][0], "aggregate")
    _, root = plan_and_run(tmp_path, path, "aggregate", "--increments", "meter", "--counter-resets", "restart")
    text = (root / target).read_text(encoding="utf-8")
    if target == "data.csv":
        changed = text.replace(",50,60", ",50,61")
    else:
        changed = text.replace('"contributors": [1, 2, 3, 4], "unknown_reason": null', '"contributors": [2, 3, 4], '
                               '"unknown_reason": null')  # fmt: skip
    assert changed != text
    (root / target).write_text(changed, encoding="utf-8")
    _reseal(root, target)
    refused = run("data", "inspect", "--result", root, code=1)
    (item,) = [item for item in refused["diagnostics"] if item["severity"] == "error"]
    check = "increment_value" if target == "data.csv" else "increment_lineage"
    assert item["reason"] == "ANALYSIS_BINDING_MISMATCH" and item["details"]["check"] == check, item


BASE = (
    "time,unit,load,meter\n2024-01-01T00:00:00Z,a,1.5,100\n2024-01-01T00:20:00Z,a,2.0,103\n"
    "2024-01-01T01:10:00Z,a,1.0,110\n2024-01-01T02:40:00Z,a,3.0,111\n2024-01-01T00:00:00Z,b,0.5,7\n"
    "2024-01-01T00:40:00Z,b,,9\n2024-01-01T01:30:00Z,b,2.5,12\n"
)
DIGESTS = {
    "normalize": ({}, "d13dc4de329db8c3ea9a79ca02134da979c072f8fd741e487a491e0aafec1cec"),
    "regularize": ({"frequency": "10min"}, "263ad8850bb8fe180a44f23e1fbb3fb6a743e1abc6a00efe276dbe933c79fa9a"),
    "aggregate": (
        {"frequency": "1h", "reducers": {"load": "mean", "meter": "last"}},
        "7c100747ba6e3c5ae501c825c4831be740d44f9e4dbee462e40fd4484882f0a0",
    ),
}


@pytest.mark.parametrize("mode", DIGESTS)
def test_a_plan_without_increments_keeps_its_digest(tmp_path, mode):
    """The digests of plans made before increments existed, with the producer held fixed."""
    path = tmp_path / "base.csv"
    path.write_text(BASE, encoding="utf-8")
    identity = {"semantic_version": "temporal-1",
                "producer": {"code_sha256": "0" * 64, "package_version": "0", "pandas": "0", "numpy": "0"}}  # fmt: skip
    roles = {"sample_id_col": "unit", "timestamp_col": "time", "feature_cols": ["load", "meter"], "label_col": None}
    options, digest = DIGESTS[mode]
    plan = create_temporal_plan(path, mode=mode, roles=roles, _identity=identity, **options)
    assert plan["status"] == "ready" and plan["sha256"] == digest
    assert "increments" not in plan["request"] and "increments" not in plan["preview"]


def test_a_result_with_increments_reaches_data_plan_and_entity_selection(tmp_path):
    hours = [f"2024-01-{1 + h // 24:02d}T{h % 24:02d}:00:00Z" for h in range(48)]
    records = [[hours[h], unit, 1, 10 * h + ord(unit)] for unit in ("a", "b", "c") for h in range(48)]
    path = write(tmp_path / "meter.csv", [[t, u, load, meter] for t, u, load, meter in records],
                 ("time", "unit", "load", "meter"))  # fmt: skip
    units = tmp_path / "units.json"
    units.write_text(json.dumps({"load": "kW", "meter": "kWh"}), encoding="utf-8")
    planned = run("data", "temporal", "plan", "--input", path, "--mode", "normalize", "--timestamp", "time",
                  "--sample-id", "unit", "--features", "load,meter", "--units", units, "--increments", "meter",
                  "--output", tmp_path / "p")  # fmt: skip
    assert planned["status"] == "ok", planned
    root = tmp_path / "result"
    assert run("data", "temporal", "run", "--input", path, "--plan", tmp_path / "p" / "plan.json",
               "--output", root)["status"] == "ok"  # fmt: skip
    semantics = json.loads((root / "feature-semantics.json").read_text(encoding="utf-8"))
    assert semantics["feature_columns"] == ["load", "meter", "meter@increment"]
    assert semantics["units"]["meter@increment"] == "kWh"
    downstream = run("data", "plan", "--result", root, "--task", "forecasting", "--sample-id", "unit", "--timestamp",
                     "time", "--features", "load,meter@increment",
                     "--target-features", "meter@increment", "--window-size", "2", "--n-pred-steps", "1",
                     "--split-policy", "entity_chronological", "--output", tmp_path / "forecast")  # fmt: skip
    assert downstream["status"] == "ok", downstream
    selected = run("data", "select-entities", "--result", root, "--sample-id", "unit", "--timestamp", "time",
                   "--max-entities", "1", "--seed", "7", "--output", tmp_path / "one")  # fmt: skip
    assert selected["status"] == "ok", selected
    with (tmp_path / "one" / "data.csv").open(encoding="utf-8") as stream:
        assert "meter@increment" in next(csv.reader(stream))
