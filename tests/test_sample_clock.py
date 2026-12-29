"""Windows of several timelines are cut at the same times once their real starts are known."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from ai4ts.evaluation.anomaly import build_plan
from ai4ts.evaluation.anomaly_bootstrap import period_overlap
from ai4ts.evaluation.classification_bootstrap import plan_bootstrap
from ai4ts.evaluation.periods import overlapping_series
from ai4ts.evaluation.sample_provenance import Clock, read_clock
from ai4ts.evaluation.samples import create_plan, validate_source
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

LENGTH = 4


def windows(tmp_path, first, counts, **columns):
    """Hourly windows of four steps, one after the other, on timelines that start FIRST hours into the study."""
    timelines = [name for name, count in counts.items() for _ in range(count)]
    starts = [LENGTH * i for count in counts.values() for i in range(count)]
    origin = pd.Timestamp("2031-03-01T00:00:00Z")
    hours = [first[name] + start for name, start in zip(timelines, starts, strict=True)]
    metadata = {
        "values": "windows.npy",
        "labels": [i % 2 for i in range(len(starts))],
        "timelines": timelines,
        "starts": starts,
        "start_times": [(origin + pd.Timedelta(hours=hour)).isoformat() for hour in hours],
        **columns,
    }
    np.save(tmp_path / "windows.npy", np.random.default_rng(0).normal(size=(len(starts), LENGTH, 1)))
    source = tmp_path / "source.json"
    source.write_text(json.dumps({key: value for key, value in metadata.items() if value is not None}))
    return source, np.asarray(hours), np.asarray(timelines)


@pytest.mark.parametrize("task", ["classification", "clustering"])
def test_no_timeline_is_fitted_in_a_period_in_which_another_is_tested(tmp_path, task):
    source, hours, timelines = windows(tmp_path, {"a": 0, "b": 170, "new": 700}, {"a": 200, "b": 150, "new": 25})
    plan = create_plan(source, task)
    train, val, test = (hours[plan["roles"][role]] for role in ("train", "val", "test"))
    assert plan["split_basis"] == "shared cutoff times"
    assert val.min() - (train.max() + LENGTH) >= LENGTH and test.min() - (val.max() + LENGTH) >= LENGTH
    assert len(test) >= 0.2 * len(hours) and set(timelines[plan["roles"]["test"]]) == {"a", "b", "new"}
    origin = pd.Timestamp("2031-03-01T00:00:00Z")
    assert plan["cutoffs"]["test"] == (origin + pd.Timedelta(hours=int(test.min()))).isoformat()
    assert plan["timelines_without_windows"] == {"train": ["new"], "val": ["new"]}
    assert sorted(sum(plan["roles"].values(), plan["purged"])) == list(range(len(hours)))
    validate_source(source, plan)

    # The same windows without their start times overlap, which is why the start times exist.
    blind, hours, _ = windows(
        tmp_path, {"a": 0, "b": 170, "new": 700}, {"a": 200, "b": 150, "new": 25}, start_times=None
    )
    plan = create_plan(blind, task)
    assert plan["split_basis"] == "timeline chronological" and "cutoffs" not in plan
    assert hours[plan["roles"]["train"]].max() > hours[plan["roles"]["test"]].min()


def test_one_timeline_gets_the_same_roles_with_and_without_start_times(tmp_path):
    plans = []
    for columns in ({}, {"start_times": None}):
        source, _, _ = windows(tmp_path, {"a": 0}, {"a": 203}, **columns)
        plans.append(create_plan(source, "classification", embargo=9))
    assert plans[0]["roles"] == plans[1]["roles"] and plans[0]["purged"] == plans[1]["purged"]


@pytest.mark.parametrize("shift", [0, 40])
def test_a_supplied_split_is_kept_and_its_overlap_is_named(tmp_path, shift):
    split = (["train"] * 60 + ["test"] * 40) * 2
    source, hours, _ = windows(tmp_path, {"a": 0, "b": shift}, {"a": 100, "b": 100}, split=split)
    plan = create_plan(source, "classification")
    assert plan["roles"]["test"] == [i for i, role in enumerate(split) if role == "test"]
    assert plan["split_basis"] == "provided train/test" and list(plan["cutoffs"]) == ["val"]
    assert hours[plan["roles"]["train"]].max() + 2 * LENGTH <= hours[plan["roles"]["val"]].min()
    # The later timeline is still being fitted when the test of the earlier one starts.
    assert plan["period_overlap"] == (["b"] if shift else [])
    validate_source(source, plan)


def test_interval_blocks_follow_the_clock(tmp_path):
    source, hours, _ = windows(tmp_path, {"a": 0, "b": 160}, {"a": 400, "b": 360})
    plan = create_plan(source, "classification")
    settings, (indices, span) = plan_bootstrap(source, plan, block=4)
    tested = hours[plan["roles"]["test"]]
    np.testing.assert_array_equal(indices, tested - tested.min())
    assert settings["scheme"] == "shared_time_blocks" and span == np.ptp(tested) + 1


def shifted(metadata, starts, first, last):
    """METADATA with its first windows at these positions and seconds, and the others long after them."""
    base = pd.Timestamp("2020-01-01T00:00:00Z")
    count, columns = len(starts), {}
    columns["starts"] = starts + [1000 + LENGTH * i for i in range(len(metadata["starts"]) - count)]
    for key, seconds in (("start_times", first), ("end_times", last)):
        columns[key] = [(base + pd.Timedelta(seconds=s)).isoformat() for s in seconds] + metadata[key][count:]
    return columns


def irregular(tmp_path, counts, pace, seed=0):
    """Windows of readings that come at random, on average every PACE minutes on each timeline."""
    rng = np.random.default_rng(seed)
    first, last = [], []
    for name, count in counts.items():
        waits = 1 + rng.exponential(60 * pace[name] - 1, size=LENGTH * count).round().astype(int)
        rows = np.cumsum(waits).reshape(count, LENGTH)
        first.extend(rows[:, 0].tolist())
        last.extend(rows[:, -1].tolist())
    origin = pd.Timestamp("2031-03-01T00:00:00Z")
    text = [[(origin + pd.Timedelta(seconds=second)).isoformat() for second in column] for column in (first, last)]
    source, _, timelines = windows(tmp_path, dict.fromkeys(counts, 0), counts, start_times=text[0], end_times=text[1])
    return source, np.asarray(first), np.asarray(last), timelines


@pytest.mark.parametrize("task", ["classification", "clustering"])
def test_irregular_readings_are_cut_at_the_same_times(tmp_path, task):
    source, first, last, timelines = irregular(tmp_path, {"often": 500, "seldom": 100}, {"often": 1, "seldom": 5})
    plan = create_plan(source, task)
    roles = plan["roles"]
    assert plan["split_basis"] == "shared cutoff times"
    assert last[roles["train"]].max() < first[roles["val"]].min()
    assert last[roles["val"]].max() < first[roles["test"]].min()
    for role in roles.values():
        assert set(timelines[role]) == {"often", "seldom"}
    validate_source(source, plan)


def test_timelines_may_differ_in_their_sampling_step(tmp_path):
    origin = pd.Timestamp("2031-03-01T00:00:00Z")
    minutes = [LENGTH * i * step for step, count in ((1, 500), (5, 100)) for i in range(count)]
    times = [(origin + pd.Timedelta(minutes=minute)).isoformat() for minute in minutes]
    source, _, _ = windows(tmp_path, {"fast": 0, "slow": 0}, {"fast": 500, "slow": 100}, start_times=times)
    plan = create_plan(source, "classification")
    ends = np.asarray(minutes) + LENGTH * np.repeat([1, 5], [500, 100])
    minutes = np.asarray(minutes)
    assert ends[plan["roles"]["train"]].max() <= minutes[plan["roles"]["val"]].min()
    assert ends[plan["roles"]["val"]].max() <= minutes[plan["roles"]["test"]].min()
    # A block of one window length holds a whole window of the slower timeline.
    _, (indices, _) = plan_bootstrap(source, plan)
    tested = minutes[plan["roles"]["test"]]
    np.testing.assert_array_equal(indices, (tested - tested.min()) // 5)


def test_regular_end_times_change_nothing(tmp_path):
    source, *_ = windows(tmp_path, {"a": 0, "b": 170}, {"a": 200, "b": 150})
    plan = create_plan(source, "classification")
    metadata = json.loads(source.read_text())
    ends = [(pd.Timestamp(time) + pd.Timedelta(hours=LENGTH - 1)).isoformat() for time in metadata["start_times"]]
    source.write_text(json.dumps({**metadata, "end_times": ends}))
    again = create_plan(source, "classification")
    assert all(plan[key] == again[key] for key in ("roles", "purged", "cutoffs"))


def spaced(times, spans, starts, block=LENGTH, timelines=None):
    count = range(len(times))
    timelines = timelines or ["a"] * len(times)
    return Clock(times, spans, LENGTH, regular=False).positions(timelines, starts, count, block)


HOUR = 3600 * 10**9


@pytest.mark.parametrize("case", ["outage inside", "outage between", "bursts"])
def test_interval_blocks_hold_a_typical_window(case):
    """An outage does not stretch every block, and short bursts far apart get a block each."""
    starts = [LENGTH * i for i in range(100)]
    times, spans = [start * HOUR for start in starts], [LENGTH * HOUR] * 100
    if case == "bursts":
        spans = [LENGTH] * 100
    else:
        times = times[:50] + [time + 1000 * HOUR for time in times[50:]]
        spans[49] += 1000 * HOUR * (case == "outage inside")
    assert spaced(times, spans, starts) == starts


def test_an_outage_does_not_part_windows_that_share_rows():
    rows = [i + 100 * (i >= 50) for i in range(103)]
    starts = list(range(100))
    times = [rows[start] * HOUR for start in starts]
    spans = [(rows[start + LENGTH - 1] - rows[start] + 1) * HOUR for start in starts]
    assert spaced(times, spans, starts) == starts
    # Another timeline that goes on during the outage keeps its own windows apart.
    other = [(50 + LENGTH * i) * HOUR for i in range(25)]
    positions = spaced(
        times + other,
        spans + [LENGTH * HOUR] * 25,
        starts + [LENGTH * i for i in range(25)],
        timelines=["a"] * 100 + ["b"] * 25,
    )
    assert np.diff(positions[100:]).min() >= LENGTH
    # A window that starts together with the last one before the outage changes nothing, in whichever order they are listed.
    for listed in (slice(None), slice(None, None, -1)):
        clock = Clock((times + [49 * HOUR])[listed], (spans + [LENGTH * HOUR])[listed], LENGTH, regular=False)
        together = clock.positions((["a"] * 100 + ["b"])[listed], (starts + [0])[listed], range(101), LENGTH)
        assert together[listed] == [*starts, 49]


def test_time_without_windows_is_no_evidence():
    """Four windows stay four blocks at most, however long the gap between them and however fine the clock."""
    year = 365 * 24 * HOUR
    assert spaced([0, 4, 8, 10 * year], [4] * 4, [0, 4, 8, 12]) == [0, 4, 8, 12]
    apart = spaced([0, 1, 2, 10 * year], [4] * 4, [0, 0, 0, 0], timelines=list("abcd"))
    assert max(apart) <= 3 * LENGTH


@pytest.mark.parametrize(
    ("change", "message", "field"),
    [
        (lambda m: m.pop("start_times"), "end_times needs start_times", "end_times"),
        # Rows 3 and 4 stand in no neighbouring windows' starts or ends.
        (
            lambda m: m.update(shifted(m, [0, 2, 4], [0, 2, 4], [5, 6, 7])),
            "contradict starts",
            "end_times",
        ),
        (lambda m: m.update(shifted(m, [0, 3], [0, 2], [3, 5])), "contradict starts", "end_times"),
        (lambda m: m.update(end_times=m["end_times"][:-1]), "one ISO 8601 text per sample", "end_times"),
        (lambda m: m.update(end_times=m["start_times"]), "contradict starts", "end_times"),
        (lambda m: m["end_times"].__setitem__(3, m["start_times"][5]), "contradict starts", "end_times"),
        (lambda m: m["starts"].reverse(), "contradict starts", "end_times"),
        (lambda m: m["starts"].__setitem__(1, 0), "contradict starts", "end_times"),
    ],
)
def test_window_times_that_contradict_their_positions_are_refused(tmp_path, change, message, field):
    source, *_ = irregular(tmp_path, {"a": 20}, {"a": 1})
    metadata = json.loads(source.read_text())
    change(metadata)
    source.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=message) as error:
        create_plan(source, "classification")
    response = from_error(error.value, "ai4ts-cli")
    assert_produced(response, REGISTRY, "DEPENDENCE_GRID_INVALID", "window_times", details={"field": field})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(start_times=m["start_times"][:-1]), "one ISO 8601 text per sample"),
        (lambda m: m.update(start_times=[1, *m["start_times"][1:]]), "one ISO 8601 text per sample"),
        (lambda m: (m.pop("timelines"), m.pop("starts")), "needs the timelines and starts"),
        (lambda m: m["start_times"].__setitem__(3, "2031-03-09T00:00:00Z"), "do not advance evenly .* Add end_times"),
        (lambda m: m["start_times"].reverse(), "do not advance evenly .* Add end_times"),
        (lambda m: m.update(timelines=[str(i) for i in range(20)]), "windows at one position only"),
    ],
)
def test_malformed_start_times_are_refused_with_what_to_write(tmp_path, change, message):
    source, _, _ = windows(tmp_path, {"a": 0}, {"a": 20})
    metadata = json.loads(source.read_text())
    change(metadata)
    source.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=message) as error:
        create_plan(source, "classification")
    response = from_error(error.value, "ai4ts-cli")
    details = {"field": "start_times"}
    assert_produced(response, REGISTRY, "DEPENDENCE_GRID_INVALID", "window_times", details=details)


def test_a_fraction_is_read_as_the_decimal_it_is_written_as(tmp_path):
    source, *_ = windows(tmp_path, {"a": 0}, {"a": 100})
    assert len(create_plan(source, "classification", test_fraction=0.07)["roles"]["test"]) == 7


@pytest.mark.parametrize("length", [1, 4])
def test_the_embargo_lasts_as_long_as_its_rows(length):
    """An embargo of one window takes at least the time of its rows, also for windows of one row."""
    starts = [length * i for i in range(20)]
    first = [2 * start + i % 2 for i, start in enumerate(starts)]
    last = [time + (length if length > 1 else 0) for time in first]  # Four steps' time over the three between its rows.
    base = pd.Timestamp("2031-03-01T00:00:00Z")
    text = [[(base + pd.Timedelta(time, "ns")).isoformat() for time in column] for column in (first, last)]
    clock = read_clock({"start_times": text[0], "end_times": text[1]}, (["a"] * 20, starts), length)
    pace = Fraction(4, 3) if length > 1 else Fraction(first[-1], starts[-1])
    for index in range(20):
        assert 0 <= clock.reach(index, 2 * length) - clock.times[index] - 3 * length * pace < 3


@pytest.mark.parametrize("shift", [0, 5, 90, 100])
def test_an_entity_learned_from_while_another_is_tested_is_named(shift):
    def refs(first):
        grid = {"start": (pd.Timestamp("2031-03-01") + pd.Timedelta(hours=first)).isoformat(), "cadence_seconds": 3600}
        return {"train": {"rows": 60}, "val": {"rows": 20}, "test": {"rows": 20}, "time_grid": grid}

    # Its training rows count as well: they shape the validation scores that the shared threshold is chosen on.
    plan = {"mode": "point", "roles": {"val": ["a", "b"], "test": ["a", "b"]}}
    assert period_overlap({"a": refs(0), "b": refs(shift)}, plan) == (["b"] if shift in (5, 90) else [])
    assert period_overlap({"a": {}, "b": {}}, plan) is None


@pytest.mark.parametrize("apart", [30, 5, 0])
def test_single_anomalies_are_found_first_in_the_earlier_series(tmp_path, apart):
    """The detector is chosen on the series whose anomaly part comes first. A period shared with a test is named."""
    entities = {}
    for number in range(6):
        clock = pd.date_range("2031-03-01", periods=60, freq="h") + pd.Timedelta(hours=apart * (5 - number))
        entities[f"s{number}"] = {
            **{
                role: {"path": f"{role}.npy", "rows": 30, "sha256": "0" * 64}
                for role in ("train", "test", "test_truth")
            },
            "time_grid": {"timestamps": [time.isoformat() for time in clock.tz_localize("UTC")]},
        }
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"mode": "single", "entities": entities}))
    plan = build_plan(source)
    if apart:
        assert plan["roles"] == {"val": ["s3", "s4", "s5"], "test": ["s0", "s1", "s2"]}
    overlap = period_overlap(entities, plan)
    assert overlap == ([] if apart == 30 else plan["roles"]["val"])
    for refs in entities.values():
        del refs["time_grid"]
    source.write_text(json.dumps({"mode": "single", "entities": entities}))
    untimed = build_plan(source)
    assert period_overlap(entities, untimed) is None
    assert apart or untimed["roles"] == plan["roles"]


def test_overlaps_equal_a_comparison_of_every_pair():
    rng = np.random.default_rng(3)
    for _ in range(200):
        judged, tested = (
            {name: (int(start), int(start + rng.integers(1, 6))) for name, start in enumerate(rng.integers(0, 20, 6))}
            for _ in range(2)
        )
        tested.pop(int(rng.integers(6)))
        expected = [
            name
            for name, (start, end) in judged.items()
            if any(other != name and first < end and start < last for other, (first, last) in tested.items())
        ]
        assert overlapping_series(judged, tested) == expected
