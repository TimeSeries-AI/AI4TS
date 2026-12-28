"""Window source, splitting and evaluation regressions."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.evaluation.samples import create_plan


def window_source(tmp_path, **columns):
    values = np.lib.stride_tricks.sliding_window_view(np.arange(203), 4)[:, :, None]
    np.save(tmp_path / "windows.npy", values)
    metadata = {"values": "windows.npy", "labels": [i % 2 for i in range(len(values))], **columns}
    source = tmp_path / "source.json"
    source.write_text(json.dumps(metadata))
    return source


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"timelines": ["a"] * 200}, "both timelines and starts"),
        ({"starts": list(range(200))}, "both timelines and starts"),
        ({"timelines": None, "starts": None}, "nonempty strings"),
        ({"timelines": ["a"], "starts": list(range(200))}, "one entry per sample"),
        ({"timelines": ["a"] * 199 + [""], "starts": list(range(200))}, "nonempty strings"),
        ({"timelines": ["a"] * 200, "starts": [0]}, "one entry per sample"),
        *[
            ({"timelines": ["a"] * 200, "starts": list(range(199)) + [invalid]}, "nonnegative integer positions")
            for invalid in (True, -1, 2.5, "2026-01-01T00:00:00")
        ],
    ],
)
def test_provenance_contract(tmp_path, columns, message):
    with pytest.raises(ValueError, match=message):
        create_plan(window_source(tmp_path, **columns), "classification")


@pytest.mark.parametrize("task", ["classification", "clustering"])
def test_chronological_purge_keeps_test_and_is_seed_independent(tmp_path, task):
    starts = list(reversed(range(200)))
    path = window_source(tmp_path, timelines=["a"] * 200, starts=starts)
    plan = create_plan(path, task, validation_fraction=0.2, test_fraction=0.25)
    assert plan["split_basis"] == "timeline chronological"
    assert plan["stratification"] == "none"
    assert plan["window_length"] == 4
    assert plan["purged"] == [*range(50, 57), *range(80, 87)]
    assert plan["roles"] == {
        "train": list(range(87, 200)),
        "val": list(range(57, 80)),
        "test": list(range(50)),
    }
    assert create_plan(path, task, seed=7, test_fraction=0.25)["roles"] == plan["roles"]


def test_supplied_split_refuses_overlap_and_carves_validation(tmp_path):
    columns = {"timelines": ["a"] * 200, "starts": list(range(200))}
    path = window_source(tmp_path, **columns, split=["train"] * 150 + ["test"] * 50)
    with pytest.raises(ValueError, match="train and test windows overlap"):
        create_plan(path, "classification")

    path = window_source(
        tmp_path,
        **{**columns, "starts": [i if i < 150 else i + 3 for i in range(200)]},
        split=["train"] * 150 + ["test"] * 50,
    )
    plan = create_plan(path, "classification")
    assert plan["split_basis"] == "provided train/test"
    assert plan["roles"] == {
        "train": list(range(113)),
        "val": list(range(120, 146)),
        "test": list(range(150, 200)),
    }
    assert plan["purged"] == [*range(113, 120), *range(146, 150)]

    # A round-five plan could hold out a disjoint historical test block.
    from ai4ts.evaluation.samples import validate_source

    reverse = window_source(
        tmp_path,
        **{**columns, "starts": [i if i < 50 else i + 3 for i in range(200)]},
        split=["test"] * 50 + ["train"] * 150,
    )
    with pytest.raises(ValueError, match="test windows precede training"):
        create_plan(reverse, "classification")
    plan.pop("embargo")
    plan["source_sha256"] = file_sha256(reverse)
    plan["roles"] = {"train": list(range(50, 167)), "val": list(range(170, 200)), "test": list(range(50))}
    plan["purged"] = [167, 168, 169]
    validate_source(reverse, plan)


@pytest.mark.parametrize("preset", [False, True])
def test_timeline_must_belong_to_one_entity(tmp_path, preset):
    groups = [i // 20 for i in range(200)]
    columns = {"starts": list(range(200)), "entities": [str(group) for group in groups]}
    if preset:
        columns["split"] = ["train"] * 160 + ["test"] * 40
    path = window_source(tmp_path, timelines=["a"] * 200, **columns)
    with pytest.raises(ValueError, match="one entity"):
        create_plan(path, "clustering")

    path = window_source(tmp_path, timelines=[f"series-{group}" for group in groups], **columns)
    plan = create_plan(path, "clustering")
    assert plan["split_basis"] == ("provided train/test" if preset else "entity")
    assert not plan["purged"]
    roles = [{groups[i] for i in indices} for indices in plan["roles"].values()]
    assert len(set.union(*roles)) == sum(map(len, roles))


@pytest.mark.parametrize("embargo", [None, 4, 11])
def test_embargo_is_measured_from_the_previous_windows_end(tmp_path, embargo):
    from ai4ts.evaluation.samples import validate_source

    starts = [*range(100), *range(200, 300)]
    source = window_source(tmp_path, timelines=["a"] * 100 + ["b"] * 100, starts=starts)
    plan = create_plan(source, "classification", embargo=embargo)
    gap = 4 if embargo is None else embargo
    assert plan["embargo"] == gap
    for timeline in (range(100), range(100, 200)):
        for earlier, later in (("train", "val"), ("val", "test"), ("train", "test")):
            first = min(starts[i] for i in plan["roles"][later] if i in timeline)
            last = max(starts[i] for i in plan["roles"][earlier] if i in timeline)
            assert first - (last + plan["window_length"]) >= gap
    validate_source(source, plan)


@pytest.mark.parametrize("embargo", [-1, 0, 3, 4.5, True])
def test_embargo_refuses_a_gap_below_the_window_length(tmp_path, embargo):
    source = window_source(tmp_path, timelines=["a"] * 200, starts=list(range(200)))
    with pytest.raises(ValueError, match="serially correlated") as error:
        create_plan(source, "classification", embargo=embargo)
    from ai4ts.tsa_cli_core import from_error
    from tests.test_tsa_cli_reasons import REGISTRY, assert_produced

    assert_produced(
        from_error(error.value, "ai4ts-cli"),
        REGISTRY,
        "SPLIT_ISOLATION_INVALID",
        "redesign",
        details={"check": "embargo", "window": 4, "minimum": 4},
    )


def test_round_five_plan_with_no_embargo_still_verifies(tmp_path):
    from ai4ts.evaluation.samples import validate_source

    source = window_source(tmp_path, timelines=["a"] * 200, starts=list(reversed(range(200))))
    plan = create_plan(source, "classification", validation_fraction=0.2, test_fraction=0.25)
    plan.pop("embargo", None)
    plan["purged"] = [50, 51, 52, 80, 81, 82]
    plan["roles"] = {"train": list(range(83, 200)), "val": list(range(53, 80)), "test": list(range(50))}
    validate_source(source, plan)


def test_short_timelines_require_nonempty_roles_overall(tmp_path):
    path = window_source(tmp_path, timelines=["a"] * 200, starts=[0] * 200)
    with pytest.raises(ValueError, match="too few windows: none is left for the"):
        create_plan(path, "classification")


def test_timelines_are_split_separately_with_ceil_and_stable_ties(tmp_path):
    timelines = ["a"] * 105 + ["b"] * 94 + ["short"]
    starts = [8 * (i // 2) for i in range(200)]
    path = window_source(tmp_path, timelines=timelines, starts=starts)
    plan = create_plan(path, "classification", test_fraction=0.25)
    assert plan["roles"]["test"] == [*range(78, 105), *range(175, 200)]
    assert plan["purged"] == [160, 174]


def test_overlapping_windows_plan_split_and_evaluate(tmp_path):
    from sklearn.metrics import accuracy_score, f1_score

    from ai4ts.evaluation.bootstrap import resampled_indices
    from ai4ts.evaluation.classification_bootstrap import paired_intervals, plan_bootstrap, verify_intervals
    from ai4ts.evaluation.samples import build_positions, prediction_table, score, validate_source

    path = window_source(tmp_path, timelines=["a"] * 200, starts=list(range(200)))
    plan = create_plan(path, "classification", test_fraction=0.25)
    validate_source(path, plan)
    train, validation, test = (plan["roles"][role] for role in ("train", "val", "test"))
    assert (len(train), len(validation), len(test), len(plan["purged"])) == (113, 23, 50, 14)
    assert max(train) + 4 <= min(validation) and max(validation) + 4 <= min(test)

    unavailable, indices = plan_bootstrap(path, plan)
    assert unavailable["scheme"] is None and "12 complete blocks" in unavailable["reason"]
    assert indices is None
    assert plan_bootstrap(path, plan, block=4) == (unavailable, None)
    with pytest.raises(ValueError, match="--independent-samples"):
        plan_bootstrap(path, plan, independent_samples=True)

    settings, indices = plan_bootstrap(path, plan, block="2", replicates=20)
    assert settings["scheme"] == "shared_time_blocks"
    assert (settings["block_length"], settings["block_count"]) == (2, 25)
    positions = build_positions(path, plan, "test")
    prediction = positions.truth.copy()
    prediction[::3] ^= 1
    baseline = np.zeros_like(prediction)
    tables = {
        "selected": prediction_table(positions, prediction),
        "baseline": prediction_table(positions, baseline),
    }
    assert score(tables["selected"], positions)["accuracy"] == pytest.approx(0.66)
    rows = [{"method": "baseline", "baseline": True}]
    intervals = paired_intervals(positions, tables, rows, "selected", settings, indices)
    for metric, calculate, options in [
        ("accuracy", accuracy_score, {}),
        ("macro_f1", f1_score, {"labels": [0, 1], "average": "macro", "zero_division": 0}),
    ]:
        differences = [
            calculate(positions.truth[draw], prediction[draw], **options)
            - calculate(positions.truth[draw], baseline[draw], **options)
            for draw in resampled_indices(len(test), settings)
        ]
        assert intervals["baseline"][metric]["interval_95"] == pytest.approx(np.percentile(differences, [2.5, 97.5]))

    state = {"bootstrap": settings}
    selection = {"bootstrap": settings, "selected_method": "selected"}
    result = {"bootstrap": settings, "comparison": intervals, "candidates": rows}
    verify_intervals(path, plan, state, selection, result, state, tables, positions)
    with pytest.raises(ValueError, match="test.comparison"):
        verify_intervals(path, plan, state, selection, {**result, "comparison": {}}, state, tables, positions)


def test_shared_positions_keep_gaps_and_align_timelines(tmp_path):
    from ai4ts.evaluation.classification_bootstrap import plan_bootstrap

    path = window_source(tmp_path, timelines=["a"] * 100 + ["b"] * 100, starts=[8 * i for i in range(100)] * 2)
    plan = create_plan(path, "classification")
    settings, (indices, span) = plan_bootstrap(path, plan)
    assert settings["scheme"] == "shared_time_blocks"
    assert span == 153 and settings["block_count"] == 38
    np.testing.assert_array_equal(indices, list(range(0, 153, 8)) * 2)


def test_entity_intervals_remain_available_with_provenance(tmp_path):
    from ai4ts.evaluation.classification_bootstrap import plan_bootstrap

    groups = [str(i // 20) for i in range(200)]
    path = window_source(tmp_path, timelines=groups, starts=list(range(200)), entities=groups)
    plan = create_plan(path, "classification")
    settings, groups = plan_bootstrap(path, plan, block=1)
    assert (settings["scheme"], settings["declared"], groups) == (None, "entity_cluster_bootstrap", None)
    many = {**plan, "roles": {**plan["roles"], "test": list(range(200))}}
    metadata = json.loads(path.read_text())
    path.write_text(json.dumps({**metadata, "entities": [str(i // 10) for i in range(200)], "timelines": ["a"] * 200}))
    settings, groups = plan_bootstrap(path, many, block=1)
    assert settings["scheme"] == "entity_cluster_bootstrap" and settings["block_count"] == 20 and len(groups) == 200
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="--block 1"):
        plan_bootstrap(path, plan, block=2)
    with pytest.raises(ValueError, match="--independent-samples"):
        plan_bootstrap(path, plan, independent_samples=True)


def test_a_class_that_the_embargo_removes_is_named(tmp_path):
    """The only 'rare' sample of training lies next to validation. The refusal must say where it went."""
    np.save(tmp_path / "windows.npy", np.ones((50, 4, 1)))
    labels = ["even", "odd"] * 25
    labels[31], labels[35] = "rare", "rare"
    manifest = {"values": "windows.npy", "labels": labels, "timelines": ["log"] * 50}
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(manifest | {"starts": list(range(0, 200, 4)), "split": ["train"] * 40 + ["test"] * 10})
    )
    with pytest.raises(ValueError) as caught:
        create_plan(source, "classification", validation_fraction=0.2)
    assert caught.value.reason == "TRAINING_CLASSES_INVALID"
    message = str(caught.value)
    assert "Labels in training: 'even', 'odd'. In validation but not in training: 'rare'." in message
    assert message.endswith("Removed by the embargo next to another role: 'rare'.")
    labels[31] = "odd"
    source.write_text(
        json.dumps(manifest | {"starts": list(range(0, 200, 4)), "split": ["train"] * 40 + ["test"] * 10})
    )
    with pytest.raises(ValueError, match="In validation but not in training: 'rare'.$"):
        create_plan(source, "classification", validation_fraction=0.2)
