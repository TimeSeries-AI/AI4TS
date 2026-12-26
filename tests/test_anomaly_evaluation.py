"""Anomaly position, metric and held-out role checks."""

import hashlib
import json

import numpy as np
import pytest

from ai4ts.evaluation.anomaly import build_plan, build_positions, rank_scores, score
from ai4ts.evaluation.receipts import write_json
from ai4ts.evaluation.tables import (
    prediction_table,
    prediction_table_from_rows,
    read_tables,
    write_tables,
)
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


def source_for(tmp_path, mode, n=4, point_truth=(0, 1, 1, 0)):
    def store(name, array):
        path = tmp_path / (name + ".npy")
        np.save(path, array)
        return {
            "path": path.name,
            "rows": len(array),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    entities = {}
    for i in range(n):
        entity = str(i)
        train = store(entity + "-train", np.arange(8.0)[:, None])
        val = store(entity + "-val", np.arange(float(len(point_truth)))[:, None])
        test = store(
            entity + "-test",
            np.arange(240.0 if mode == "single" else float(len(point_truth)))[:, None],
        )
        if mode == "single":
            truth = np.zeros(240)
            truth[121:123] = 1
            entities[entity] = {
                "train": train,
                "test": test,
                "test_truth": store(entity + "-truth", truth),
            }
        elif mode == "point":
            labels = store(entity + "-truth", np.array(point_truth))
            entities[entity] = {
                "train": train,
                "val": val,
                "test": test,
                "val_truth": labels,
                "test_truth": labels,
            }
        else:
            entities[entity] = {"train": train, "val": val}
    source = tmp_path / "source.json"
    write_json(source, {"mode": mode, "entities": entities})
    return source


@pytest.mark.parametrize("entity,known", [(False, "mode and entities"), (True, "train.*val_truth")])
def test_unknown_anomaly_fields(tmp_path, entity, known):
    source = source_for(tmp_path, "point")
    data = json.loads(source.read_text())
    fields = data["entities"]["0"] if entity else data
    fields["threshold"] = 1
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"threshold.*{known}"):
        build_plan(source)


def test_point_metrics_alignment_and_tampering(tmp_path):
    source = source_for(tmp_path, "point", n=1)
    plan = build_plan(source)
    positions, _ = build_positions(source, plan, "val")
    rows = positions.frame.assign(prediction=[3, 4, 2, 1]).sample(frac=1, random_state=4)
    table = prediction_table_from_rows(positions, rows)
    result = score(table, positions)
    assert result["point_pr_auc"] == pytest.approx(19 / 24)
    assert result["point_f1"] == pytest.approx(0.8)
    assert set(result) == {
        "threshold",
        "point_pr_auc",
        "point_f1",
        "points",
        "positive_points",
        "events",
        "point_precision",
        "events_found",
        "composite_f1",
    }
    assert result["threshold"] == 2
    with pytest.raises(ValueError, match="exactly once"):
        prediction_table_from_rows(positions, rows.iloc[[0, 0, 1, 2]])
    path = tmp_path / "predictions.csv"
    receipt = write_tables(path, positions, {"detector": table})
    path.write_text(path.read_text().replace(",4.0", ",400.0"))
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_tables(path, positions, ["detector"], receipt=receipt)


def test_anomaly_bootstrap_planning_uses_declared_clock_and_only_pretest_labels(tmp_path):
    from ai4ts.evaluation.anomaly_bootstrap import plan_bootstrap

    source = source_for(tmp_path, "point", n=2, point_truth=tuple([0, 1, 1, 0] + [0] * 76))
    contents = json.loads(source.read_text())
    for name, refs in contents["entities"].items():
        refs["time_grid"] = {"cadence_seconds": 3600, "start": f"2024-01-01T0{name}:00:00Z"}
        labels = tmp_path / f"{name}-test-labels.npy"
        refs["test_truth"] = {**refs["test_truth"], "path": labels.name}
    write_json(source, contents)
    plan = build_plan(source)
    with pytest.raises(ValueError, match="longest labelled event"):
        plan_bootstrap(source, plan, block="1")
    settings = plan_bootstrap(source, plan, block="4", replicates=12)
    assert settings["scheme"] == "shared_time_blocks"
    assert settings["block_count"] == 20
    assert settings["longest_pretest_event"] == 2
    assert settings["block_length"] == 4


@pytest.mark.parametrize("independent", [False, True])
def test_point_blocks_pair_score_recomputations_at_frozen_thresholds(tmp_path, independent):
    from ai4ts.evaluation.anomaly_bootstrap import interval_evidence, plan_bootstrap

    source = source_for(tmp_path, "point", n=2, point_truth=(0, 1, 1, 0) * 20)
    if not independent:
        data = json.loads(source.read_text())
        for refs in data["entities"].values():
            refs["time_grid"] = {"cadence_seconds": 3600, "start": "2024-01-01T00:00:00Z"}
        write_json(source, data)
    plan = build_plan(source)
    settings = plan_bootstrap(source, plan, block="4", replicates=10, independent_entities=independent)
    positions, _ = build_positions(source, plan, "test")
    table = prediction_table(positions, positions.truth)
    tables = dict.fromkeys(("selected", "baseline"), table)
    rows = [
        {"method": name, "kind": "fit_free", "metrics": score(table, positions, threshold=threshold)}
        for name, threshold in (("selected", 0.5), ("baseline", 2))
    ]
    result = interval_evidence(source, plan, positions, tables, rows, "selected", settings)
    assert result["longest_test_event"] == 2
    assert settings["scheme"] == ("independent_entity_blocks" if independent else "shared_time_blocks")
    compared = result["comparison"]["baseline"]
    assert compared["point_f1"] == {"interval_95": [1, 1], "valid_replicates": 10}
    assert compared["point_pr_auc"]["interval_95"] == [0, 0]
    assert compared["composite_f1"]["interval_95"] == [1, 1]


def test_single_anomaly_bootstraps_whole_series_hits(tmp_path):
    from ai4ts.evaluation.anomaly_bootstrap import interval_evidence, plan_bootstrap

    source = source_for(tmp_path, "single")
    plan = build_plan(source)
    settings = plan_bootstrap(source, plan, replicates=10)
    assert settings["scheme"] is None and settings["declared"] == "series_bootstrap"
    assert settings["reason"] == "The test has 2 series. An interval needs at least 20."
    many = {**plan, "roles": {**plan["roles"], "test": [str(i) for i in range(20)]}}
    settings = plan_bootstrap(source, many, replicates=10)
    assert settings["scheme"] == "series_bootstrap" and settings["block_count"] == 20
    positions, _ = build_positions(source, plan, "test")
    tables = {
        "selected": prediction_table(positions, positions.truth),
        "baseline": prediction_table(positions, np.zeros_like(positions.truth)),
    }
    rows = [{"method": name, "kind": "fit_free", "metrics": score(table, positions)} for name, table in tables.items()]
    result = interval_evidence(source, plan, positions, tables, rows, "selected", settings)
    assert result == {"comparison": {"baseline": {"top1_accuracy": {"interval_95": [1, 1], "valid_replicates": 10}}}}


def test_ucr_seed_role_isolation_and_strict_tolerance(tmp_path):
    source = source_for(tmp_path, "single")
    plan = build_plan(source, seed=54)
    assert plan == build_plan(source, seed=54)
    assert not set(plan["roles"]["val"]) & set(plan["roles"]["test"])
    heldout = plan["roles"]["test"][0]
    (tmp_path / f"{heldout}-test.npy").unlink()
    positions, inputs = build_positions(source, plan, "val")
    scores = np.zeros((2, 240))
    scores[0, 22] = 1  # strictly inside: start - 100 = 21
    scores[1, 21] = 1  # exactly on the excluded boundary
    assert len(inputs) == 2
    assert score(prediction_table(positions, scores.ravel()), positions)["top1_accuracy"] == 0.5
    with pytest.raises(FileNotFoundError):
        build_positions(source, plan, "test")


def test_unlabelled_ranking_and_fraction(tmp_path):
    source = source_for(tmp_path, "unlabelled", n=2)
    plan = build_plan(source, anomaly_rate=0.25)
    positions, _ = build_positions(source, plan, "val")
    table = prediction_table(positions, [1, 9, 9, 2, 9, 9, 1, 2])
    with pytest.raises(ValueError, match="without labels"):
        score(table, positions)
    ranked = rank_scores(table, positions, plan["anomaly_rate"])
    assert ranked["flagged"].tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert "flagged" not in rank_scores(table, positions)


def test_test_threshold_cannot_be_recalibrated(tmp_path):
    source = source_for(tmp_path, "point", n=1)
    plan = build_plan(source, quantile=0.75)
    validation, _ = build_positions(source, plan, "val")
    tested, _ = build_positions(source, plan, "test")
    val_table = prediction_table(validation, [0, 1, 2, 3])
    threshold = score(val_table, validation)["threshold"]
    assert threshold == 2.25
    test_table = prediction_table(tested, [0, 2, 3, 1])
    with pytest.raises(ValueError, match="frozen validation threshold"):
        score(test_table, tested)
    assert score(test_table, tested, threshold=threshold)["point_f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="evaluation positions"):
        score(val_table, tested, threshold=threshold)


@pytest.mark.parametrize(
    "truth,scores,expected,found,precision",
    [
        ((0, 1, 1, 0, 0, 1, 0, 0), [1, 1, 0, 0, 0, 0, 0, 0], 0.5, 1, 1 / 2),
        ((0, 1, 0, 0, 1, 0, 0, 1, 0), [1] * 9, 0.5, 3, 1 / 3),
        ((0, 1, 0, 0, 1, 0, 0, 1, 0), [0] * 9, 0.0, 0, 0.0),
    ],
)
def test_composite_f1_from_point_precision_and_event_recall(tmp_path, truth, scores, expected, found, precision):
    source = source_for(tmp_path, "point", n=1, point_truth=truth)
    positions, _ = build_positions(source, build_plan(source), "val")
    metrics = score(prediction_table(positions, scores), positions, threshold=1.0)
    assert metrics["composite_f1"] == pytest.approx(expected)
    assert metrics["events_found"] == found
    assert metrics["point_precision"] == pytest.approx(precision)


def _without(*path):
    def edit(manifest):
        *parents, last = path
        for key in parents:
            manifest = manifest[key]
        del manifest[last]

    return edit


@pytest.mark.parametrize(
    ("edit", "check"),
    [
        (_without("mode"), "manifest"),
        (_without("entities"), "manifest"),
        (lambda m: m.update(mode="labelled"), "manifest"),
        (lambda m: m.update(mode=["point"]), "manifest"),
        (lambda m: m.update(entities={}), "manifest"),
        (lambda m: m.update(entities=["0"]), "manifest"),
        (lambda m: m["entities"].update({"0": "train.npy"}), "manifest"),
        (_without("entities", "0", "val_truth"), "roles"),
        (_without("entities", "0", "train", "sha256"), "reference"),
        (_without("entities", "0", "train", "rows"), "reference"),
        (lambda m: m["entities"]["0"].update(train="0-train.npy"), "reference"),
        (lambda m: m["entities"]["0"]["val_truth"].update(rows=1), "rows"),
    ],
)
def test_malformed_manifest_is_refused_with_its_format(tmp_path, edit, check):
    source = source_for(tmp_path, "point")
    manifest = json.loads(source.read_text())
    edit(manifest)
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as caught:
        build_plan(source)
    assert_source_refusal(caught.value, check)


@pytest.mark.parametrize("text", ["time,load,label\n0,1.5,0\n", "", "[]"])
def test_a_source_that_is_not_a_manifest_is_refused_with_its_format(tmp_path, text):
    source = tmp_path / "source.csv"
    source.write_text(text)
    with pytest.raises(ValueError) as caught:
        build_plan(source)
    assert_source_refusal(caught.value, "manifest" if text == "[]" else "decode")


def test_an_array_reference_to_a_csv_is_refused(tmp_path):
    source = source_for(tmp_path, "point")
    manifest = json.loads(source.read_text())
    table = tmp_path / "train.csv"
    table.write_text("load\n1.5\n")
    manifest["entities"]["0"]["train"] = {
        "path": table.name,
        "rows": 1,
        "sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
    }
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not an NPY file") as caught:
        build_positions(source, build_plan(source), "val")
    assert_source_refusal(caught.value, "array")


@pytest.mark.parametrize(
    ("role", "array"),
    [("val", np.zeros(4)), ("val", np.zeros((4, 2))), ("val_truth", np.full(4, 2)), ("val_truth", np.zeros((4, 1)))],
)
def test_an_array_of_the_wrong_shape_or_labels_is_refused(tmp_path, role, array):
    source = source_for(tmp_path, "point")
    manifest = json.loads(source.read_text())
    path = tmp_path / "wrong.npy"
    np.save(path, array)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["entities"]["0"][role] = {"path": path.name, "rows": 4, "sha256": digest}
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as caught:
        build_positions(source, build_plan(source), "val")
    assert_source_refusal(caught.value, "array")


def test_a_setting_that_the_mode_cannot_score_states_its_fix(tmp_path):
    single = source_for(tmp_path, "single")
    manifest = json.loads(single.read_text())
    one = tmp_path / "one.json"
    one.write_text(json.dumps({**manifest, "entities": {"0": manifest["entities"]["0"]}}))
    calm = tmp_path / "calm.json"
    np.save(tmp_path / "calm.npy", np.zeros(240))
    digest = hashlib.sha256((tmp_path / "calm.npy").read_bytes()).hexdigest()
    for refs in manifest["entities"].values():
        refs["test_truth"] = {"path": "calm.npy", "rows": 240, "sha256": digest}
    calm.write_text(json.dumps(manifest))
    for call, variant, words in (
        (lambda: build_plan(single, quantile=0.9), "quantile", "requires point labels"),
        (lambda: build_plan(one), "series", "and this source has 1"),
        (lambda: build_positions(calm, build_plan(calm), "val"), "events", "and it has 0"),
    ):
        with pytest.raises(ValueError, match=words) as caught:
            call()
        assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "ANOMALY_SETTINGS_INVALID", variant)


def assert_source_refusal(error, check):
    assert (error.category, error.reason, error.details) == ("INPUT", "DECLARATION_INVALID", {"check": check})
    for word in ('"mode"', '"entities"', '"path"', '"rows"', '"sha256"', "point", "single", "unlabelled"):
        assert word in error.fix


@pytest.mark.parametrize(
    ("role", "rows", "value", "words"),
    [
        ("test", 0, np.nan, "1 rows without any value in its test array"),
        ("train", slice(None), np.nan, "no training value of feature 0"),
        ("test", 0, np.inf, "an infinite value"),
        ("train", slice(None), np.inf, "no training value of feature 0 .* and an infinite value"),
    ],
)
def test_rows_and_features_without_a_value_are_named(tmp_path, role, rows, value, words):
    source = source_for(tmp_path, "point")
    manifest = json.loads(source.read_text())
    ref = manifest["entities"]["0"][role]
    array = np.load(tmp_path / ref["path"])
    array[rows] = value
    np.save(tmp_path / ref["path"], array)
    ref["sha256"] = hashlib.sha256((tmp_path / ref["path"]).read_bytes()).hexdigest()
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=words) as caught:
        build_positions(source, build_plan(source), "test")
    error = caught.value
    assert (error.category, error.reason, error.details) == ("INPUT", "DECLARATION_INVALID", {"check": "values"})
    assert "leave out rows without any value" in error.fix


@pytest.mark.parametrize("role", ["val", "test"])
@pytest.mark.parametrize("count", [2, 21])
def test_missing_training_features(tmp_path, role, count):
    source = source_for(tmp_path, "point", n=1)
    manifest = json.loads(source.read_text())
    for key in ("train", role):
        ref = manifest["entities"]["0"][key]
        path = tmp_path / ref["path"]
        values = np.ones((ref["rows"], count + 1))
        if key == "train":
            values[:, 1:] = np.nan
        else:
            values[0] = np.inf
        np.save(path, values)
        ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as caught:
        build_positions(source, build_plan(source), role)
    text = str(caught.value)
    assert f"1 rows without any value in its {role} array" in text and "an infinite value" in text
    assert "features " + ", ".join(map(str, range(1, min(count, 20) + 1))) in text
    if count > 20:
        assert "21 total" in text and "20, 21" not in text


def test_event_counts_equal_their_definition_at_every_level():
    from ai4ts.evaluation.anomaly import _event_counts

    rng = np.random.default_rng(3)
    for _ in range(300):
        groups = np.split(np.arange(24), np.sort(rng.choice(np.arange(1, 24), 2, replace=False)))
        truth, scores = rng.random(24) < rng.choice([0, 0.3, 1]), rng.integers(0, 6, 24).astype(float)
        events = []
        for rows in groups:
            for run in np.split(rows, np.flatnonzero(np.diff(truth[rows].astype(int))) + 1):
                if truth[run[0]]:
                    events.append(scores[run].max())
        for level in np.unique(scores):
            assert _event_counts(truth, groups, scores, level) == (sum(peak >= level for peak in events), len(events))
