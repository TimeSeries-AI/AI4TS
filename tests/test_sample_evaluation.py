import json

import numpy as np
import pandas as pd
import pytest

from ai4ts.evaluation.samples import (
    build_positions,
    create_plan,
    load_split,
    prediction_table,
    prediction_table_from_rows,
    read_tables,
    score,
    write_tables,
)


def source(tmp_path, *, labeled=True, preset=True):
    np.save(tmp_path / "values.npy", np.arange(48).reshape(24, 2, 1))
    manifest = {"values": "values.npy"}
    if labeled:
        manifest["labels"] = ["a", "b"] * 12
    if preset:
        manifest["split"] = ["train"] * 20 + ["test"] * 4
    file = tmp_path / "source.json"
    file.write_text(json.dumps(manifest))
    return file


def test_plan_kind_precedes_source_check(tmp_path):
    from ai4ts.data_protocols.preparation.plan_files import read_ingestion_plan
    from ai4ts.evaluation.anomaly import build_positions as anomaly_positions
    from ai4ts.evaluation.samples import validate_source

    sample = create_plan(source(tmp_path), "classification")
    assert sample["schema"] == "timeseries-sample-plan-v1"
    anomaly = {"schema": "timeseries-anomaly-plan-v1", "version": 2}
    ingestion = {"version": 1}
    path = tmp_path / "plan.json"
    for plan in (sample, anomaly, ingestion):
        path.write_text(json.dumps(plan))
        readers = []
        if plan is not ingestion:
            readers.append(lambda: read_ingestion_plan(path))
        if plan is not sample:
            readers.append(lambda plan=plan: validate_source(path, plan))
        if plan is not anomaly:
            readers.append(lambda plan=plan: anomaly_positions(path, plan, "val"))
        for read in readers:
            with pytest.raises(ValueError) as caught:
                read()
            assert caught.value.reason == "PLAN_KIND_MISMATCH"


def test_unknown_sample_fields(tmp_path):
    path = source(tmp_path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "entity": [], "start_time": []}))
    with pytest.raises(ValueError, match="entity.*start_time.*entities.*start_times"):
        create_plan(path, "classification")


def test_seeded_stratification_preserves_supplied_test(tmp_path):
    path = source(tmp_path)
    plan = create_plan(path, "classification", seed=2024)
    assert plan == create_plan(path, "classification", seed=2024)
    assert plan["roles"]["test"] == [20, 21, 22, 23]
    np.testing.assert_array_equal(np.bincount(load_split(path, plan, "val").labels), [2, 2])


def test_entity_split_keeps_groups_together(tmp_path):
    path = source(tmp_path, preset=False)
    manifest = json.loads(path.read_text())
    manifest["entities"] = [f"entity{i // 2}" for i in range(24)]
    manifest["labels"] = [i // 2 % 2 for i in range(24)]
    path.write_text(json.dumps(manifest))
    plan = create_plan(path, "classification", validation_fraction=0.25, test_fraction=0.25)
    groups = [{manifest["entities"][i] for i in indices} for indices in plan["roles"].values()]
    assert len(set.union(*groups)) == sum(map(len, groups))


def test_classification_bootstrap_requires_declared_dependence(tmp_path):
    from sklearn.metrics import accuracy_score, f1_score

    from ai4ts.evaluation.classification_bootstrap import paired_intervals, plan_bootstrap

    path = source(tmp_path)
    plan = create_plan(path, "classification")
    settings, _ = plan_bootstrap(path, plan)
    assert settings["scheme"] is None
    settings, groups = plan_bootstrap(path, plan, independent_samples=True, replicates=15)
    assert (settings["scheme"], settings["declared"]) == (None, "independent_sample_bootstrap") and groups is None
    assert settings["reason"] == "The test has 4 samples. An interval needs at least 20."

    manifest = json.loads(path.read_text())
    manifest["entities"] = [str(i) for i in range(20)] + ["first"] * 3 + ["second"]
    path.write_text(json.dumps(manifest))
    plan = create_plan(path, "classification")
    settings, groups = plan_bootstrap(path, plan, replicates=15)
    assert (settings["scheme"], settings["declared"]) == (None, "entity_cluster_bootstrap") and groups is None
    assert settings["reason"] == "The test has 2 entities. An interval needs at least 20."
    # The draws themselves are checked on two entities, where they can be written out.
    settings, groups = {**settings, "scheme": settings["declared"]}, np.array([0, 0, 0, 1])
    with pytest.raises(ValueError, match="entities"):
        plan_bootstrap(path, plan, independent_samples=True)
    positions = build_positions(path, plan, "test")
    tables = {
        "selected": prediction_table(positions, np.array([0, 1, 0, 0])),
        "baseline": prediction_table(positions, np.array([1, 0, 1, 1])),
    }
    result = paired_intervals(
        positions, tables, [{"method": "baseline", "baseline": True}], "selected", settings, groups
    )
    draws = np.random.default_rng(settings["seed"]).integers(2, size=(15, 2))
    for metric, calculate in (
        ("accuracy", accuracy_score),
        (
            "macro_f1",
            lambda truth, prediction: f1_score(truth, prediction, labels=[0, 1], average="macro", zero_division=0),
        ),
    ):
        observed = []
        for a, b in draws:
            indices = np.concatenate((np.flatnonzero(groups == a), np.flatnonzero(groups == b)))
            observed.append(
                calculate(positions.truth[indices], tables["selected"].predictions[indices])
                - calculate(positions.truth[indices], tables["baseline"].predictions[indices])
            )
        assert result["baseline"][metric]["interval_95"] == pytest.approx(np.percentile(observed, [2.5, 97.5]))


def test_keyed_classification_macro_f1_and_tampered_table(tmp_path):
    path = source(tmp_path)
    plan = create_plan(path, "classification")
    positions = build_positions(path, plan, "val")
    truth = positions.truth
    predictions = np.zeros(4, dtype=int)
    rows = pd.DataFrame({"sample": positions.ids, "prediction": predictions})
    direct = score(prediction_table(positions, predictions), positions)
    assert direct["macro_f1"] == pytest.approx(1 / 3)
    assert direct["accuracy"] == 0.5
    assert direct["confusion_matrix"] == [[2, 0], [2, 0]]
    np.testing.assert_array_equal(truth, load_split(path, plan, "val").labels)
    keyed = prediction_table_from_rows(positions, rows.iloc[::-1])
    assert score(keyed, positions) == direct
    with pytest.raises(ValueError, match="exactly once"):
        prediction_table_from_rows(positions, rows.iloc[[0, 0, 2, 3]])
    table = prediction_table(positions, predictions, probabilities=np.tile([0.75, 0.25], (4, 1)))
    target = tmp_path / "predictions.csv"
    receipt = write_tables(target, positions, {"majority": table})
    assert score(read_tables(target, positions, ["majority"], receipt)["majority"], positions)["pr_auc"] == 0.5
    target.write_text(target.read_text().replace("0.75", "0.7"))
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_tables(target, positions, ["majority"], receipt)


def test_clustering_ari_and_feature_inputs_exclude_labels(tmp_path):
    path = source(tmp_path)
    plan = create_plan(path, "clustering")
    setup = load_split(path, plan, "test")
    assert setup.labels is None
    np.testing.assert_array_equal(setup.values.ravel(), np.arange(40, 48))
    positions = build_positions(path, plan, "test")
    table = prediction_table(positions, [0, 0, 1, 1])
    assert score(table, positions)["ari"] == pytest.approx(-0.5)
    assert score(table, positions)["nmi"] == pytest.approx(0)
    assert plan["n_clusters"] == 2
    assert plan["cluster_count_basis"] == "training labels"


def test_unlabeled_clustering_requires_declared_count(tmp_path):
    path = source(tmp_path, labeled=False)
    with pytest.raises(ValueError, match="n_clusters"):
        create_plan(path, "clustering")
    plan = create_plan(path, "clustering", n_clusters=2)
    positions = build_positions(path, plan, "val")
    table = prediction_table(positions, [0, 0, 1, 1], features=[[0], [1], [3], [4]])
    assert score(table, positions)["ari"] is None
    assert score(table, positions)["silhouette"] > 0


def test_values_hash_is_bound(tmp_path):
    path = source(tmp_path)
    plan = create_plan(path, "classification")
    np.save(tmp_path / "values.npy", np.zeros((24, 2, 1)))
    from ai4ts.evaluation.samples import validate_source

    with pytest.raises(ValueError, match="values SHA-256"):
        validate_source(path, plan)


def test_plan_without_provenance_verifies_byte_for_byte(tmp_path):
    from pathlib import Path

    from ai4ts.evaluation.receipts import read_json, write_json
    from ai4ts.evaluation.samples import validate_source

    path = source(tmp_path)
    fixture = Path(__file__).parent / "fixtures" / "classification-plan-without-provenance.json"
    validate_source(path, read_json(fixture))
    actual = tmp_path / "plan.json"
    write_json(actual, create_plan(path, "classification"))
    assert actual.read_bytes() == fixture.read_bytes()


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"values": None}, "manifest"),
        ({"values": "values.csv"}, "values"),
        ({"values": "flat.npy"}, "values"),
        ({"values": "text.npy"}, "values"),
        ({"labels": None}, "labels"),
        ({"labels": [0.5, 1.5] * 12}, "labels"),
        ({"labels": ["a", "b"]}, "rows"),
        ({"sample_ids": ["same"] * 24}, "identifiers"),
    ],
)
def test_malformed_source_is_refused_with_its_format(tmp_path, changes, check):
    file = source(tmp_path)
    np.save(tmp_path / "flat.npy", np.zeros((24, 2)))
    np.save(tmp_path / "text.npy", np.full((24, 2, 1), "a"))
    (tmp_path / "values.csv").write_text("load\n1.5\n")
    file.write_text(json.dumps({**json.loads(file.read_text()), **changes}))
    with pytest.raises((TypeError, ValueError)) as caught:
        create_plan(file, "classification")
    assert_source_refusal(caught.value, check)


@pytest.mark.parametrize("text", ["time,load,label\n0,1.5,0\n", "", "[]"])
def test_a_source_that_is_not_a_manifest_is_refused_with_its_format(tmp_path, text):
    file = tmp_path / "source.csv"
    file.write_text(text)
    with pytest.raises((TypeError, ValueError)) as caught:
        create_plan(file, "clustering", n_clusters=2)
    assert_source_refusal(caught.value, "manifest" if text == "[]" else "decode")


def assert_source_refusal(error, check):
    assert (error.category, error.reason, error.details) == ("INPUT", "DECLARATION_INVALID", {"check": check})
    for word in ('"values"', '"labels"', "(sample, time, feature)", "timelines", "starts"):
        assert word in error.fix
