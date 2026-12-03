"""Anomaly position, metric and held-out role checks."""

import hashlib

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


def test_point_metrics_alignment_and_tampering(tmp_path):
    source = source_for(tmp_path, "point", n=1)
    plan = build_plan(source)
    positions, _ = build_positions(source, plan, "val")
    rows = positions.frame.assign(prediction=[3, 4, 2, 1]).sample(
        frac=1, random_state=4
    )
    table = prediction_table_from_rows(positions, rows)
    result = score(table, positions)
    assert result["point_pr_auc"] == pytest.approx(19 / 24)
    assert result["point_f1"] == pytest.approx(0.8)
    assert result["legacy_event_pr_auc"] == 1
    assert result["legacy_event_f1"] == 1
    assert result["threshold"] == 2
    with pytest.raises(ValueError, match="exactly once"):
        prediction_table_from_rows(positions, rows.iloc[[0, 0, 1, 2]])
    path = tmp_path / "predictions.csv"
    receipt = write_tables(path, positions, {"detector": table})
    path.write_text(path.read_text().replace(",4.0", ",400.0"))
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_tables(path, positions, ["detector"], receipt=receipt)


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
    assert (
        score(prediction_table(positions, scores.ravel()), positions)["top1_accuracy"]
        == 0.5
    )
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
    assert score(test_table, tested, threshold=threshold)["point_f1"] == pytest.approx(
        2 / 3
    )
    with pytest.raises(ValueError, match="evaluation positions"):
        score(val_table, tested, threshold=threshold)


@pytest.mark.parametrize(
    "truth,scores,expected,legacy",
    [
        ((0, 1, 1, 0, 0, 1, 0, 0), [1, 1, 0, 0, 0, 0, 0, 0], 0.5, 2 / 3),
        ((0, 1, 0, 0, 1, 0, 0, 1, 0), [1] * 9, 0.5, 1.0),
    ],
)
def test_composite_f1_from_point_precision_and_event_recall(
    tmp_path, truth, scores, expected, legacy
):
    source = source_for(tmp_path, "point", n=1, point_truth=truth)
    positions, _ = build_positions(source, build_plan(source), "val")
    metrics = score(prediction_table(positions, scores), positions, threshold=1.0)
    assert metrics["composite_f1"] == pytest.approx(expected)
    assert metrics["legacy_event_f1"] == pytest.approx(legacy)
