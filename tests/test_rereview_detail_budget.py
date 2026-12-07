"""Large or Unicode user echoes must not replace the underlying refusal."""

import json

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.preparation.ingestion_plans import create_ingestion_plan
from ai4ts.evaluation import sample_data
from ai4ts.evaluation.bootstrap import bootstrap_settings
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


@pytest.mark.parametrize(
    "labels",
    [
        [f"{i:02d}" + "r" * 126 for i in range(20)],
        ["other"],
        ["測" * 43],
    ],
)
def test_split_and_class_echoes(tmp_path, labels):
    source = tmp_path / "source.json"
    values = tmp_path / "values.npy"
    np.save(values, np.zeros((len(labels), 2, 1)))
    source.write_text(json.dumps({"values": values.name, "split": labels}))
    before = source.read_bytes(), values.read_bytes()
    with pytest.raises(ValueError) as caught:
        sample_data.create_plan(source, "clustering")
    expected = {"roles_total": len(labels), "required_roles": ["train", "test"], "required_roles_total": 2}
    if len(labels) == 1:
        expected["roles"] = labels
    entry = assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "SPLIT_ROLES_MISSING", "declare", details=expected
    )
    assert entry["category"] == "INPUT" and entry["requires_approval"] is True
    assert before == (source.read_bytes(), values.read_bytes())

    source.write_text(json.dumps({"values": values.name, "labels": labels}))
    before = source.read_bytes(), values.read_bytes()
    plan = {
        "shape": [len(labels), 2, 1],
        "roles": {"test": list(range(len(labels)))},
        "has_labels": True,
        "protocol": "classification",
        "classes": ["train"],
    }
    with pytest.raises(ValueError) as caught:
        sample_data.role_keys(source, plan, "test")
    expected = {"role": "test", "classes_total": len(labels)}
    if len(labels) == 1:
        expected["classes"] = labels
    entry = assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "TRAINING_CLASS_MISSING", "choice", details=expected
    )
    assert entry["category"] == "INPUT" and entry["requires_approval"] is True
    assert before == (source.read_bytes(), values.read_bytes())


@pytest.mark.parametrize("length", [4, 43, 128])
def test_ingestion_class_echoes(tmp_path, length):
    source = tmp_path / "source.csv"
    labels = [f"{i:02d}" + ("測" if length == 43 else "r") * (length - 2) for i in range(70)]
    pd.DataFrame(
        [{"id": f"e{i}", "x": j + 1, "label": label} for i, label in enumerate(labels) for j in range(3)]
    ).to_csv(source, index=False)
    before = source.read_bytes()
    plan = create_ingestion_plan(
        source,
        "classification",
        roles={"sample_id_col": "id", "timestamp_col": None, "feature_cols": ["x"], "label_col": "label"},
        split_policy="entity",
        window_size=3,
        allow_irregular=True,
    )
    assert plan["status"] == "blocked", plan
    entry = assert_produced(plan, REGISTRY, "TRAINING_CLASS_MISSING", "choice")
    details = entry["details"]
    assert entry["category"] == "INPUT" and entry["requires_approval"] is True
    assert details["role"] == "val/test"
    assert details["classes_total"] >= 20
    if length == 4:
        assert len(details["classes"]) == 20 and set(details["classes"]) <= set(labels)
    else:
        assert "classes" not in details
    assert source.read_bytes() == before


def test_large_block_preserves_count_and_reason():
    with pytest.raises(ValueError) as caught:
        bootstrap_settings(20, 10**2200, 100, 1)
    assert_produced(
        from_error(caught.value, "ai4ts-cli"),
        REGISTRY,
        "BOOTSTRAP_SUPPORT_TOO_SHORT",
        "choice",
        details={"complete_blocks": 0, "minimum": 20},
    )


def test_ingestion_single_unicode_class(tmp_path):
    from ai4ts.data_protocols.preparation.source_splits import split_source_rows

    source = tmp_path / "source.csv"
    roles = {"sample_id_col": "id", "timestamp_col": None, "feature_cols": ["x"], "label_col": "label"}
    frame = pd.DataFrame([{"id": f"e{i}", "x": j + 1, "label": "train"} for i in range(10) for j in range(3)])
    frame.to_csv(source, index=False)
    split = split_source_rows(source, roles, allow_irregular=True, policy="entity")
    held = frame.loc[split["rows"]["test"][0], "id"]
    label = "測" * 43
    frame.loc[frame.id == held, "label"] = label
    frame.to_csv(source, index=False)
    before = source.read_bytes()
    plan = create_ingestion_plan(
        source, "classification", roles=roles, split_policy="entity", window_size=3, allow_irregular=True
    )
    assert plan["status"] == "blocked"
    assert_produced(
        plan,
        REGISTRY,
        "TRAINING_CLASS_MISSING",
        "choice",
        details={"role": "val/test", "classes": [label], "classes_total": 1},
    )
    assert before == source.read_bytes()
