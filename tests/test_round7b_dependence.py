"""Exercise dependence diagnostic producers and all registered group variants."""

import json
from pathlib import Path

import numpy as np
import pytest

from ai4ts.evaluation import anomaly_bootstrap, bootstrap, classification_bootstrap, imputation_bootstrap, scoring
from ai4ts.evaluation.sample_provenance import read_clock, read_provenance
from ai4ts.tsa_cli_core import from_error
from tests.test_round7b_split_cap import ROLES, source_file
from tests.test_sample_provenance import window_source
from tests.test_tsa_cli_reasons import (
    PACKAGE,
    REGISTRY,
    assert_produced,
    assert_producing_coverage,
    core,
    coverage_problems,
)


def test_dependence_producers(tmp_path):
    cases = set()

    def witness(call, reason, variant, details):
        with pytest.raises((ValueError, TypeError)) as caught:
            call()
        diagnostic = from_error(caught.value, "ai4ts-cli")
        assert_produced(diagnostic, REGISTRY, reason, variant, details=details)
        assert_produced(from_error(caught.value, "pypots-cli"), REGISTRY, reason, variant, wrapped=True)
        cases.add((reason, variant))

    witness(
        lambda: bootstrap.bootstrap_settings(50, 0, 10, 1),
        "BOOTSTRAP_BLOCK_INVALID",
        "declare_block",
        {"check": "length", "unit": "positions", "minimum": 1},
    )
    witness(
        lambda: bootstrap.bootstrap_settings(50, 2, 0, 1),
        "BOOTSTRAP_OPTIONS_INVALID",
        "choice",
        {"field": "replicates", "task": "bootstrap"},
    )
    witness(
        lambda: bootstrap.bootstrap_settings(39, 2, 10, 1),
        "BOOTSTRAP_SUPPORT_TOO_SHORT",
        "choice",
        {"complete_blocks": 19, "minimum": 20, "block": 2},
    )
    witness(
        lambda: bootstrap.time_grid(["2024-01-01T00:00:00Z", "2024-01-01T00:00:01Z"], 2),
        "DEPENDENCE_GRID_INVALID",
        "off_grid",
        {"field": "timestamps"},
    )
    witness(
        lambda: read_provenance({"timelines": ["series"]}, 1),
        "SAMPLE_DEPENDENCE_MISSING",
        "choice",
        {"field": "timelines/starts", "sample_count": 1},
    )
    witness(
        lambda: read_clock({"start_times": ["2024-01-01T00:00:00Z"]}, None, 2),
        "DEPENDENCE_GRID_INVALID",
        "window_times",
        {"field": "start_times"},
    )

    source = source_file(tmp_path, 100)
    # Without a clock and with rows never confirmed in time order, no default block exists.
    plan = {
        "roles": {**ROLES, "timestamp_col": None, "sample_id_col": None},
        "source": {"rows": 100},
        "split": {"policy": "random", "rows": {"test": list(range(80, 100))}},
        "parameters": {"window_size": 2},
        "sampling": [],
        "time_basis": "observation_index",
    }
    witness(
        lambda: imputation_bootstrap.plan_bootstrap(source, plan, replicates=10, block=None, seed=1),
        "BOOTSTRAP_BLOCK_REQUIRED",
        "choice",
        {"method": "imputation_bootstrap"},
    )
    witness(
        lambda: scoring.block_steps({"sampling": [], "time_basis": "observation_index"}, "1h"),
        "BOOTSTRAP_BLOCK_INVALID",
        "declare_block",
        {"check": "unit", "unit": "origins"},
    )
    sample = window_source(tmp_path, timelines=["series"] * 200, starts=list(range(200)))
    from ai4ts.evaluation.samples import create_plan

    sample_plan = create_plan(sample, "classification")
    witness(
        lambda: classification_bootstrap.plan_bootstrap(sample, sample_plan, independent_samples=True),
        "BOOTSTRAP_OPTIONS_INVALID",
        "choice",
        {"field": "independent_samples", "task": "classification"},
    )
    witness(
        lambda: classification_bootstrap.plan_bootstrap(sample, sample_plan, independent_samples="yes"),
        "BOOTSTRAP_OPTIONS_INVALID",
        "choice",
        {"field": "independent_samples", "task": "classification"},
    )
    # Explicit malformed grid TypeError remains TypeError, but content category INPUT.
    rows = {role: {"rows": 2} for role in ("train", "val", "test")}
    witness(
        lambda: anomaly_bootstrap.declared_grid({"a": {**rows, "time_grid": []}}),
        "DEPENDENCE_GRID_INVALID",
        "choice",
        {"field": "time_grid"},
    )
    # Actual pretest label arrays, with invalid binary content.
    path = tmp_path / "truth.npy"
    np.save(path, np.array([0, 2]))
    from ai4ts.data_protocols.preparation.registry import file_sha256

    ref = {"path": path.name, "sha256": file_sha256(path), "rows": 2}
    entities = {"a": {**rows, "val_truth": ref}}
    witness(
        lambda: anomaly_bootstrap._pretest_length(tmp_path, entities, {"a": np.arange(6)}),
        "BOOTSTRAP_LABELS_INVALID",
        "rerun",
        {"role": "train/val"},
    )
    assert_producing_coverage(REGISTRY, cases, ["dependence"])


def test_dependence_ast_coverage():
    from tests.round7b_dependence_coverage import snapshot

    actual, required = snapshot(PACKAGE, REGISTRY)
    assert actual == json.loads(Path(__file__).with_name("round7b_dependence_sites.json").read_text())
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "dependence" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path
