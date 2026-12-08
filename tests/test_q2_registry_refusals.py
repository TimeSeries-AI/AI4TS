"""Reject unproven supplied registry content without claiming recorded authorship."""

import copy
import json

import numpy as np
import pytest

from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.data_protocols.preparation.reconstruction import reconstruct_from_predictions, reconstruct_semantic_csv
from ai4ts.data_protocols.preparation.registry import WindowRegistry
from ai4ts.data_protocols.preparation.task_exports import export_classifications
from ai4ts.tsa_cli_core import from_error
from tests.test_task_data import classification_source
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


def refused(call, check, *, field="registry", match=None):
    with pytest.raises(ValueError, match=match) as caught:
        call()
    assert type(caught.value) is ValueError
    for origin in ("ai4ts-cli", "pypots-cli"):
        entry = assert_produced(
            from_error(caught.value, origin),
            REGISTRY,
            "DECLARATION_INVALID",
            "recover",
            details={"field": field, "check": check},
            wrapped=origin != "ai4ts-cli",
        )
        assert entry["category"] == "INPUT" and entry["requires_approval"] is True


@pytest.fixture
def imputation(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("entity,x\na,1\na,2\na,3\na,4\n")
    data = prepare_for_pypots(
        source, task="imputation", window_size=2, schema_mapping={"sample_id_col": "entity", "feature_cols": ["x"]}
    )
    return source, data["registry"], np.ones(data["X"].shape)


@pytest.mark.parametrize(
    "updates,check,message",
    [
        ({"format_version": 999}, "format_version", "Unsupported registry format: 999"),
        ({"preprocessing": "unsupported"}, "preprocessing", "Invalid registry preprocessing binding"),
        ({"feature_semantics": {}}, "feature_semantics", "Incomplete registry feature semantics"),
        ({"covariates_sha256": "a" * 64}, "covariates", "Incomplete registry covariate binding"),
    ],
)
def test_registry_decoder(imputation, tmp_path, updates, check, message):
    source, registry, _ = imputation
    # A genuinely written record and a caller-supplied byte-for-byte copy have no
    # distinguishable provenance at this decoder.
    recorded = tmp_path / "recorded.json"
    registry.to_json(recorded)
    broken = dict(json.loads(recorded.read_text()), **updates)
    recorded.write_text(json.dumps(broken))
    supplied = tmp_path / "supplied.json"
    supplied.write_bytes(recorded.read_bytes())
    before = source.read_bytes(), recorded.read_bytes(), supplied.read_bytes()
    for path in (recorded, supplied):
        refused(lambda path=path: WindowRegistry.from_json(path), check, match=message)
    assert before == (source.read_bytes(), recorded.read_bytes(), supplied.read_bytes())


@pytest.mark.parametrize(
    "fault,check",
    [
        ("version", "format_version"),
        ("source", "prediction_binding"),
        ("binding", "prediction_binding"),
        ("shape", "prediction_shape"),
        ("feature_order", "feature_order"),
        ("window", "window_coverage"),
        ("coverage", "row_coverage"),
    ],
)
def test_unproven_registry_binding(imputation, fault, check):
    source, registry, prediction = imputation
    registry = copy.deepcopy(registry)
    if fault == "version":
        registry.format_version = 1
    elif fault == "source":
        registry.source_sha256 = "0" * 64
    elif fault == "shape":
        prediction = prediction[:0]
    elif fault == "feature_order":
        registry.feature_columns = []
    elif fault == "window":
        registry.entries[0].window_id = 99
    elif fault == "coverage":
        registry.entries[1].row_indices = registry.entries[0].row_indices.copy()
    binding = registry.prediction_binding()
    if fault == "binding":
        binding = {}
    before = source.read_bytes()
    refused(lambda: registry.validate_binding(prediction, source, binding), check)
    assert source.read_bytes() == before


@pytest.mark.parametrize(
    "fault,check",
    [
        ("binding", "task_binding"),
        ("scaler", "scaler"),
        ("window", "window_coverage"),
        ("positions", "source_positions"),
        ("coverage", "row_coverage"),
    ],
)
def test_task_registry_binding(tmp_path, fault, check):
    source, _, train = classification_source(tmp_path)
    registry = copy.deepcopy(train["registry"])
    state = train["task_state"]
    if fault == "scaler":
        registry.scaler_sha256 = "0" * 64
    elif fault == "window":
        registry.entries[0].window_id = 99
    elif fault == "positions":
        registry.entries[0].row_indices.reverse()
    elif fault == "coverage":
        registry.entries.pop()
    binding = registry.prediction_binding() if fault != "binding" else {}
    before = source.read_bytes()
    refused(lambda: registry.validate_task_binding(source, binding, state), check)
    assert source.read_bytes() == before


def test_public_export_comparisons(tmp_path, imputation):
    source, reg, pred = imputation
    refused(lambda: reconstruct_from_predictions(pred[:0], reg), "prediction_shape", field="reconstruction")
    refused(lambda: reconstruct_semantic_csv(pred, reg, source, reg.prediction_binding(), {}), "scaler_kind")
    sample, _, train = classification_source(tmp_path)
    r = train["registry"]
    refused(
        lambda: export_classifications(
            np.zeros((r.n_windows, 2)), r, sample, r.prediction_binding(), train["task_state"]
        ),
        "class_probabilities",
        field="prediction",
    )


def test_recorded_column_account(tmp_path):
    from click.testing import CliRunner

    from ai4ts.cli import cli
    from tests.test_round7b_fingerprints import _cli, _source

    source = _source(tmp_path / "source.csv")
    root = tmp_path / "plan"
    result = CliRunner().invoke(
        cli, ["data", "plan", "--input", str(source), "--task", "imputation", "--output", str(root), "--json"]
    )
    assert result.exit_code == 0, result.output
    path = root / "column-account.json"
    account = json.loads(path.read_text())
    account["plan_sha256"] = "0" * 64
    path.write_text(json.dumps(account))
    before = path.read_bytes()
    _cli(
        ["data", "plan-summary", "--plan", root / "plan.json"],
        "RESULT_BINDING_MISMATCH",
        "bound",
        1,
        {"field": "column_account", "check": "plan_digest", "path": "column-account.json"},
    )
    assert path.read_bytes() == before


def test_supplied_merge_keys(tmp_path):
    from tests.test_round7b_fingerprints import _cli

    path = tmp_path / "sources.json"
    path.write_text('{"wrong": []}')
    _cli(
        ["data", "merge", "plan", "--sources", path, "--output", tmp_path / "out"],
        "DECLARATION_INVALID",
        "recover",
        1,
        {"field": "sources", "check": "keys"},
    )


@pytest.mark.parametrize("option,value", [("--window-stride", "2"), ("--window-phase", "aligned")])
def test_forecast_only_options(tmp_path, option, value):
    from tests.test_round7b_fingerprints import _cli, _source

    path = _source(tmp_path / "source.csv")
    _cli(
        ["data", "plan", "--input", path, "--task", "imputation", "--output", tmp_path / "out", option, value],
        "RESOURCE_OPTIONS_INVALID",
        "rerun",
        2,
        {"option": option},
    )


@pytest.mark.parametrize(
    "contents,check,error_type",
    [
        (b"{", "decode", json.JSONDecodeError),
        (b"\xff", "decode", UnicodeDecodeError),
        (b"{}", "structure", ValueError),
        (b"[]", "structure", ValueError),
        (b'{"window_size": 2, "n_features": 1, "entries": [{"unknown": 1}]}', "structure", ValueError),
        (b'{"window_size": 2, "n_features": 1, "entries": {}}', "structure", ValueError),
    ],
)
def test_malformed_registry(tmp_path, contents, check, error_type):
    path = tmp_path / "registry.json"
    path.write_bytes(contents)
    with pytest.raises(error_type) as caught:
        WindowRegistry.from_json(path)
    assert type(caught.value) is error_type
    assert_produced(
        from_error(caught.value, "ai4ts-cli"),
        REGISTRY,
        "DECLARATION_INVALID",
        "recover",
        details={"field": "registry", "check": check},
    )
    if check == "structure":
        refused(lambda: WindowRegistry.from_dict(json.loads(contents)), check)
    assert path.read_bytes() == contents


@pytest.mark.parametrize("contents,error_type", [(b"{", json.JSONDecodeError), (b"\xff", UnicodeDecodeError)])
def test_declaration_decode(tmp_path, contents, error_type):
    from ai4ts.data_protocols.temporal.sources import declaration

    path = tmp_path / "declaration.json"
    path.write_bytes(contents)
    with pytest.raises(error_type) as caught:
        declaration(path)
    assert type(caught.value) is error_type
    assert_produced(
        from_error(caught.value, "ai4ts-cli"),
        REGISTRY,
        "DECLARATION_INVALID",
        "recover",
        details={"field": "file", "check": "decode", "path": path.name},
    )


@pytest.mark.parametrize("contents,check", [(b"{", "decode"), (b"[]", "structure"), (b"{}", "structure")])
def test_malformed_recorded_column_account(tmp_path, contents, check):
    from click.testing import CliRunner

    from ai4ts.cli import cli
    from tests.test_round7b_fingerprints import _cli, _source

    source = _source(tmp_path / "source.csv")
    root = tmp_path / "plan"
    result = CliRunner().invoke(
        cli, ["data", "plan", "--input", str(source), "--task", "imputation", "--output", str(root), "--json"]
    )
    assert result.exit_code == 0, result.output
    path = root / "column-account.json"
    path.write_bytes(contents)
    _cli(
        ["data", "plan-summary", "--plan", root / "plan.json"],
        "ANALYSIS_RECORD_INVALID",
        "restore",
        1,
        {"field": "column_account", "check": check, "path": path.name},
    )
    assert path.read_bytes() == contents


def test_recorded_column_account_read_failure(tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    from click.testing import CliRunner

    from ai4ts.cli import cli
    from tests.test_round7b_fingerprints import _cli, _source

    source = _source(tmp_path / "source.csv")
    root = tmp_path / "plan"
    result = CliRunner().invoke(
        cli, ["data", "plan", "--input", str(source), "--task", "imputation", "--output", str(root), "--json"]
    )
    assert result.exit_code == 0, result.output
    path = root / "column-account.json"
    original = Path.read_text

    def denied(self, *args, **kwargs):
        if self == path:
            raise PermissionError(errno.EACCES, "injected read failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    _cli(
        ["data", "plan-summary", "--plan", root / "plan.json"],
        "FILE_INACCESSIBLE",
        "restore_access",
        1,
        {"path": path.name, "error": "PermissionError"},
    )
