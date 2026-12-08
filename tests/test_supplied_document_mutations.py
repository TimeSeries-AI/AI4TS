"""Mutated supplied documents are refused with a typed reason, never an untyped crash or a wrong result.

Task states are decoded and used to prepare held-out data; scaler states go through their validator; registries go
through decoding and both reconstructions, as `data reconstruct` consumes a supplied registry.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.pipeline import prepare_for_pypots
from ai4ts.data_protocols.preparation.reconstruction import reconstruct_from_predictions, reconstruct_semantic_csv
from ai4ts.data_protocols.preparation.registry import WindowRegistry
from ai4ts.data_protocols.preparation.scaling import validate_scaler
from ai4ts.data_protocols.temporal.sources import declaration
from ai4ts.tsa_cli_core import from_error

DELETE = object()
# Valid JSON values of every type, plus integers no float can hold and the non-finite numbers Python's parser accepts.
REPLACEMENTS = (DELETE, None, [], {}, "x", -1, 0, True, 10**100, 10**400, 10**3000, float("inf"), float("nan"))


def _paths(document, prefix=()):
    """The root and every key path; a list contributes its first and last items."""
    if not prefix:
        yield ()
    if isinstance(document, dict):
        for key, value in document.items():
            yield (*prefix, key)
            yield from _paths(value, (*prefix, key))
    elif isinstance(document, list) and document:
        for index in sorted({0, len(document) - 1}):
            yield (*prefix, index)
            yield from _paths(document[index], (*prefix, index))


def _mutated(document, path, replacement):
    if not path:
        return copy.deepcopy(document if replacement is DELETE else replacement)
    changed = copy.deepcopy(document)
    parent = changed
    for key in path[:-1]:
        parent = parent[key]
    if replacement is DELETE:
        del parent[path[-1]]
    else:
        parent[path[-1]] = copy.deepcopy(replacement)
    return changed


def _documents(tmp_path):
    """Documents written by the tools themselves, in JSON form as a user would supply them."""
    routed_source = tmp_path / "routed.csv"
    pd.DataFrame(
        {
            "id": ["a"] * 6 + ["b"] * 6,
            "tag": ["001", "002", None, "NA", "001", "002"] * 2,
            "y": [2, 6, 8, 4, 5, 7, 10, 11, 12, 13, 14, 15],
            "z": [20, 40, 80, 60, 50, 70, 100, 110, 120, 130, 140, 150],
        }
    ).to_csv(routed_source, index=False)
    routed = prepare_for_pypots(
        routed_source,
        task="forecasting",
        window_size=3,
        n_pred_steps=1,
        target_features=["z", "y"],
        missing_rate=0,
        schema_mapping={"sample_id_col": "id", "feature_cols": ["tag", "y", "z"]},
        covariates={
            "tag": {
                "role": "known",
                "kind": "categorical",
                "evidence": {"origin": "user-confirmed", "reference": "Fixture"},
            }
        },
        preprocessing="standard-v1",
    )
    units_source = tmp_path / "units.csv"
    units_source.write_text("id,a,b\n" + "".join(f"{i // 8},{i},{i * 2}\n" for i in range(32)))
    units = prepare_for_pypots(
        units_source,
        task="forecasting",
        window_size=4,
        n_pred_steps=2,
        target_features=["b", "a"],
        missing_rate=0,
        schema_mapping={"sample_id_col": "id", "feature_cols": ["a", "b"]},
        preprocessing="standard-v1",
        feature_units={"a": "m", "b": "s"},
    )
    labelled_source = tmp_path / "labelled.csv"
    labelled_source.write_text("id,label,a,b\n001,zebra,1,2\n001,zebra,3,4\n002,ant,5,6\n002,ant,7,8\n")
    labelled = prepare_for_pypots(
        labelled_source,
        task="classification",
        schema_mapping={"sample_id_col": "id", "label_col": "label", "feature_cols": ["a", "b"]},
        preprocessing=None,
        missing_rate=0,
    )

    imputation_source = tmp_path / "imputation.csv"
    imputation_source.write_text(units_source.read_text())
    imputation = prepare_for_pypots(
        imputation_source,
        task="imputation",
        window_size=4,
        missing_rate=0.25,
        schema_mapping={"sample_id_col": "id", "feature_cols": ["a", "b"]},
        preprocessing="standard-v1",
        feature_units={"a": "m", "b": "s"},
    )

    def plain(value):
        return json.loads(json.dumps(value, allow_nan=False))

    def reconstructed(base, semantic=None):
        """Decode a registry as `data reconstruct` does, then reconstruct predictions with it.

        Every prediction cell is distinct, so an accepted registry must use each claimed step exactly once. The sample
        IDs must sort, as `data reconstruct` writes the CSV in ID order. Outside forecasting, the windows tile each
        sample, so an accepted change can only touch fields the reconstruction does not read.
        """
        predictions = np.arange(base.n_windows * base.window_size * base.n_features, dtype=float)
        predictions = predictions.reshape(base.n_windows, base.window_size, base.n_features)

        def consume(document):
            registry = WindowRegistry.from_dict(document)
            result = reconstruct_from_predictions(predictions, registry)
            rows = np.concatenate([np.empty((0, base.n_features)), *result.values()])
            claimed = sum(entry.actual_length for entry in registry.entries)
            assert len(rows) == claimed == len(np.unique(rows[:, 0])), "accepted registry misindexes predictions"
            sorted(result)
            if base.task_type != "forecasting":
                expected = reconstruct_from_predictions(predictions, base)
                assert result.keys() == expected.keys(), "accepted registry moves windows between samples"
                assert all(np.array_equal(result[key], expected[key]) for key in expected), (
                    "accepted registry changes values"
                )
            if semantic is not None:
                reconstruct_semantic_csv(predictions, registry, *semantic)

        return consume

    def prepared(source, task, preprocessing):
        """Decode a task state and prepare held-out data with it, as `data prepare --task_state` does."""

        def consume(document):
            prepare_for_pypots(
                source,
                task=task,
                set_type="test",
                task_state=declaration(document),
                preprocessing=preprocessing,
                missing_rate=0,
            )

        return consume

    scaler = plain(units["task_state"]["scaler_state"])
    semantic = (imputation_source, imputation["registry"].prediction_binding(), imputation["scaler_state"])
    return {
        "routed forecast state": (plain(routed["task_state"]), prepared(routed_source, "forecasting", "standard-v1")),
        "units forecast state": (plain(units["task_state"]), prepared(units_source, "forecasting", "standard-v1")),
        "raw classification state": (plain(labelled["task_state"]), prepared(labelled_source, "classification", None)),
        "scaler state": (scaler, lambda doc: validate_scaler(doc, list(scaler["feature_columns"]))),
        "routed registry": (plain(routed["registry"].to_dict()), reconstructed(routed["registry"])),
        "units registry": (plain(units["registry"].to_dict()), reconstructed(units["registry"])),
        "imputation registry": (
            plain(imputation["registry"].to_dict()),
            reconstructed(imputation["registry"], semantic),
        ),
    }


def test_mutated_supplied_documents_are_refused_with_a_reason(tmp_path):
    escapes, totals = [], {}
    for name, (document, validate) in _documents(tmp_path).items():
        validate(copy.deepcopy(document))  # the unmutated document is valid
        counts = {"mutations": 0, "accepted": 0, "refused": 0}
        for path in _paths(document):
            for replacement in REPLACEMENTS:
                counts["mutations"] += 1
                try:
                    validate(_mutated(document, path, replacement))
                except Exception as error:  # noqa: BLE001 - the assertion is about every escaping exception
                    diagnostic = from_error(error, "ai4ts-cli")
                    if diagnostic.get("reason") and diagnostic["category"] == "INPUT":
                        counts["refused"] += 1
                    else:
                        label = "delete" if replacement is DELETE else repr(replacement)
                        escapes.append(f"{name} {'.'.join(map(str, path))} {label}: {type(error).__name__} {error}")
                else:
                    counts["accepted"] += 1
        totals[name] = counts
    assert not escapes, f"{len(escapes)} untyped refusals:\n" + "\n".join(escapes[:60])
    assert all(counts["refused"] for counts in totals.values())
