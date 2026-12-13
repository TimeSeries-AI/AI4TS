"""Verify stored protocol receipts and raw forecasts without model checkpoints."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ai4ts.data_protocols.preparation.registry import WindowRegistry
from ai4ts.refusals import refusal

from . import FORECAST_PROTOCOL_VERSION
from .bootstrap import SHARED_TIME_BLOCKS, bootstrap_settings
from .positions import forecast_bootstrap_grid, positions_from_registry, read_forecast_source
from .receipts import NO_CONFIRMATORY, _read_record, check_artifacts, confirmatory_evidence, read_json, read_run
from .scoring import forecast_block, forecast_selection_winner, score, test_report
from .tables import check_table_receipt, read_tables


def compare_values(actual, expected, path):
    """Compare recomputed receipt values and identify any differing field."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise refusal(
                ValueError(f"Metric fields mismatch at {path}."),
                "ANALYSIS_BINDING_MISMATCH",
                variant="restore",
                details={"check": "metric_fields", "field": path},
                message="The recorded metric fields differ from the recomputed fields.",
            )
        for key, value in expected.items():
            compare_values(actual[key], value, f"{path}.{key}")
    elif actual != expected:
        raise refusal(
            ValueError(f"Metric mismatch at {path}: recorded {actual!r}, recomputed {expected!r}."),
            "ANALYSIS_BINDING_MISMATCH",
            variant="restore",
            details={"check": "metric", "field": path},
            message="The recorded metric differs from its recomputed value.",
        )


def verify_score(
    recorded,
    table,
    positions,
    *,
    rmse=False,
    persistence=None,
    training_means=False,
    path="score",
):
    """Recompute and compare a saved score against its stored forecast table."""
    compare_values(
        recorded,
        score(
            table,
            positions,
            rmse=rmse,
            persistence=persistence,
            training_means=training_means,
        ),
        path,
    )


def _forecasts(output, manifest, plan, role, raw, period, methods, reference_tables):
    receipt = manifest.get("forecast_protocol", {}).get(role)
    if role == "test":
        output, receipt = confirmatory_evidence(output, manifest)
    registry_path = output / f"{role}_registry.json"
    document = _read_record(registry_path)
    try:
        registry = WindowRegistry.from_dict(document)
    except ValueError as error:
        if getattr(error, "reason", None) != "DECLARATION_INVALID":
            raise
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={
                "path": registry_path.name,
                "field": error.details["field"],
                "check": error.details["check"],
            },
        )
    positions = positions_from_registry(raw, plan, role, registry)
    path = output / f"{role}_forecasts.csv"
    tables = read_tables(path, positions, methods)
    if reference_tables is not None:
        references = reference_tables(raw, positions, plan["split"]["rows"]["train"], period)
        for name, expected in references.items():
            table = tables[name]
            if not np.array_equal(table.values, expected.values, equal_nan=True):
                raise refusal(
                    ValueError(f"Baseline forecast mismatch in {path.name} column {name}."),
                    "ANALYSIS_BINDING_MISMATCH",
                    variant="restore",
                    details={"check": "baseline_forecast", "path": path.name, "column": name},
                    message="The recorded baseline forecast differs from the recomputed forecast.",
                )
            if receipt is None and table.fallback is None:
                # Legacy CSVs lack fallback codes.
                tables[name] = expected
            elif not np.array_equal(table.fallback, expected.fallback):
                raise refusal(
                    ValueError(f"Baseline fallback mismatch in {path.name} column {name}."),
                    "ANALYSIS_BINDING_MISMATCH",
                    variant="restore",
                    details={"check": "baseline_fallback", "path": path.name, "column": name},
                    message="The recorded baseline fallback differs from the recomputed fallback.",
                )
    if receipt is not None:
        check_table_receipt(path, positions, receipt)
    return tables, positions


def verify_run(output, *, reference_tables=None):
    """Verify a sealed backtest under the caller's run lock.

    An optional reference factory checks baseline forecasts independently and can
    supply the fallback codes missing from pre-protocol CSVs.
    """
    manifest, source, plan = read_run(output)
    active = manifest["active_test"]
    attempt = manifest["test_access"][active] if active is not None else None
    if attempt is None and any(entry["status"] == "completed" for entry in manifest["test_access"]):
        raise refusal(
            ValueError(NO_CONFIRMATORY),
            "CONFIRMATORY_RESULT_MISSING",
            variant="recover",
            details={"path": "manifest.json", "artifact": "test.json"},
        )
    check_artifacts(output, manifest)
    selection = read_json(output / "selection.json")
    protocol = selection["protocol"]
    if "version" in protocol:
        val_receipt = manifest.get("forecast_protocol", {}).get("val", {})
        compare_values(protocol["version"], FORECAST_PROTOCOL_VERSION, "selection.protocol.version")
        compare_values(
            val_receipt.get("positions_sha256"),
            protocol["positions_sha256"],
            "selection.protocol.positions_sha256",
        )
        compare_values(
            val_receipt.get("version"),
            FORECAST_PROTOCOL_VERSION,
            "manifest.forecast_protocol.val.version",
        )
        if attempt is not None and not attempt.get("sealed_late") and "test" not in manifest["forecast_protocol"]:
            raise refusal(
                ValueError("Missing test forecast protocol receipt."),
                "CONFIRMATORY_RESULT_MISSING",
                variant="recover",
                details={"path": "manifest.json", "artifact": "forecast_protocol.test"},
            )
    metric = protocol.get("selection_metric", "macro_mae")
    period = protocol["seasonal_period"]["steps"]
    baselines = selection["baselines"]
    references = [row["method"] for row in baselines]
    trained = [row for row in selection["candidates"] if row["status"] == "trained"]
    rows = [
        *baselines,
        *(row for row in selection["candidates"] if row["status"] in ("trained", "evaluated")),
    ]
    trials = [
        (row, trial)
        for row in selection["candidates"]
        for trial in row.get("trials", [])
        if trial["status"] == "trained"
    ]
    methods = [row["method"] for row in rows] + [trial["forecast_column"] for _, trial in trials]
    raw = read_forecast_source(source, plan, "test" if attempt else "val")
    tables, positions = _forecasts(output, manifest, plan, "val", raw, period, methods, reference_tables)
    for row in rows:
        name = row["method"]
        recorded = {
            "metrics": row["validation"],
            **{k: v for k, v in row.items() if k.endswith("_count")},
        }
        verify_score(
            recorded,
            tables[name],
            positions,
            rmse="macro_rmse" in row["validation"],
            training_means=name == "persistence",
            path=f"{name}.validation",
        )
        if row.get("status") == "trained":
            candidate = read_json(output / "candidates" / name / "result.json")
            compare_values(candidate["validation"], row["validation"], f"{name}.result.validation")
    for row, trial in trials:
        name = trial["forecast_column"]
        trial_path = f"{row['method']}.trial[{trial['number']}]"
        verify_score(
            {"metrics": trial["validation"]},
            tables[name],
            positions,
            rmse="macro_rmse" in trial["validation"],
            path=f"{trial_path}.validation",
        )
        candidate = read_json(output / "candidates" / row["method"] / "trials" / str(trial["number"]) / "result.json")
        compare_values(
            candidate["validation"],
            trial["validation"],
            f"{trial_path}.result.validation",
        )
    for row in trained:
        if "trials" not in row:
            continue
        best = min(
            (trial for trial in row["trials"] if trial["status"] == "trained"),
            key=lambda trial: trial["validation"][metric],
        )
        compare_values(row["best_trial"], best["number"], f"{row['method']}.best_trial")
        if not np.array_equal(
            tables[row["method"]].values,
            tables[best["forecast_column"]].values,
            equal_nan=True,
        ):
            raise refusal(
                ValueError(f"Best trial forecasts differ from selected candidate {row['method']}."),
                "SELECTION_CHANGED",
                variant="restore",
                details={"check": "trial_forecasts", "path": "selection.json"},
            )
    winner = forecast_selection_winner(rows, metric, protocol.get("tie_margin", 0))
    compare_values(selection["selected_method"], winner["method"], "selection.selected_method")
    compare_values(
        selection["status"],
        "baseline_selected" if winner in baselines else "model_selected",
        "selection.status",
    )

    if attempt is not None:
        _verify_test(
            output,
            manifest,
            plan,
            raw,
            period,
            rows,
            winner,
            references,
            attempt,
            reference_tables,
        )
    return {
        "status": "verified",
        "artifacts": len(manifest["artifacts"]),
        "test": attempt is not None,
    }


def _verify_test(
    output,
    manifest,
    plan,
    raw,
    period,
    rows,
    winner,
    references,
    attempt,
    reference_tables,
):
    if attempt["selection_sha256"] != manifest["artifacts"]["selection.json"]:
        raise refusal(
            ValueError("The test receipt references a different frozen selection."),
            "SELECTION_CHANGED",
            variant="restore",
            details={"check": "selection_sha256", "path": "test.json"},
        )
    directory, _ = confirmatory_evidence(output, manifest)
    report = read_json(directory / "test.json")
    failures = {name: row for name, row in report["non_selected_candidates"].items() if row.get("status") == "failed"}
    non_selected = {row["method"] for row in rows} - set(references) - {winner["method"]}
    if not failures.keys() <= non_selected:
        raise refusal(
            ValueError("Unexpected test failure record for a non-selected candidate."),
            "TEST_ALREADY_USED",
            variant="choice",
            details={"action": "verify_test", "test_access": "recorded"},
        )
    if any(
        set(row) != {"status", "error_type", "message"}
        or not all(isinstance(row[key], str) for key in ("error_type", "message"))
        for row in failures.values()
    ):
        raise refusal(
            ValueError("Unexpected test failure record for a non-selected candidate."),
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": "test.json", "field": "non_selected_candidates", "check": "structure"},
        )
    methods = [row["method"] for row in rows if row["method"] not in failures]
    tables, positions = _forecasts(output, manifest, plan, "test", raw, period, methods, reference_tables)
    bootstrap = attempt["bootstrap"]
    grid = None
    if "scheme" in bootstrap:
        if bootstrap["scheme"] != SHARED_TIME_BLOCKS:
            raise refusal(
                ValueError(f"Unknown forecast bootstrap scheme {bootstrap['scheme']!r}."),
                "ANALYSIS_RECORD_INVALID",
                variant="restore",
                details={"field": "bootstrap.scheme", "check": "unsupported"},
            )
        grid = forecast_bootstrap_grid(None, plan, raw=raw, registry=positions.registry)
    # A default block is recomputed from the same plan, span and seasonal period it was decided by.
    length, rule = forecast_block(plan, bootstrap["block"], grid[1] if grid else 0, period)
    compare_values(bootstrap["block_origins"], length, "test.bootstrap.block_origins")
    # A default block records the rule that decided it, and a declared block records none.
    compare_values(bootstrap.get("block_rule"), rule, "test.bootstrap.block_rule")
    compare_values(bootstrap["seed"], manifest["seed"], "test.bootstrap.seed")
    if grid is not None:
        expected = bootstrap_settings(
            grid[1], length, bootstrap["replicates"], manifest["seed"], require_minimum=False, rule=rule
        )
        compare_values({key: bootstrap.get(key) for key in expected}, expected, "test.bootstrap.settings")
    compare_values(
        report,
        test_report(
            tables,
            winner["method"],
            references,
            raw,
            plan["split"]["rows"]["train"],
            positions,
            bootstrap,
            failures,
            winner,
            grid=grid,
        ),
        "test",
    )
