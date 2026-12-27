"""Independent saved-array checks; no statistical or forecasting backend calls."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json
import zipfile
from pathlib import Path

import numpy as np

from ai4ts.data_protocols.metadata.semantic_identity import verified_result_identity

from ..refusals import count, mapping, refusal, require_binding, require_record, require_typed, sequence, text
from .artifacts import ANALYSIS_RESULT_VERSIONS, SCHEMA, _validate, read_json, sha, write_json
from .capabilities import CATALOG


def _require(condition, message, *, reason, variant, details):
    if not condition:
        raise refusal(ValueError(message), reason, variant=variant, details=details)


def _same(actual, expected, message, check):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require_binding(
        actual.shape == expected.shape and np.allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True),
        message,
        check,
    )


def _safe_file(root, relative, limit=32 * 1024 * 1024):
    path = Path(relative)
    _require(
        isinstance(relative, str) and not path.is_absolute() and ".." not in path.parts and "\\" not in relative,
        "Analysis path escapes its bundle",
        reason="ANALYSIS_FILE_UNSAFE",
        variant="restore",
        details={"path": "complete.json", "check": "path_escape"},
    )
    result = root / path
    locus = relative if len(relative) <= 256 else "complete.json"
    _require(
        all(not p.is_symlink() for p in [result, *result.parents] if p == root or root in p.parents),
        "Linked analysis files are not supported",
        reason="ANALYSIS_FILE_UNSAFE",
        variant="restore",
        details={"path": locus, "check": "symlink"},
    )
    _require(
        result.is_file(),
        "Missing or oversized analysis file",
        reason="ANALYSIS_ARTIFACT_MISSING",
        variant="restore",
        details={"path": locus, "artifact": "analysis file", "check": "file_missing"},
    )
    _resource_bound(result.stat().st_size, limit, "artifact_bytes", "bytes", "Missing or oversized analysis file")
    _require(
        root.resolve() in result.resolve().parents,
        "Missing or oversized analysis file",
        reason="ANALYSIS_FILE_UNSAFE",
        variant="restore",
        details={"path": locus, "check": "path_escape"},
    )
    return result


def _resource_bound(measured, maximum, limit, unit, message):
    if measured > maximum:
        raise refusal(
            ValueError(message),
            "RESOURCE_LIMIT_EXCEEDED",
            variant="artifact_limit",
            details={"limit": limit, "measured": measured, "maximum": maximum, "unit": unit},
        )


def _numeric_archive(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        _resource_bound(
            len(entries), 512, "numeric_archive_members", "members", "Numeric archive exceeds its uncompressed budget"
        )
        _resource_bound(
            sum(e.file_size for e in entries),
            32 * 1024 * 1024,
            "numeric_archive_bytes",
            "bytes",
            "Numeric archive exceeds its uncompressed budget",
        )
        _require(
            len({e.filename for e in entries}) == len(entries),
            "Duplicate numeric archive members",
            reason="ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "arrays", "check": "duplicate_archive_members"},
        )
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name] for name in archive.files}
    _require(
        all(a.dtype.kind in "bifu" and a.ndim <= 2 and a.size <= 65536 for a in result.values()),
        "Unsupported numeric array type or shape",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "arrays", "check": "array_type_shape"},
    )
    return result


def _profile(record, values, rows):
    facts = record["result"]
    finite, missing = np.isfinite(values), np.isnan(values)
    require_binding(
        facts["observations"] == len(values)
        and facts["finite_observations"] == int(finite.sum())
        and facts["missing_cells"] == int(missing.sum())
        and facts["all_missing"] == (not finite.any()),
        "Profile observation or missing denominator differs",
        "profile_denominator",
    )
    _same(facts["missing_rate"], missing.mean(), "Profile missing rate differs", "profile_missing_rate")
    require_binding(
        facts["constant"] == bool(finite.any() and np.ptp(values[finite]) == 0),
        "Constant marker differs",
        "constant_marker",
    )
    if finite.any():
        _same(
            list(facts["quantiles"].values()),
            np.quantile(values[finite], [0, 0.25, 0.5, 0.75, 1]),
            "Quantiles differ",
            "quantiles",
        )
    else:
        require_binding(facts["quantiles"] is None, "All-missing quantiles must be unknown", "all_missing_quantiles")
    reconstructed = np.zeros(len(values), dtype=bool)
    for run in facts["missing_runs"]:
        start, end = rows.index(run["start_row"]), rows.index(run["end_row"])
        require_binding(
            end >= start and run["observations"] == end - start + 1 and not reconstructed[start : end + 1].any(),
            "Invalid missing-run mapping",
            "missing_run_mapping",
        )
        reconstructed[start : end + 1] = True
    require_binding(np.array_equal(reconstructed, missing), "Missing-run coverage differs", "missing_run_coverage")


def _diagnostic(record, values, temporal, plan, arrays):
    method, data = record["method"], record["result"]
    numeric = {k: arrays[v] for k, v in record["arrays"].items()}
    if method == "profile":
        _profile(record, values, record["row_indices"])
    elif method in ("acf", "pacf"):
        nlags = min(40, len(values) // 4)
        expected = (
            {"nlags": nlags, "missing": "conservative", "fft": True, "adjusted": False}
            if method == "acf"
            else {"nlags": nlags, "method": "ywm"}
        )
        require_binding(
            data["parameters"] == expected and data["confidence_intervals"] is None,
            "Lag parameters differ",
            "lag_parameters",
        )
        require_binding(
            data["parameters"]["nlags"] == nlags and numeric[method].shape == (nlags + 1,),
            "Lag dimensions differ",
            "lag_dimensions",
        )
        _require(
            np.isfinite(numeric[method]).all(),
            "Nonfinite lag values",
            reason="ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "lag_values", "check": "lag_values"},
        )
        _same(numeric[method][0], 1, "Lag zero differs", "lag_zero")
        if method == "acf":
            finite = np.isfinite(values)
            pairs = np.array([int((finite[: len(values) - lag] & finite[lag:]).sum()) for lag in range(nlags + 1)])
            require_binding(data["parameters"]["missing"] == "conservative", "Missing policy changed", "missing_policy")
            _same(data["pair_counts"], pairs, "Lag support differs", "lag_support")
            _same(numeric["pair_counts"], pairs, "Saved lag support differs", "saved_lag_support")
            for value, expected, count in zip(data["values"], numeric[method], pairs):
                require_binding(
                    value is None if count < 8 else value is not None and np.isclose(value, expected),
                    "Low-support lag semantics differ",
                    "low_support_lag",
                )
        else:
            _same(data["values"], numeric[method], "PACF record differs from saved array", "pacf_saved_array")
    elif method in ("adf", "kpss"):
        expected = (
            {"regression": "c", "maxlag": min(12, len(values) // 4 - 1), "autolag": "AIC"}
            if method == "adf"
            else {"regression": "c", "nlags": min(12, max(1, len(values) // 8))}
        )
        require_binding(data["parameters"] == expected, "Statistical test parameters differ", "test_parameters")
        _require(
            np.isfinite(data["statistic"]) and 0 <= data["pvalue"] <= 1,
            "Invalid recorded test statistic",
            reason="ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "statistic", "check": "test_statistic"},
        )
        expected_null = "unit root" if method == "adf" else "level stationarity"
        require_binding(
            data["null_hypothesis"] == expected_null, "Statistical null hypothesis differs", "null_hypothesis"
        )
        if method == "adf":
            require_binding(
                data["effective_observations"] == len(values) - data["used_lag"] - 1,
                "ADF effective observations differ",
                "adf_observations",
            )
        else:
            require_binding(data["effective_observations"] == len(values), "KPSS support differs", "kpss_support")
    elif method == "stl":
        require_binding(data["parameters"]["robust"] is True, "STL robust setting differs", "stl_robust")
        require_binding(
            all(v.shape == values.shape and np.isfinite(v).all() for v in numeric.values()),
            "STL component shapes differ",
            "stl_shapes",
        )
        _same(
            numeric["trend"] + numeric["seasonal"] + numeric["residual"],
            values,
            "STL reconstruction differs",
            "stl_reconstruction",
        )
        require_binding(data["parameters"]["period"] == plan["request"]["period"], "STL period differs", "stl_period")
        error = np.max(np.abs(values - numeric["trend"] - numeric["seasonal"] - numeric["residual"]))
        _same(data["reconstruction_max_error"], error, "STL reconstruction error differs", "stl_reconstruction_error")
    elif method == "lombscargle":
        low, high = plan["request"]["period_range"]
        require_binding(
            data["parameters"]
            == {"floating_mean": True, "normalize": True, "period_range_seconds": [low, high], "frequency_points": 256},
            "Spectral parameters differ",
            "spectral_parameters",
        )
        expected = np.linspace(2 * np.pi / high, 2 * np.pi / low, 256)
        _same(numeric["angular_frequency"], expected, "Physical frequency conversion differs", "physical_frequency")
        _require(
            numeric["power"].shape == (256,) and np.isfinite(numeric["power"]).all(),
            "Invalid spectrum",
            reason="ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "spectrum", "check": "spectrum"},
        )
        _same(
            data["finite_positions"],
            np.flatnonzero(np.isfinite(values)),
            "Spectral source mask differs",
            "spectral_source_mask",
        )
        peak = int(np.argmax(numeric["power"]))
        require_binding(
            data["peak_index"] == peak and data["significance"] is None,
            "Spectral peak or significance differs",
            "spectral_peak",
        )
        _same(
            data["candidate_period_seconds"], 2 * np.pi / expected[peak], "Candidate period differs", "candidate_period"
        )


def _baselines(records, source, plan, arrays):
    by_pair = {}
    for item in records:
        by_pair.setdefault((item["entity"], item["feature"]), []).append(item)
    for group in plan["groups"]:
        for feature in plan["request"]["targets"]:
            pair = by_pair[group["entity"], feature]
            split = group["partitions"]
            truth = {name: source.loc[rows, feature].to_numpy(dtype=float) for name, rows in split.items()}
            scores = {}
            for item in pair:
                numeric = {k: arrays[v] for k, v in item["arrays"].items()}
                if item["status"] == "succeeded" and not (
                    item["validation"] is not None and "val_prediction" in numeric
                ):
                    raise refusal(
                        ValueError("Successful baseline lacks validation evidence"),
                        "SELECTION_CHANGED",
                        variant="restore",
                        details={"check": "validation_evidence"},
                    )
                _require(
                    item["origin_row"] == group["origin_row"],
                    "Forecast origin differs",
                    reason="ANALYSIS_CALL_ORDER_INVALID",
                    variant=None,
                    details={"check": "forecast_origin"},
                )
                _same(numeric["train"], truth["train"], "Training context differs", "training_context")
                for role in ("val", "test"):
                    mask = np.isfinite(truth[role])
                    _same(numeric[role + "_truth"], truth[role], "Forecast truth differs", "forecast_truth")
                    require_binding(np.array_equal(numeric[role + "_mask"], mask), "Target mask differs", "target_mask")
                    key = role + "_prediction"
                    if key not in numeric:
                        continue
                    horizon = group["validation_fh" if role == "val" else "test_fh"]
                    period = 1 if item["method"] == "last-value" else plan["request"]["seasonal_period"]
                    require_binding(
                        item["parameters"] == {"strategy": "last", "sp": period},
                        "Baseline parameters differ",
                        "baseline_parameters",
                    )
                    expected = truth["train"][-period:][(np.asarray(horizon) - 1) % period]
                    _same(numeric[key], expected, "Closed-form baseline forecast differs", "baseline_forecast")
                    facts = item["validation" if role == "val" else "test"]
                    require_binding(
                        facts["scored_positions"] == int(mask.sum())
                        and facts["excluded_positions"] == int((~mask).sum()),
                        "Forecast metric denominator differs",
                        "forecast_denominator",
                    )
                    if mask.any():
                        score = float(np.abs(expected[mask] - truth[role][mask]).mean())
                        _same(facts["mae"], score, "Forecast MAE differs", "forecast_mae")
                        if role == "val":
                            scores[item["method"]] = score
                    else:
                        require_binding(facts["mae"] is None, "No truth cannot have a score", "score_without_truth")
            if len(scores) == len(pair):
                chosen = min(scores, key=lambda name: (scores[name], name != "last-value"))
                if not ([i["method"] for i in pair if i["selected"]] == [chosen]):
                    raise refusal(
                        ValueError("Validation selection differs"),
                        "SELECTION_CHANGED",
                        variant="restore",
                        details={"check": "selected_method"},
                    )
                if not (all("test_prediction" not in i["arrays"] for i in pair if i["method"] != chosen)):
                    raise refusal(
                        ValueError("Unselected candidate was tested"),
                        "TEST_ALREADY_USED",
                        variant="choice",
                        details={"action": "verify_baselines", "test_access": "recorded"},
                    )
                winner = next(i for i in pair if i["method"] == chosen)
                if not (
                    winner["status"] != "succeeded"
                    or (winner.get("test") is not None and "test_prediction" in winner["arrays"])
                ):
                    raise refusal(
                        ValueError("Successful selected baseline lacks final test evidence"),
                        "CONFIRMATORY_RESULT_MISSING",
                        variant="recover",
                        details={"path": "results.json"},
                    )
            else:
                if any(i["selected"] or i.get("test") for i in pair):
                    raise refusal(
                        ValueError("Incomplete comparison cannot select or test"),
                        "SELECTION_CHANGED",
                        variant="restore",
                        details={"check": "incomplete_comparison"},
                    )


def _ledger(ledger, records, plan):
    """Check per-method call evidence and ordering, including failed attempts."""
    diagnostic = plan["request"]["kind"] == "diagnostics"
    conditions = {(r["entity"], r["feature"], r["method"]): r for r in plan["applicability"]}
    by_key = {(r["entity"], r["feature"], r["method"]): r for r in records}
    seen = {}
    for index, call in enumerate(ledger):
        key = (call["entity"], call["feature"], call["method"])
        _require(
            key in by_key and key in conditions and conditions[key]["status"] == "ready",
            "Call outside applicable plan",
            reason="ANALYSIS_CALL_ORDER_INVALID",
            variant=None,
            details={"check": "unplanned_call"},
        )
        operation = call["operation"]
        signature = (key, operation, call.get("split"))
        _require(
            signature not in seen,
            "Repeated analysis call; automatic retries are unsupported",
            reason="ANALYSIS_CALL_ORDER_INVALID",
            variant=None,
            details={"check": "repeated_call"},
        )
        seen[signature] = index
        if diagnostic:
            require_binding(
                operation == "statistical_estimation", "Diagnostic call kind differs", "diagnostic_call_kind"
            )
            continue
        item = by_key[key]
        group = next(g for g in plan["groups"] if g["entity"] == item["entity"])
        if operation == "baseline_prepare":
            require_binding(
                call["training_rows"] == len(group["partitions"]["train"]),
                "Baseline training cutoff differs",
                "training_cutoff",
            )
        elif operation == "baseline_predict":
            role = call.get("split")
            _require(
                role in ("val", "test") and (key, "baseline_prepare", None) in seen,
                "Predict without prepared training cycle",
                reason="ANALYSIS_CALL_ORDER_INVALID",
                variant=None,
                details={"check": "predict_before_prepare"},
            )
            require_binding(
                call["forecast_horizon"] == group["validation_fh" if role == "val" else "test_fh"],
                "Recorded forecast horizon differs",
                "forecast_horizon",
            )
            if role == "test" and not (item["selected"] and (key, "selection", None) in seen):
                raise refusal(
                    ValueError("Test before validation selection"),
                    "TEST_ALREADY_USED",
                    variant="choice",
                    details={"action": "verify_ledger", "test_access": "recorded"},
                )
        elif operation == "selection":
            pair = [r for r in records if (r["entity"], r["feature"]) == key[:2]]
            if not (
                item["selected"] and all((key[:2] + (r["method"],), "baseline_predict", "val") in seen for r in pair)
            ):
                raise refusal(
                    ValueError("Selection before candidate validation"),
                    "SELECTION_CHANGED",
                    variant="restore",
                    details={"check": "ledger_order"},
                )
            if not (call["validation"] == {r["method"]: r["validation"] for r in pair}):
                raise refusal(
                    ValueError("Selection ledger evidence differs"),
                    "SELECTION_CHANGED",
                    variant="restore",
                    details={"check": "ledger_evidence"},
                )
        else:
            raise refusal(
                ValueError("Forecasting call kind differs"),
                "ANALYSIS_CALL_ORDER_INVALID",
                details={"check": "forecast_call_kind"},
            )
    for key, item in by_key.items():
        if diagnostic:
            expected = item["method"] != "profile" and item["status"] == "succeeded"
            _require(
                not expected or (key, "statistical_estimation", None) in seen,
                "Missing statistical call ledger",
                reason="ANALYSIS_ARTIFACT_MISSING",
                variant="restore",
                details={"path": "calls.jsonl", "artifact": "statistical call ledger", "check": "statistical_ledger"},
            )
        else:
            for role, field in (("val", "validation"), ("test", "test")):
                _require(
                    not item.get(field) or (key, "baseline_predict", role) in seen,
                    "Missing forecast call ledger",
                    reason="ANALYSIS_ARTIFACT_MISSING",
                    variant="restore",
                    details={"path": "calls.jsonl", "artifact": "forecast call ledger", "check": "forecast_ledger"},
                )


def _optional_text(value):
    return value is None or isinstance(value, str)


def _texts(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _rate(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _profile_facts(value):
    return isinstance(value, dict) and (
        count(value.get("observations"))
        and count(value.get("missing_cells"))
        and _rate(value.get("missing_rate"))
        and isinstance(value.get("all_missing"), bool)
        and isinstance(value.get("constant"), bool)
    )


def _score(value, test=False):
    mae = value.get("mae") if isinstance(value, dict) else None
    return (
        isinstance(value, dict)
        and count(value.get("scored_positions"))
        and count(value.get("excluded_positions"))
        and ((mae is None and test) or (type(mae) in (int, float) and np.isfinite(mae) and mae >= 0))
        and (
            not test
            or (
                isinstance(value.get("evaluated"), bool)
                and value["evaluated"] is (value["scored_positions"] > 0)
                and (mae is not None) is value["evaluated"]
            )
        )
    )


# The metadata and record fields a reader is given, typed as the analysis writer records them.
METADATA = {
    "schema": text,
    "status": text,
    "kind": text,
    "plan_sha256": text,
    "source_sha256": text,
    "execution_identity": mapping,
    "production_supported": lambda value: value is False,
}
RECORD = {
    "entity": text,
    "feature": text,
    "method": text,
    "backend": text,
    "unit": text,
    "status": text,
    "finite_observations": count,
    "row_indices": sequence,
    "arrays": mapping,
}
OPTIONAL_RECORD = {
    "version": _optional_text,
    "reason": _optional_text,
    "warnings": _texts,
    "figures": _texts,
    "selected": lambda value: isinstance(value, bool),
    "validation": lambda value: value is None or _score(value),  # None: a baseline not selected or not scored
    "test": lambda value: value is None or _score(value, test=True),
}


def verify_analysis(bundle, observed=None):
    """Check saved evidence without invoking statistical/forecasting estimators.

    OBSERVED, a dict when given, receives the digest of the manifest this verification accepted
    (``observed["complete.json"]``), so a caller reading the bundle again can bind to it.
    """
    from ai4ts.data_protocols.profiling.analysis_source import plan_readings, read_analysis_source

    root = Path(bundle).absolute()
    _require(
        root.is_dir() and not root.is_symlink(),
        "Analysis bundle must be a real directory",
        reason="ANALYSIS_FILE_UNSAFE",
        variant="restore",
        details={"path": ".", "check": "bundle_directory"},
    )
    complete = read_json(_safe_file(root, "complete.json"))
    manifest_sha256 = sha(_safe_file(root, "complete.json"))
    require_record({"manifest": complete}, {"manifest": mapping}, path="complete.json")
    _require(
        complete.get("schema") == SCHEMA and complete.get("status") in ("success", "partial"),
        "Unsupported or incomplete analysis",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "schema", "check": "schema_status"},
    )
    require_record(complete, {"files": mapping}, path="complete.json")
    files = complete["files"]
    _resource_bound(len(files), 256, "analysis_manifest_files", "files", "File manifest exceeds bounds")
    _require(
        {"analysis.json", "plan.json", "results.json", "source.csv", "arrays.npz", "calls.jsonl", "report.md"}.issubset(
            files
        ),
        "Required analysis files are not bound by the manifest",
        reason="ANALYSIS_ARTIFACT_MISSING",
        variant="restore",
        details={"path": "complete.json", "artifact": "manifest inventory", "check": "manifest_inventory"},
    )
    for relative, facts in files.items():
        entry = f"complete.json files[{relative}]"
        require_record({"entry": facts}, {"entry": mapping}, path=entry)
        require_record(facts, {"sha256": text, "bytes": count}, path=entry)
        path = _safe_file(root, relative)
        if not (path.stat().st_size == facts["bytes"] and sha(path) == facts["sha256"]):
            raise refusal(
                ValueError("Analysis file integrity differs: " + relative),
                "ARTIFACT_DIGEST_MISMATCH",
                variant="recover",
                details={"check": "analysis_artifact"},
                message="An analysis artifact differs from its manifest.",
            )
    meta, plan, result = [read_json(_safe_file(root, name)) for name in ("analysis.json", "plan.json", "results.json")]
    require_record({"metadata": meta}, {"metadata": mapping}, path="analysis.json")
    require_record(meta, METADATA, path="analysis.json")
    figures = lambda value: isinstance(value, list) and all(isinstance(f, dict) and text(f.get("path")) for f in value)  # noqa: E731
    require_record({"results": result}, {"results": mapping}, path="results.json")
    require_record(result, {"records": sequence, "figures": figures}, path="results.json")
    require_binding(
        meta["schema"] == SCHEMA and meta["status"] == complete["status"], "Analysis outcome differs", "outcome"
    )
    planned = _validate(plan, _safe_file(root, "source.csv"), verify=True)
    require_binding(meta["kind"] == plan["request"]["kind"], "Analysis kind differs", "kind")
    identity = verified_result_identity(meta, planned, ANALYSIS_RESULT_VERSIONS[meta["kind"]][0], planned)
    packages = identity["producer"].get("packages")
    _require(
        isinstance(packages, dict),
        "Missing analysis backend provenance",
        reason="ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"field": "producer.packages", "check": "backend_provenance"},
    )
    require_binding(
        meta["source_sha256"] == plan["source"]["sha256"]
        and meta["plan_sha256"] == plan["sha256"]
        and meta["execution_identity"] == plan["request"]["execution_identity"],
        "Analysis binding differs",
        "identity",
    )
    source, _, _ = read_analysis_source(root / "source.csv", plan["roles"], readings=plan_readings(plan))
    arrays = _numeric_archive(_safe_file(root, "arrays.npz"))
    records = result["records"]
    if not isinstance(records, list):
        raise refusal(
            ValueError("Result count exceeds bounds"),
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "records", "check": "type", "path": "results.json"},
        )
    _resource_bound(len(records), 64, "analysis_result_records", "records", "Result count exceeds bounds")
    units = (plan["feature_semantics"] or {}).get("units", {})
    diagnostic = plan["request"]["kind"] == "diagnostics"
    methods = (
        ["profile", *(plan["request"]["methods"] or [])]
        if diagnostic
        else (plan["request"]["candidates"] or ["last-value", "seasonal-naive"])
    )
    features = plan["roles"]["feature_cols"] if diagnostic else plan["request"]["targets"]
    expected_keys = {(g["entity"], f, m) for g in plan["groups"] for f in features for m in methods}
    for index, item in enumerate(records):  # typed before their keys are compared
        require_record({"record": item}, {"record": mapping}, path=f"results.json records[{index}]")
        require_record(item, RECORD, path=f"results.json records[{index}]")
    require_binding(
        len(records) == len(expected_keys)
        and {(r["entity"], r["feature"], r["method"]) for r in records} == expected_keys,
        "Method, entity or feature coverage differs",
        "coverage",
    )
    for index, item in enumerate(records):
        require_record(item, RECORD, path=f"results.json records[{index}]")
        require_record(
            item,
            {key: check for key, check in OPTIONAL_RECORD.items() if key in item},
            path=f"results.json records[{index}]",
        )
        if item["method"] == "profile" and item["status"] == "succeeded":
            require_record(item, {"result": _profile_facts}, path=f"results.json records[{index}]")
        group = next(g for g in plan["groups"] if g["entity"] == item["entity"])
        rows = group["time"]["rows"] if diagnostic else group["partitions"]["train"]
        values = source.loc[rows, item["feature"]].to_numpy(dtype=float)
        require_binding(
            item["row_indices"] == rows
            and item["unit"] == units.get(item["feature"], "unknown")
            and item["finite_observations"] == int(np.isfinite(values).sum()),
            "Record source, unit or denominator differs",
            "source_unit_denominator",
        )
        require_typed(item["row_indices"], rows, "row_indices", "results.json")
        require_binding(
            item["method"] in CATALOG and item["backend"] == CATALOG[item["method"]][0],
            "Backend attribution differs",
            "backend_attribution",
        )
        package = packages.get(item["backend"])
        if package is not None:
            require_binding(
                item.get("version") == package["version"], "Backend version attribution differs", "backend_version"
            )
        _require(
            item["status"] in ("succeeded", "skipped", "unsupported", "unavailable", "failed"),
            "Unknown method state",
            reason="ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"field": "status", "check": "method_state"},
        )
        if diagnostic:
            condition = next(
                (
                    r
                    for r in plan["applicability"]
                    if (r["entity"], r["feature"], r["method"]) == (item["entity"], item["feature"], item["method"])
                ),
                None,
            )
            if condition:
                allowed = (
                    ("succeeded", "failed", "unavailable") if condition["status"] == "ready" else (condition["status"],)
                )
                require_binding(item["status"] in allowed, "Diagnostic applicability differs", "applicability")
        _require(
            all(key in arrays for key in item["arrays"].values()),
            "Missing numeric evidence",
            reason="ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": "arrays.npz", "artifact": "numeric evidence", "check": "numeric_evidence"},
        )
        expected_figures = 1 if item["status"] == "succeeded" and item["method"] not in ("adf", "kpss") else 0
        _require(
            len(item.get("figures", [])) == expected_figures,
            "Required figure evidence is missing",
            reason="ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": "results.json", "artifact": "figure evidence", "check": "figure_evidence"},
        )
        if diagnostic and item["status"] == "succeeded":
            _diagnostic(item, values, group["time"], plan, arrays)
    if not diagnostic:
        _baselines(records, source, plan, arrays)
    calls = _safe_file(root, "calls.jsonl", 1024 * 1024).read_text(encoding="utf-8").splitlines()
    ledger = [json.loads(line) for line in calls]
    _require(
        len(ledger) <= 128
        and all(
            i["operation"] in {"statistical_estimation", "baseline_prepare", "baseline_predict", "selection"}
            for i in ledger
        ),
        "Unexpected analysis computation ledger",
        reason="ANALYSIS_CALL_ORDER_INVALID",
        variant=None,
        details={"check": "computation_ledger"},
    )
    counts = {
        name: sum(i["operation"] == name for i in ledger)
        for name in ("statistical_estimation", "baseline_prepare", "baseline_predict")
    }
    _resource_bound(
        counts["baseline_prepare"],
        plan["budget"]["baseline_prepare"],
        "baseline_prepare_calls",
        "calls",
        "Baseline call budget exceeded",
    )
    _resource_bound(
        counts["baseline_predict"],
        plan["budget"]["baseline_predict"],
        "baseline_predict_calls",
        "calls",
        "Baseline call budget exceeded",
    )
    if diagnostic:
        _require(
            counts["baseline_prepare"] == counts["baseline_predict"] == 0,
            "Diagnostics ran forecasting",
            reason="ANALYSIS_CALL_ORDER_INVALID",
            variant=None,
            details={"check": "diagnostic_forecasting"},
        )
    _ledger(ledger, records, plan)
    for figure in result["figures"]:
        _require(
            figure["path"] in files,
            "Figure is not bound by the manifest",
            reason="ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": "complete.json", "artifact": "figure manifest entry", "check": "figure_manifest"},
        )
        path = _safe_file(root, figure["path"], 8 * 1024 * 1024)
        require_binding(
            path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and all(k in arrays for k in figure["arrays"]),
            "Invalid figure evidence binding",
            "figure_binding",
        )
        matching = [
            r
            for r in records
            if (r["entity"], r["feature"], r["method"]) == (figure["entity"], figure["feature"], figure["method"])
        ]
        require_binding(
            len(matching) == 1
            and figure["source_rows"] == matching[0]["row_indices"]
            and figure["path"] in matching[0].get("figures", []),
            "Figure source mapping differs",
            "figure_source_mapping",
        )
    paths = [figure["path"] for figure in result["figures"]]
    require_binding(
        len(paths) == len(set(paths)) and set(paths) == {p for r in records for p in r.get("figures", [])},
        "Figure coverage differs",
        "figure_coverage",
    )
    expected_status = "success" if all(i["status"] == "succeeded" for i in records) else "partial"
    require_binding(meta["status"] == expected_status, "Overall method outcome differs", "method_outcome")
    if observed is not None:
        observed["complete.json"] = manifest_sha256
    return (
        meta,
        plan,
        result,
        dict(
            status="passed",
            verification_scope="integrity_and_source_semantics",
            closed_form_baseline_verified=not diagnostic,
            statistical_recomputation=False,
            recorded_calls=counts,
            **identity,
        ),
    )


def inspect_analysis(bundle, view="summary", feature=None, entity=None, method=None, output_dir=None, observed=None):
    """Read verified saved facts without rerunning any statistical backend.

    Parameters
    ----------
    bundle : str or Path
        Complete compatible analysis directory.
    view : str
        summary, feature, entity, or method.
    feature, entity, method : str or None
        Exact selector for the chosen view.
    output_dir : str or Path or None
        Optional new directory for a local view export.
    observed : dict or None
        Receives the digest of the verified manifest, as in ``verify_analysis``.

    Returns
    -------
    dict
        Recorded facts, links and the explicitly limited verification scope.
    """
    _require(
        view in ("summary", "feature", "entity", "method"),
        "Unsupported analysis view",
        reason="ANALYSIS_VIEW_INVALID",
        variant="selector",
        details={"view": view} if isinstance(view, str) else {},
    )
    selector = {"feature": feature, "entity": entity, "method": method}
    if view != "summary":
        _require(
            isinstance(selector[view], str) and bool(selector[view]),
            "An exact view selector is required",
            reason="ANALYSIS_VIEW_INVALID",
            variant="selector",
            details={"view": view},
        )
    root = Path(bundle).absolute()
    meta, _plan, result, verified = verify_analysis(root, observed)
    identity = {key: verified.pop(key) for key in ("semantic_version", "producer", "notices") if key in verified}
    records = [i for i in result["records"] if view == "summary" or i[view] == selector[view]]
    facts = dict(
        status="success",
        result_status=meta["status"],
        analysis=str(root),
        kind=meta["kind"],
        view=view,
        matched=bool(records),
        verification=verified,
        report=str(root / "report.md"),
        records=[{k: v for k, v in i.items() if k not in ("row_indices", "arrays")} for i in records],
        figures=[str(root / p) for i in records for p in i.get("figures", [])],
        production_supported=False,
        **identity,
    )
    if not records:
        facts["missing"] = "No saved evidence matches this selector; a new calculation needs a new plan"
    if output_dir is not None:
        output = Path(output_dir).absolute()
        if not (root.resolve() not in output.resolve().parents and not output.exists() and not output.is_symlink()):
            raise refusal(
                ValueError("Choose a new view directory outside the original analysis"),
                "OUTPUT_OCCUPIED",
                variant="rerun",
                details={"output_kind": "analysis_view"},
                message="The requested view destination is occupied or inside the saved analysis.",
            )
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "view.json", facts)
        (output / "view.md").write_text(
            f"# Saved analysis view\n\n[Original report]({root / 'report.md'})\n\n"
            "Verification: integrity/source semantics; no statistical recomputation.\n",
            encoding="utf-8",
        )
        write_json(output / "ready.json", {"status": "ready", "source_analysis": str(root), "view": view})
        facts["export"] = str(output)
    return facts
