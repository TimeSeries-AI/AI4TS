"""Witness reader semantics with actual input, not reconstructed diagnostics."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from ai4ts.data_protocols.metadata.feature_semantics import prepare_feature_semantics, resolve_covariates
from ai4ts.data_protocols.preparation.composition import compose_sources
from ai4ts.data_protocols.preparation.covariates import validate_future_covariates
from ai4ts.data_protocols.preparation.source_data import read_source
from ai4ts.data_protocols.preparation.values import apply, validate
from ai4ts.data_protocols.profiling.dataset import analyze_dataset
from ai4ts.data_protocols.tabular.reshape import create_reshape_plan
from ai4ts.data_protocols.temporal.sources import declaration
from tests.test_round7b_fingerprints import _cli, _library
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


def test_source_and_declarations(tmp_path):
    from ai4ts.data_protocols.contracts.validation import ValidationError, validate_csv_file
    from ai4ts.tsa_cli_core import from_error

    with pytest.raises(ValidationError) as caught:
        validate_csv_file(tmp_path / "missing.csv")
    assert_produced(from_error(caught.value, "ai4ts-cli"), REGISTRY, "SOURCE_FILE_MISSING", "matching")
    _library(analyze_dataset, "SOURCE_SELECTION_INVALID", "correct")
    _cli(["data", "profile"], "COMPOSITION_OPTIONS_INVALID", "source_selection", 2)
    _library(lambda: declaration([]), "DECLARATION_INVALID", "recover")
    _library(lambda: prepare_feature_semantics([], ["x"], "a" * 64), "UNIT_DECLARATION_INVALID", "recover")
    _library(
        lambda: resolve_covariates({"z": {"role": "not-a-role", "kind": "numeric"}}, ["x", "z"], ["x"]),
        "COVARIATE_DECLARATION_INVALID",
        "recover",
    )
    _library(lambda: validate({"bogus": 1}), "VALUE_READING_INVALID", "recover")
    _library(lambda: apply("not-a-number", {"decimal": "."}), "MEASUREMENT_UNREADABLE", "recover")


@pytest.mark.parametrize(
    "case,reason,variant",
    [
        ("columns", "COLUMN_ROLES_INVALID", "rerun"),
        ("frequency", "FREQUENCY_INVALID", "rerun"),
        ("no_intervals", "FREQUENCY_REQUIRED", "rerun"),
        ("cadence", "CLOCK_CADENCE_MISMATCH", "choice"),
        ("future_missing", "FUTURE_COVARIATES_MISSING", "rerun"),
        ("future_wrong", "FUTURE_TABLE_MISMATCH", "replace_table"),
        ("static", "STATIC_COVARIATE_CHANGED", "choice"),
        ("duplicate", "SOURCE_TIMESTAMP_MISMATCH", "choice"),
        ("missing_entity", "ENTITY_VALUE_MISSING", "recover"),
    ],
)
def test_forecast_reader_semantics(case, reason, variant):
    history = pd.DataFrame(
        {
            "id": ["a"] * 4,
            "clock": pd.date_range("2025-01-01", periods=4, freq="h"),
            "x": [1, 2, 3, 4],
            "z": [1, 2, 3, 4],
        }
    )
    kwargs = {
        "sample_id_col": "id",
        "timestamp_col": "clock",
        "feature_columns": ["x", "z"],
        "target_features": ["x"],
        "n_pred_steps": 2,
    }
    future = None
    if case == "columns":
        kwargs["feature_columns"] = ["x", "clock"]
    elif case == "frequency":
        kwargs["frequency"] = "not-a-frequency"
    elif case == "no_intervals":
        history = history.iloc[:1]
    elif case == "cadence":
        kwargs["frequency"] = "2h"
    elif case in ("future_missing", "future_wrong", "static"):
        kwargs["covariates"] = {
            "z": {
                "role": "static" if case == "static" else "known",
                "kind": "numeric",
                "evidence": {"origin": "user-confirmed", "reference": "Confirmed values"},
            }
        }
        if case == "future_wrong":
            future = pd.DataFrame(
                {"id": ["b", "b"], "clock": pd.date_range("2025-01-01T04:00", periods=2, freq="h"), "z": [1, 2]}
            )
    elif case == "duplicate":
        history.loc[1, "clock"] = history.loc[0, "clock"]
    elif case == "missing_entity":
        history.loc[0, "id"] = ""
    _library(lambda: validate_future_covariates(history, future, **kwargs), reason, variant)


HOURS = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
MONTHS = pd.date_range("2020-01-01", periods=24, freq="MS", tz="UTC")
UNEVEN = HOURS + pd.to_timedelta([i * 7 % 40 for i in range(48)], "min")


@pytest.mark.parametrize(
    "series,check,found",
    [
        ([HOURS, HOURS.delete([5, 6, 20])], "absent_rows", {"common_step": "1h", "absent_rows": 3}),
        # Two series with steps of their own share the shorter one.
        ([HOURS, HOURS[::2]], "absent_rows", {"common_step": "1h", "absent_rows": 23}),
        ([pd.bdate_range("2025-01-01", periods=20, tz="UTC")], "absent_rows", {"common_step": "24h", "absent_rows": 8}),
        ([HOURS, UNEVEN], "uneven", {}),
        ([HOURS, pd.date_range("2025-01-01", periods=9, freq="90min", tz="UTC")], "uneven", {}),
        # A step below a second cannot be declared, so its rows can only be combined.
        ([pd.date_range("2025-01-01", periods=48, freq="100ms", tz="UTC").delete(5)], "uneven", {}),
        ([MONTHS, MONTHS[3:]], "calendar", {}),
        ([MONTHS.delete(5)], "calendar", {}),
        ([MONTHS + pd.Timedelta("14D")], "calendar", {}),
        ([MONTHS, MONTHS[::3]], "calendar", {}),
        ([pd.date_range("2020-01-01", periods=24, freq="MS", tz="Europe/Berlin")], "calendar", {}),
        ([pd.date_range("2020-01-31", periods=24, freq="ME", tz="Australia/Sydney")], "calendar", {}),
        ([pd.date_range("2024-02-29", periods=6, freq="ME", tz="Pacific/Auckland")], "calendar", {}),
        ([MONTHS + pd.to_timedelta([i * 5 % 9 for i in range(24)], "D")], "uneven", {}),
        # Local midnights are 23 or 25 hours apart where the clocks change; readings an hour off now and then are uneven.
        ([pd.date_range("2025-01-01", periods=400, tz="America/New_York")], "clock_change", {}),
        ([pd.DatetimeIndex([f"2025-01-{day:02}T{8 + day % 3 // 2:02}Z" for day in range(1, 31)])], "uneven", {}),
    ],
)
def test_an_irregular_source_says_what_is_irregular(tmp_path, series, check, found):
    rows = [(f"s{i}", time.isoformat(), n) for i, times in enumerate(series) for n, time in enumerate(times)]
    source = tmp_path / "clock.csv"
    pd.DataFrame(rows, columns=["id", "clock", "x"]).to_csv(source, index=False)
    roles = {"sample_id_col": "id", "timestamp_col": "clock", "feature_cols": ["x"]}
    found = {"check": check, "column": "clock", **found}
    _library(lambda: read_source(source, "forecasting", roles, False), "CLOCK_CADENCE_MISMATCH", check, found)
    if check == "absent_rows":
        # The step that the refusal names makes the clock regular.
        step = found["common_step"]
        compose_sources(
            [source],
            timestamp_column="clock",
            sample_id="id",
            output_timestamp="clock",
            frequency=step,
            output=tmp_path / "on",
        )
        read_source(tmp_path / "on" / "data.csv", "forecasting", roles, False)


def test_composition_reader_semantics(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("clock,x\n2025-01-01T00:00:00Z,1\n")
    b.write_text("clock,y\n2025-01-01T01:00:00Z,2\n")
    opts = {"timestamp_column": "clock", "timezone": "UTC", "single_series": True}
    _library(
        lambda: compose_sources([a, b], output=tmp_path / "headers", **opts), "COMPOSITION_HEADERS_MISMATCH", "rename"
    )
    _library(
        lambda: compose_sources([a], output=tmp_path / "role", output_timestamp="x", **opts),
        "OUTPUT_ROLE_OCCUPIED",
        "naming",
    )
    link = tmp_path / "link.csv"
    link.symlink_to(a)
    _library(lambda: compose_sources([link], output=tmp_path / "link", **opts), "SOURCE_PATH_UNSAFE", "rerun")
    a.write_text("clock,x\nnot-a-clock,1\n")
    _cli(
        [
            "data",
            "compose",
            "--input",
            a,
            "--output",
            tmp_path / "clock",
            "--timestamp-column",
            "clock",
            "--timezone",
            "UTC",
            "--single-series",
        ],
        "TIMESTAMP_UNREADABLE",
        "repair_clock",
        1,
    )
    a.write_text("clock,x\n2025-03-09 02:30:00,1\n")
    _cli(
        [
            "data",
            "compose",
            "--input",
            a,
            "--output",
            tmp_path / "gap",
            "--timestamp-column",
            "clock",
            "--timezone",
            "America/New_York",
            "--single-series",
        ],
        "LOCAL_TIME_INVALID",
        "skipped_hour",
        1,
    )


def test_reshape_reader_semantics(tmp_path):
    path = tmp_path / "long.csv"
    roles = {
        "sample_id_col": "id",
        "timestamp_col": "clock",
        "variable_col": "variable",
        "value_col": "value",
        "unit_col": "unit",
    }
    header = "id,clock,variable,value,unit\n"
    path.write_text(header + "a,2025-01-01T00:00:00Z,x,1,m\na,2025-01-01T01:00:00Z,x,2,cm\n")
    plan = create_reshape_plan(path, roles=roles, variables=["x"])
    assert plan["status"] == "blocked", plan
    assert_produced(plan, REGISTRY, "UNIT_MISMATCH", "choice")
    path.write_text(header + "a,2025-01-01T00:00:00Z,,1,m\n")
    plan = create_reshape_plan(path, roles=roles, variables=["x"])
    assert plan["status"] == "blocked", plan
    assert_produced(plan, REGISTRY, "VARIABLE_NAME_MISSING", "recover")


def test_bound_result_path_distinction(tmp_path):
    from ai4ts.data_protocols.tabular.reshape_results import reshape_context
    from ai4ts.data_protocols.temporal.results import temporal_context

    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2025-01-01T00:00:00Z,1\n")
    root = tmp_path / "result"
    root.mkdir()
    for context, field in ((temporal_context, "temporal"), (reshape_context, "reshape")):
        _library(lambda context=context: context(root, source), "SOURCE_PATH_UNSAFE", "rerun")
        # The supplied identity is the explicit bound reference form. The
        # result is absent, so no reader/verification is invoked.
        ref = {"path": str(root), "result_sha256": "a" * 64, "derived_sha256": "b" * 64}
        _library(
            lambda context=context, ref=ref: context(ref, source),
            "RESULT_BINDING_MISMATCH",
            "bound",
            {"field": field, "check": "file_kind"},
        )


def test_detail_previews_are_bounded():
    history = pd.DataFrame({"clock": ["2025-01-01T00:00:00Z"], "x": [1]})
    columns = ["x", *(f"{i}-" + "𐍈" * 128 for i in range(50))]
    _library(
        lambda: validate_future_covariates(
            history, None, timestamp_col="clock", feature_columns=columns, target_features=["x"], n_pred_steps=1
        ),
        "SOURCE_COLUMNS_MISSING",
        "select_columns",
    )


def test_reader_producing_coverage():
    from tests.test_tsa_cli_reasons import assert_producing_coverage

    # The cases are witnessed by the tests named here and in the first reader
    # batch. The shared test helper rejects an uncovered registry variant.
    cases = {
        # test_csv_input_cli / test_csv_header_width / test_csv_parse_and_access_failures
        ("CSV_UNREADABLE", "repair_csv"),
        # test_spreadsheet_sources.py
        ("CSV_UNREADABLE", "spreadsheet"),
        ("CSV_UNREADABLE", "separator"),
        ("COLUMN_ROLES_INVALID", "absent"),
        ("TIMESTAMP_UNREADABLE", "not_times"),
        ("CSV_ROWS_MISSING", "rerun"),
        ("SOURCE_COLUMNS_MISSING", "select_columns"),
        ("SOURCE_FORMAT_UNSUPPORTED", "rerun"),
        ("FILE_INACCESSIBLE", "restore_access"),
        # test_array_reader / test_dtype_reader / test_convert_reader_cli / test_context_declaration
        ("ARRAY_LABEL_COUNT_MISMATCH", "rerun"),
        ("ARRAY_SHAPE_INVALID", "rerun"),
        ("ARRAY_VALUES_INVALID", "recover"),
        ("ARRAY_VALUES_INVALID", "reading_open"),
        ("ARRAY_KEY_MISSING", "rerun"),
        ("TABLE_ROLE_COLUMNS_UNSUPPORTED", "layout"),
        ("CONTEXT_LENGTH_INVALID", "rerun"),
        # test_source_and_declarations
        ("SOURCE_FILE_MISSING", "matching"),
        ("SOURCE_SELECTION_INVALID", "correct"),
        ("COMPOSITION_OPTIONS_INVALID", "source_selection"),
        ("DECLARATION_INVALID", "recover"),
        ("UNIT_DECLARATION_INVALID", "recover"),
        ("COVARIATE_DECLARATION_INVALID", "recover"),
        ("VALUE_READING_INVALID", "recover"),
        ("MEASUREMENT_UNREADABLE", "recover"),
        # test_forecast_reader_semantics
        ("COLUMN_ROLES_INVALID", "rerun"),
        ("FREQUENCY_INVALID", "rerun"),
        ("FREQUENCY_REQUIRED", "rerun"),
        ("CLOCK_CADENCE_MISMATCH", "choice"),
        # test_an_irregular_source_says_what_is_irregular
        ("CLOCK_CADENCE_MISMATCH", "absent_rows"),
        ("CLOCK_CADENCE_MISMATCH", "uneven"),
        ("CLOCK_CADENCE_MISMATCH", "calendar"),
        ("CLOCK_CADENCE_MISMATCH", "clock_change"),
        ("FUTURE_COVARIATES_MISSING", "rerun"),
        ("FUTURE_TABLE_MISMATCH", "replace_table"),
        # test_covariates.py: test_a_future_table_of_other_entities_names_the_difference and _at_other_times_names_the_first
        ("FUTURE_TABLE_MISMATCH", "leave_out"),
        ("CLOCK_CADENCE_MISMATCH", "future_grid"),
        # test_anomaly_evaluation.py::test_a_setting_that_the_mode_cannot_score_states_its_fix
        ("ANOMALY_SETTINGS_INVALID", "quantile"),
        ("ANOMALY_SETTINGS_INVALID", "series"),
        ("ANOMALY_SETTINGS_INVALID", "events"),
        # test_forecast_routing::test_a_live_future_reading_the_history_did_not_record_is_refused
        ("FUTURE_TABLE_MISMATCH", "reading_open"),
        ("STATIC_COVARIATE_CHANGED", "choice"),
        ("SOURCE_TIMESTAMP_MISMATCH", "choice"),
        ("ENTITY_VALUE_MISSING", "recover"),
        # test_reader_conformance.py: test_text_in_numeric_features_is_refused_naming_the_column
        ("ARRAY_VALUES_INVALID", "text_feature"),
        ("ARRAY_VALUES_INVALID", "text_target"),
        # test_duplicate_policy.py: words in a measurement, a text column in a temporal plan
        ("ARRAY_VALUES_INVALID", "words"),
        ("MEASUREMENT_UNREADABLE", "text_column"),
        # test_ingestion_plan_questions.py: rows as time, durations without a clock and covariate options
        ("PLAN_OPTIONS_INVALID", "rows_are_time"),
        ("PLAN_OPTIONS_INVALID", "duration"),
        ("PLAN_OPTIONS_INVALID", "duplicate_covariate"),
        ("PLAN_OPTIONS_INVALID", "covariate"),
        ("PLAN_OPTIONS_INVALID", "covariates"),
        # test_shared_cutoffs.py::test_the_untrained_choice_belongs_to_a_shared_split
        ("PLAN_OPTIONS_INVALID", "untrained_series"),
        # test_temporal_increments.py: test_each_refusal_states_its_fix / test_a_policy_mapping_must_name_each_counter
        ("PLAN_OPTIONS_INVALID", "increments"),
        ("PLAN_OPTIONS_INVALID", "counter_resets_alone"),
        ("PLAN_OPTIONS_INVALID", "increment_column"),
        ("PLAN_OPTIONS_INVALID", "counter_resets"),
        # test_composition_reader_semantics / test_reshape_reader_semantics
        ("COMPOSITION_HEADERS_MISMATCH", "rename"),
        # test_compose_exports.py: a column that one input lacks, rows that do not follow the declared step or order
        ("COMPOSITION_HEADERS_MISMATCH", "separate"),
        ("CLOCK_CADENCE_MISMATCH", "compose_step"),
        ("CLOCK_CADENCE_MISMATCH", "compose_order"),
        ("LOCAL_TIME_INVALID", "repeated_hour_order"),
        ("OUTPUT_ROLE_OCCUPIED", "naming"),
        ("SOURCE_PATH_UNSAFE", "rerun"),
        ("TIMESTAMP_UNREADABLE", "repair_clock"),
        # test_utc_clocks_and_infinity.py::test_a_clock_that_mixes_naive_and_aware_times_is_refused
        ("LOCAL_TIME_INVALID", "resolve_local_time"),
        ("LOCAL_TIME_INVALID", "skipped_hour"),
        # test_merge.py::test_a_merge_source_local_time_refusal_names_its_sources_entry
        ("LOCAL_TIME_INVALID", "source_entry"),
        ("UNIT_MISMATCH", "choice"),
        ("VARIABLE_NAME_MISSING", "recover"),
        # test_round7b_fingerprints.py: test_composition_option_and_library_replay_boundary,
        # test_unit_and_covariate_evidence_contexts
        ("COMPOSITION_OPTIONS_INVALID", "rerun"),
        ("COMPOSITION_DECLARATION_INVALID", "correct"),
        ("TIMEZONE_INVALID", "rerun"),
        ("UNIT_EVIDENCE_MISSING", "choice"),
        ("COVARIATE_EVIDENCE_MISSING", "choice"),
        # test_cli_guidance.py: test_temporal_preparation_suggests_an_executable_plan_command
        ("TIME_GRID_PREPARATION_REQUIRED", "prepare"),
        # test_plan_next_steps.py: test_verified_parent
        ("TIME_GRID_PREPARATION_REQUIRED", "manual"),
        # test_a6_handoff.py and test_agent_ux.py: test_derived_bytes_under_another_name_are_identified_by_manifest
        ("RESULT_INPUT_UNSUPPORTED", "original_source"),
        ("RESULT_INPUT_UNSUPPORTED", "merge_parent"),
        ("RESULT_INPUT_UNSUPPORTED", "prepare_plan"),
        ("RESULT_INPUT_UNSUPPORTED", "temporal_parent"),
        ("RESULT_INPUT_UNSUPPORTED", "result_copy"),
        # test_entity_payloads: attempting to stack two entity selections
        ("RESULT_INPUT_UNSUPPORTED", "full_parent"),
        # test_merge.py: test_invalid_source_readings_are_refused, test_a_source_cell_its_reading_does_not_fit_names_the_source;
        # test_result_readings.py: test_a_merge_parent_keeps_the_readings_its_result_recorded;
        # test_reshape.py: test_an_unreadable_declared_clock_names_its_column_and_the_reshape_fix
        ("DECLARATION_INVALID", "source_entry"),
        ("DECLARATION_INVALID", "parent_reading"),
        # test_anomaly_evaluation.py and test_sample_evaluation.py: test_malformed_manifest_is_refused_with_its_format,
        # test_malformed_source_is_refused_with_its_format, test_a_source_that_is_not_a_manifest_is_refused_with_its_format
        ("DECLARATION_INVALID", "anomaly_source"),
        # test_anomaly_evaluation.py::test_rows_and_features_without_a_value_are_named
        ("DECLARATION_INVALID", "anomaly_values"),
        ("DECLARATION_INVALID", "sample_source"),
        ("VALUE_READING_INVALID", "source_entry"),
        ("MEASUREMENT_UNREADABLE", "source_entry"),
        ("TIMESTAMP_UNREADABLE", "source_entry"),
        ("TIMESTAMP_UNREADABLE", "reshape_plan"),
        # test_utc_clocks_and_infinity.py: test_a_plan_reads_a_naive_clock_only_as_declared_utc,
        # test_a_plan_refuses_an_infinite_feature_and_its_fix_composes_it_again,
        # test_spellings_that_do_not_fit_the_details_are_found_in_the_source,
        # test_a_merge_source_counts_cells_by_their_declared_reading
        ("TIMEZONE_INVALID", "compose_first"),
        ("TIMEZONE_INVALID", "calendar_days"),
        ("ARRAY_VALUES_INVALID", "non_finite"),
        ("ARRAY_VALUES_INVALID", "non_finite_unlisted"),
        ("ARRAY_VALUES_INVALID", "non_finite_source"),
        # test_refusal_recovery
        ("TRAINING_CLASSES_INVALID", "correct"),
        ("CLUSTER_COUNT_INVALID", "correct"),
        ("ANOMALY_RATE_INVALID", "correct"),
        ("ANOMALY_RATE_INVALID", "plan"),
        ("PLAN_OPTIONS_INVALID", "origin"),
    }
    assert_producing_coverage(REGISTRY, cases, ["reader_refusals"])


def test_reader_ast_coverage():
    import json
    from pathlib import Path

    from tests.round7b_reader_coverage import snapshot
    from tests.test_tsa_cli_reasons import PACKAGE, core, coverage_problems

    actual, required = snapshot(PACKAGE, REGISTRY)
    expected = json.loads(Path(__file__).with_name("round7b_reader_sites.json").read_text())
    assert actual == expected
    assert {name for rows in actual.values() for _, _, name, _, _ in rows}.issuperset(
        name for name, entry in REGISTRY["reasons"].items() if "reader_refusals" in entry["groups"]
    )
    for path, raises in required.items():
        assert not coverage_problems(
            (PACKAGE / path).read_text(), set(REGISTRY["reasons"]) | set(core.CORE_REASONS), required_lines=raises
        ), path


def test_reader_type_category_boundaries(tmp_path):
    from ai4ts.cli.temporal import _read_readings
    from ai4ts.data_protocols.preparation.covariates import _parse_offset
    from ai4ts.tsa_cli_core import from_error

    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2025-01-01T00:00:00Z,1\n")
    readings = tmp_path / "readings.json"
    readings.write_text("[]")
    with pytest.raises(TypeError, match="must be a JSON object") as exc:
        _read_readings(readings)
    assert_produced(from_error(exc.value, "ai4ts-cli"), REGISTRY, "VALUE_READING_INVALID", "recover")
    for content in (b"{", b"\xff"):
        readings.write_bytes(content)
        with pytest.raises(ValueError) as exc:
            _read_readings(readings)
        details = {"field": "readings"}
        assert_produced(
            from_error(exc.value, "ai4ts-cli"), REGISTRY, "VALUE_READING_INVALID", "recover", details=details
        )
    readings.write_text("[]")
    _cli(
        [
            "data",
            "compose",
            "--input",
            source,
            "--output",
            tmp_path / "result",
            "--timestamp-column",
            "clock",
            "--timezone",
            "UTC",
            "--single-series",
            "--readings",
            readings,
        ],
        "VALUE_READING_INVALID",
        "recover",
        1,
    )
    # The actual TypeError branch is library-only; Click accepts a string for
    # --frequency. The public validator's caught exception retains INPUT.
    with pytest.raises(TypeError, match="Frequency must be a string") as exc:
        _parse_offset(1)
    assert_produced(from_error(exc.value, "ai4ts-cli"), REGISTRY, "FREQUENCY_INVALID", "rerun")
