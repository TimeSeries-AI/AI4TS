"""Reader refusal witnesses for CSV and array producers."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
import io
import os

import numpy as np
import pandas as pd
import pytest

from ai4ts.data_protocols.contracts.csv_records import csv_header, csv_records
from ai4ts.data_protocols.contracts.schemas import ProcessingConfig
from ai4ts.data_protocols.contracts.validation import (
    ValidationError,
    validate_csv_file,
    validate_dataframe,
    validate_numpy_array,
    validate_processing_config,
)
from ai4ts.tsa_cli_core import from_error
from tests.test_round7b_fingerprints import _cli
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


def _validation(call, reason, variant, details):
    with pytest.raises(ValidationError) as caught:
        call()
    for origin in ("ai4ts-cli", "pypots-cli"):
        assert_produced(
            from_error(caught.value, origin),
            REGISTRY,
            reason,
            variant,
            details=details,
            wrapped=origin != "ai4ts-cli",
        )


@pytest.mark.parametrize(
    "array,features,ids,reason,details",
    [
        (np.zeros(3), None, None, "ARRAY_SHAPE_INVALID", {"shape": [3], "shape_total": 1}),
        (np.zeros((0, 2)), None, None, "ARRAY_SHAPE_INVALID", {"shape": [0, 2], "shape_total": 2, "expected_rank": 2}),
        (
            np.zeros((2, 0, 3)),
            None,
            None,
            "ARRAY_SHAPE_INVALID",
            {"shape": [2, 0, 3], "shape_total": 3, "expected_rank": 3},
        ),
        (np.zeros((4, 2)), ["x"], None, "ARRAY_LABEL_COUNT_MISMATCH", {"axis": "features", "expected": 2, "actual": 1}),
        (
            np.zeros((3, 4, 2)),
            ["x"],
            None,
            "ARRAY_LABEL_COUNT_MISMATCH",
            {"axis": "features", "expected": 2, "actual": 1},
        ),
        (
            np.zeros((3, 4, 2)),
            None,
            ["x"],
            "ARRAY_LABEL_COUNT_MISMATCH",
            {"axis": "samples", "expected": 3, "actual": 1},
        ),
    ],
)
def test_array_reader(array, features, ids, reason, details):
    _validation(lambda: validate_numpy_array(array, features, ids), reason, "rerun", details)


def test_dtype_reader():
    array = np.array([["a"]])
    _validation(
        lambda: validate_numpy_array(array),
        "ARRAY_VALUES_INVALID",
        "recover",
        {"check": "dtype", "dtype": str(array.dtype)},
    )


def test_csv_header_width():
    with pytest.raises(ValueError) as caught:
        csv_header(csv.reader(io.StringIO("x,x\n")))
    assert_produced(
        from_error(caught.value, "ai4ts-cli"), REGISTRY, "CSV_UNREADABLE", "repair_csv", details={"check": "header"}
    )
    with pytest.raises(ValueError) as caught:
        list(csv_records(csv.reader(io.StringIO("1,2,3\n")), 2))
    assert_produced(
        from_error(caught.value, "ai4ts-cli"),
        REGISTRY,
        "CSV_UNREADABLE",
        "repair_csv",
        details={"check": "row_width", "expected": 2, "actual": 3},
    )


def test_csv_input_cli(tmp_path):
    source = tmp_path / "empty.csv"
    source.write_text("x,y\n")
    _cli(["data", "inspect", source], "CSV_ROWS_MISSING", "rerun", 1, {"row_count": 0})
    wrong = tmp_path / "source.txt"
    wrong.write_text("x,y\n1,2\n")
    _validation(
        lambda: validate_csv_file(wrong),
        "SOURCE_FORMAT_UNSUPPORTED",
        "rerun",
        {"format": ".txt", "expected_format": ".csv"},
    )
    _validation(lambda: validate_dataframe(pd.DataFrame({"x": []})), "CSV_ROWS_MISSING", "rerun", {"row_count": 0})
    _validation(
        lambda: validate_dataframe(pd.DataFrame({"x": ["a", "b"]})),
        "SOURCE_COLUMNS_MISSING",
        "select_columns",
        {"check": "no_numeric_feature"},
    )


def test_convert_reader_cli(tmp_path):
    source = tmp_path / "array.npz"
    np.savez(source, x=np.zeros((2, 2)))
    _cli(
        ["data", "convert", source, "--key", "absent"],
        "ARRAY_KEY_MISSING",
        "rerun",
        1,
        {"key": "absent", "candidates": ["x"], "candidates_total": 1},
    )
    source = tmp_path / "source.csv"
    source.write_text("SAMPLE_ID,x\n1,2\n2,3\n")
    _cli(
        ["data", "convert", source, "--mode", "table"],
        "TABLE_ROLE_COLUMNS_UNSUPPORTED",
        "layout",
        1,
        {"columns": ["SAMPLE_ID"], "columns_total": 1},
    )
    source.write_text("x\na\nb\n")
    _cli(["data", "convert", source, "--mode", "table"], "ARRAY_VALUES_INVALID", "recover", 1)
    source.write_text("x\n" + "".join(f"{-999 if i % 4 == 0 else i / 2}\n" for i in range(24)))
    _cli(["data", "convert", source], "ARRAY_VALUES_INVALID", "reading_open", 1, {"check": "reading", "column": "x"})
    assert not source.with_suffix(".npy").exists()


def test_context_declaration():
    # model_construct exercises the existing Python guard independently of
    # pydantic's earlier validation, without changing what the guard refuses.
    config = ProcessingConfig.model_construct(ts_context_len=1)
    _validation(
        lambda: validate_processing_config(config, validate_dataframe(pd.DataFrame({"x": [1, 2]}))),
        "CONTEXT_LENGTH_INVALID",
        "rerun",
        {"field": "ts_context_len", "actual": 1, "minimum": 2},
    )


def test_csv_parse_and_access_failures(tmp_path, monkeypatch):
    import errno
    import json

    from click.testing import CliRunner

    from ai4ts.cli import cli

    source = tmp_path / "source.csv"
    source.write_text('x,y\n"1,2\n')
    _cli(
        ["data", "inspect", source],
        "CSV_UNREADABLE",
        "repair_csv",
        1,
        {"check": "row_width", "expected": 2, "actual": 1},
    )
    # A dangling quote in the last field passes the width scan but the actual parser must still reject it.
    source.write_text('x,y\n1,"2\n')
    _cli(["data", "inspect", source], "CSV_UNREADABLE", "repair_csv", 1, {"check": "parse"})
    _validation(lambda: validate_csv_file(source), "CSV_UNREADABLE", "repair_csv", {"check": "parse"})
    source.write_text("x,y\n1,2\n")
    before = source.read_bytes()
    real = pd.read_csv

    def inaccessible_after_click(*args, **kwargs):
        source.chmod(0)
        try:
            return real(*args, **kwargs)
        finally:
            source.chmod(0o600)

    # Probe the actual filesystem, not just a fabricated exception.
    if os.name == "nt":
        pytest.skip("Windows permission bits cannot make a file unreadable")
    source.chmod(0)
    try:
        with pytest.raises(PermissionError):
            source.read_bytes()
    finally:
        source.chmod(0o600)
    monkeypatch.setattr(pd, "read_csv", inaccessible_after_click)
    _validation(
        lambda: validate_csv_file(source),
        "FILE_INACCESSIBLE",
        "restore_access",
        {"path": source.name, "error": errno.errorcode[errno.EACCES]},
    )
    args = ["data", "inspect", str(source)]
    human = CliRunner().invoke(cli, args)
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert human.exit_code == machine.exit_code == 1
    assert "restore read access" in human.output
    assert_produced(
        json.loads(machine.stdout),
        REGISTRY,
        "FILE_INACCESSIBLE",
        "restore_access",
        details={"path": source.name, "error": "EACCES"},
    )
    assert source.read_bytes() == before


def test_role_column_preview_respects_byte_bound(tmp_path):
    source = tmp_path / "source.csv"
    columns = [f"CLAF_TARGET_{i}_" + "測" * 100 for i in range(20)]
    source.write_text(",".join(columns) + "\n" + ",".join("1" for _ in columns) + "\n", encoding="utf-8")
    _cli(
        ["data", "convert", source, "--mode", "table"],
        "TABLE_ROLE_COLUMNS_UNSUPPORTED",
        "layout",
        1,
        {"columns": columns[:5], "columns_total": len(columns)},
    )


def test_oversized_role_column_is_omitted_not_cut(tmp_path):
    source = tmp_path / "source.csv"
    column = "CLAF_TARGET_" + "x" * 140
    source.write_text(f"{column}\n1\n")
    _cli(
        ["data", "convert", source, "--mode", "table"],
        "TABLE_ROLE_COLUMNS_UNSUPPORTED",
        "layout",
        1,
        {"columns_total": 1},
    )


@pytest.mark.parametrize("row", [b'1,"2\n', b"1,\xff\n"])
@pytest.mark.parametrize("args", [["data", "inspect"], ["data", "profile", "--input"]])
def test_inspection_parser_diagnostics(tmp_path, row, args):
    source = tmp_path / "input.csv"
    source.write_bytes(b"x,y\n" + row)
    _cli([*args, source], "CSV_UNREADABLE", "repair_csv", 1, {"check": "parse"})


@pytest.mark.parametrize("content", [b"time,\xe9\n2025-01-01,1\n", b"time,x\n2025-01-01,\xe9\n"], ids=["header", "row"])
def test_composition_refuses_text_that_is_not_utf8(tmp_path, content):
    source = tmp_path / "input.csv"
    source.write_bytes(content)
    args = ["data", "compose", "--input", source, "--output", tmp_path / "out", "--timestamp-column", "time"]
    _cli([*args, "--timezone", "UTC"], "CSV_UNREADABLE", "repair_csv", 1, {"check": "parse"})


def test_changed_input_outranks_a_parser_failure(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    from ai4ts.cli import cli

    source = tmp_path / "input.csv"
    source.write_bytes(b"x,y\n1,2\n")

    def change(*_args, **_kwargs):
        source.write_bytes(b'x,y\n"1,2\n')
        raise pd.errors.ParserError("unmatched quote")

    monkeypatch.setattr(pd, "read_csv", change)
    result = CliRunner().invoke(cli, ["data", "inspect", str(source), "--json"])
    assert result.exit_code == 1
    diagnostic = json.loads(result.stdout)["diagnostics"][0]
    assert diagnostic["reason"] == "SOURCE_CHANGED"
