"""Regression coverage for table, stored-sample, and archive conversion."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import builtins

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai4ts.cli import cli


def test_a_csv_converts_only_as_a_table(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x,y\n1,10\n,20\n3,30\n")
    runner = CliRunner()
    samples = runner.invoke(cli, ["data", "convert", str(source), "--mode", "samples"])
    assert samples.exit_code == 2 and "pypots-cli data prepare" in samples.stderr
    for option, value in (("--context-len", "4"), ("--scaler", "standard"), ("--missing-value-strategy", "nan_keep")):
        removed = runner.invoke(cli, ["data", "convert", str(source), option, value])
        assert removed.exit_code == 2 and "No such option" in removed.stderr
    assert not source.with_suffix(".npy").exists()
    default = runner.invoke(cli, ["data", "convert", str(source)])
    assert default.exit_code == 0, default.output
    np.testing.assert_array_equal(np.load(source.with_suffix(".npy")), [[1, 10], [np.nan, 20], [3, 30]])


def test_table_round_trip_retains_row_order_column_order_and_nan(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("z,a\n2,90\n1,\n,70\n")
    runner = CliRunner()
    result = runner.invoke(cli, ["data", "convert", str(source), "--mode", "table"])
    assert result.exit_code == 0, result.output
    array_path = source.with_suffix(".npy")
    expected = np.array([[2, 90], [1, np.nan], [np.nan, 70]])
    np.testing.assert_array_equal(np.load(array_path), expected)

    for mode in ([], ["--mode", "table"]):
        output = tmp_path / "restored.csv"
        result = runner.invoke(cli, ["data", "convert", str(array_path), "-o", str(output), *mode])
        assert result.exit_code == 0, result.output
        restored = pd.read_csv(output)
        assert list(restored) == ["feat_0", "feat_1"]
        np.testing.assert_array_equal(restored.to_numpy(), expected)


def test_table_reports_the_written_npy_path(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x,y\n1,2\n3,4\n")
    runner = CliRunner()
    args = ["data", "convert", str(source), "--mode", "table", "-o"]
    explicit = tmp_path / "explicit.npy"
    result = runner.invoke(cli, [*args, str(explicit)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == f"Converted to {explicit}"

    for name in ("data", "data.backup"):
        requested = tmp_path / name
        written = tmp_path / f"{name}.npy"
        result = runner.invoke(cli, [*args, str(requested)])
        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[0] == f"Converted to {written}"
        assert written.read_bytes() == explicit.read_bytes()
        assert not requested.exists()


@pytest.mark.parametrize("content", ["SAMPLE_ID,x\n1,3\n2,4\n", "a,b\nhello,1\nworld,2\n"])
def test_table_rejects_role_columns_and_non_numeric_content(tmp_path, content):
    source = tmp_path / "source.csv"
    source.write_text(content)
    result = CliRunner().invoke(cli, ["data", "convert", str(source), "--mode", "table"])
    assert result.exit_code == 1 and "Table mode requires" in result.stderr
    assert not source.with_suffix(".npy").exists()


def test_table_conversion_requires_conversion_dependencies(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n2\n")
    original = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "ai4ts.data_protocols.profiling.column_account":
            raise ImportError("simulated reader import failure")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    result = CliRunner().invoke(cli, ["data", "convert", str(source)])
    assert result.exit_code == 1 and "Conversion dependencies unavailable" in result.stderr
    assert not source.with_suffix(".npy").exists()


def test_samples_to_csv_preserves_stored_arrays_and_checks_mode(tmp_path):
    source = tmp_path / "samples.npy"
    np.save(source, np.array([[[1], [np.nan]], [[20], [30]]]))
    runner = CliRunner()
    incompatible = runner.invoke(cli, ["data", "convert", str(source), "--mode", "table"])
    assert incompatible.exit_code == 1 and "requires 2 dimensions" in incompatible.stderr
    assert not source.with_suffix(".csv").exists()

    result = runner.invoke(cli, ["data", "convert", str(source), "--mode", "samples"])
    assert result.exit_code == 0, result.output
    frame = pd.read_csv(source.with_suffix(".csv"))
    assert list(frame) == ["feat_0", "SAMPLE_ID"]
    np.testing.assert_array_equal(frame["feat_0"], [1, np.nan, 20, 30])
    assert frame["SAMPLE_ID"].tolist() == [0, 0, 1, 1]


def test_npz_extraction_requires_and_preserves_selected_key(tmp_path):
    source = tmp_path / "dataset.npz"
    selected = np.array([[3, np.nan], [1, 0]], dtype=np.float32)
    np.savez(source, X=np.zeros((2, 3, 2)), chosen=selected)
    runner = CliRunner()
    args = ["data", "convert", str(source)]
    output = source.with_suffix(".npy")
    implicit = runner.invoke(cli, args)
    assert implicit.exit_code == 2 and "requires --key" in implicit.stderr
    assert not output.exists()
    wrong = runner.invoke(cli, [*args, "--key", "missing"])
    assert wrong.exit_code == 1 and "not found" in wrong.stderr
    assert not output.exists()
    explicit = runner.invoke(cli, [*args, "--key", "chosen", "--mode", "table"])
    assert explicit.exit_code == 0, explicit.output
    extracted = np.load(output)
    assert extracted.dtype == selected.dtype
    np.testing.assert_array_equal(extracted, selected)
