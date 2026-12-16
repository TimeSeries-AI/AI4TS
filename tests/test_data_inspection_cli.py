"""CLI coverage for raw inspection and protocol validation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

from click.testing import CliRunner

from ai4ts.cli import cli


def test_inspect_uses_source_columns_and_denominators(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("x,note\n1,\n2,ok\n")
    original = source.read_bytes()
    result = CliRunner().invoke(cli, ["data", "inspect", str(source)])
    assert result.exit_code == 0, result.output
    assert "Has SAMPLE_ID : False" in result.stdout
    assert "Has TIMESTAMP : False" in result.stdout
    assert "Missing cells : 1/4 (25.00%) across all columns" in result.stdout
    assert any(line.strip().startswith("note") and "1/2 (50.00%)" in line for line in result.stdout.splitlines())
    assert source.read_bytes() == original


def test_validate_is_not_an_alias_or_a_machine_payload(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("x\n1\n")
    runner = CliRunner()
    assert "validate" not in cli.commands["data"].commands
    for mode in ([], ["--json"]):
        result = runner.invoke(cli, ["data", "validate", str(source), *mode])
        assert result.exit_code == 2, result.output
        if mode:
            response = json.loads(result.stdout)
            assert response["diagnostics"][0]["category"] == "USAGE"
            assert "payloads" not in response
        else:
            assert "No such command" in result.stderr


def test_inspect_shows_date_parts_and_enforces_the_csv_bound(tmp_path, monkeypatch):
    from ai4ts.data_protocols import ingestion

    source = tmp_path / "data.csv"
    source.write_bytes(b"year,x\n2024,1\n")
    runner = CliRunner()
    args = ["data", "inspect", str(source)]
    assert "ai4ts-cli data compose" in runner.invoke(cli, args).stdout
    monkeypatch.setattr(ingestion, "MAX_CSV_BYTES", 10)
    output = runner.invoke(cli, args)
    assert output.exit_code == 1
    assert "14 bytes" in output.stderr and "10 bytes" in output.stderr and "per-entity" in output.stderr
