"""Refusal details preserve complete source names and reject oversized required fields."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import errno
import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.preparation import composition
from ai4ts.refusals import refusal
from ai4ts.tsa_cli_core import from_error
from tests.test_tsa_cli_reasons import REGISTRY, assert_produced


@pytest.mark.parametrize("zone", ["No/Such_Zone", "z" * 150, "z" * 300, "z" * 3000, "測" * 86, "UTC"])
def test_compose_timezone_boundary(tmp_path, zone):
    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,2\n")
    before = source.read_bytes()
    for machine in (False, True):
        output = tmp_path / str(machine)
        args = [
            "data",
            "compose",
            "--input",
            str(source),
            "--output",
            str(output),
            "--timestamp-column",
            "clock",
            "--timezone",
            zone,
            "--single-series",
        ]
        result = CliRunner().invoke(cli, [*args, *(["--json"] if machine else [])])
        assert result.exit_code == (0 if zone == "UTC" else 2), (result.output, result.exception)
        if machine and zone != "UTC":
            expected = {"option": "--timezone"}
            if len(zone) <= 128:
                expected["timezone"] = zone
            assert_produced(json.loads(result.stdout), REGISTRY, "TIMEZONE_INVALID", "rerun", details=expected)
        assert output.exists() == (zone == "UTC")
    output = tmp_path / "library"
    kwargs = {"timezone": zone, "output": output, "timestamp_column": "clock", "single_series": True}
    if zone == "UTC":
        composition.compose_sources([source], **kwargs)
        assert output.is_dir()
    else:
        with pytest.raises(ValueError) as caught:
            composition.compose_sources([source], **kwargs)
        assert_produced(
            from_error(caught.value, "ai4ts-cli"),
            REGISTRY,
            "COMPOSITION_DECLARATION_INVALID",
            "correct",
            details={"check": "timezone"},
        )
        assert not output.exists()
    assert source.read_bytes() == before


@pytest.mark.parametrize("fault", [errno.ENAMETOOLONG, errno.EACCES, errno.ENOENT, errno.EEXIST])
def test_timezone_os_fault_remains_environment(tmp_path, monkeypatch, fault):
    source = tmp_path / "source.csv"
    source.write_text("clock,x\n2024-01-01T00:00:00Z,1\n")

    def denied(key):
        raise OSError(fault, "timezone data unavailable")

    monkeypatch.setattr(composition, "ZoneInfo", denied)
    output = tmp_path / "output"
    args = [
        "data",
        "compose",
        "--input",
        str(source),
        "--output",
        str(output),
        "--timestamp-column",
        "clock",
        "--timezone",
        "UTC",
        "--single-series",
    ]
    human = CliRunner().invoke(cli, args)
    machine = CliRunner().invoke(cli, [*args, "--json"])
    assert human.exit_code == machine.exit_code == 1
    assert json.loads(machine.stdout)["diagnostics"][0]["category"] == "ENVIRONMENT"
    with pytest.raises(OSError) as caught:
        composition.compose_sources(
            [source], timezone="UTC", output=output, timestamp_column="clock", single_series=True
        )
    assert caught.value.errno == fault
    assert from_error(caught.value, "ai4ts-cli")["category"] == "ENVIRONMENT"
    assert not output.exists()


def test_refusal_detail_bounds():
    for column in ("x" * 128, "測" * 128, "x" * 129):
        details = {"check": "format", "column": column}
        error = refusal(ValueError("bad timestamp"), "TIMESTAMP_UNREADABLE", variant="repair_clock", details=details)
        expected = details if len(column) <= 128 else {"check": "format"}
        assert_produced(
            from_error(error, "ai4ts-cli"), REGISTRY, "TIMESTAMP_UNREADABLE", "repair_clock", details=expected
        )
        assert details["column"] == column
    with pytest.raises(RuntimeError, match="Required detail parameter"):
        refusal(
            ValueError("bad parameter"),
            "STATISTICAL_PARAMETER_INVALID",
            variant="recover",
            details={"parameter": "x" * 81, "check": "type"},
        )
