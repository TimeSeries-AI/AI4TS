"""A physical duration on an observation index needs a decision, not a machine retry."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.contracts.fingerprints import content_sha256
from ai4ts.tsa_cli_core import load_child


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("duration,approval", [("2h", True), ("invalid", False)])
def test_sampling_choice_separate_from_syntax_and_saved_diagnostic(tmp_path, version, duration, approval):
    source = tmp_path / "load.csv"
    source.write_text("time,load\n" + "".join(f"2024-01-01T{hour:02d}:00:00Z,{hour}\n" for hour in range(24)))
    output = tmp_path / "plan"
    args = [
        "data",
        "plan",
        "--input",
        str(source),
        "--task",
        "imputation",
        "--timestamp",
        "time",
        "--features",
        "load",
        "--split_policy",
        "chronological",
        "--window_size",
        duration,
        "--output",
        str(output),
        "--json",
    ]
    if version == 1:
        args.append("--allow_irregular")
    else:
        args.extend(["--time-basis", "observation_index", "--time-confirmation", "Use record counts."])
    reply = CliRunner().invoke(cli, args)
    assert reply.exit_code == 1, reply.output
    response = load_child(reply.stdout)
    assert response["status"] == "error" and response["next_steps"] == []
    (live,) = response["diagnostics"]
    assert live["requires_approval"] is approval and "fix_commands" not in live
    record = json.loads((output / "plan.json").read_bytes())
    assert record["version"] == version
    digest = record.pop("sha256")
    assert digest == content_sha256(record)
    assert record["diagnostics"] == [dict(live, requires_approval=False)]
    assert set(json.loads((output / "column-account.json").read_bytes())) == {"plan_sha256", "column_account"}
