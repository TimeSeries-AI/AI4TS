"""Every open question of a source comes in one answer, so that the user is asked once."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import json

from click.testing import CliRunner

from ai4ts.cli import cli
from ai4ts.data_protocols.tabular.merge import create_merge_plan
from ai4ts.data_protocols.tabular.reshape import create_reshape_plan

LONG = "shop,when,item,amount\n" + "".join(
    f"{shop},{day:02d}/03/2031 10:00,{item},{amount}\n"
    for shop in ("a", "b")
    for day in range(13, 19)
    for item, amount in (("tea", '"1,5"'), ("milk", '"2,5"'))
)
ROLES = {"sample_id_col": "shop", "timestamp_col": "when", "variable_col": "item", "value_col": "amount"}


def reasons(plan):
    assert plan["status"] == "needs_clarification", plan["errors"]
    return [question["reason"] for question in plan["questions"]]


def test_reshape_asks_for_the_clock_the_zone_and_the_values_at_once(tmp_path):
    path = tmp_path / "long.csv"
    path.write_text(LONG)
    asked = reasons(create_reshape_plan(path, ROLES, ["tea", "milk"]))
    assert asked == ["TIMESTAMP_FORMAT_UNDECLARED", "TIMEZONE_UNDECLARED", "VALUE_READING_UNDECLARED"]
    assert reasons(create_reshape_plan(path, ROLES, None))[-1] == "VARIABLES_UNDECLARED"
    # An answered question is not asked again.
    rule = {"format": "%d/%m/%Y %H:%M"}
    plan = create_reshape_plan(path, ROLES, ["tea", "milk"], timezone="UTC", timestamp_rule=rule)
    assert reasons(plan) == ["VALUE_READING_UNDECLARED"]


def test_one_answer_can_be_given_after_the_other(tmp_path):
    path = tmp_path / "long.csv"
    path.write_text(LONG)
    argv = f"data reshape plan --input {path} --sample-id shop --timestamp when --variable item --value amount"
    argv = [*argv.split(), "--feature", "tea", "--feature", "milk", "--output", str(tmp_path / "plan"), "--json"]
    seen = []
    while True:
        response = json.loads(CliRunner().invoke(cli, argv).stdout)
        if response["status"] != "needs_input":
            break
        seen.append(len(response["questions"]))
        assert len(seen) < 5, response["questions"]
        question = response["questions"][0]
        if question.get("choices"):
            argv = question["choices"][0]["argv"][1:]
        else:
            argv = [*question["answer"]["argv"][1:], question["answer"]["option"], "Europe/Berlin"]
    assert response["status"] == "ok" and response["data"]["stage"] == "ready", response["diagnostics"]
    assert seen == [3, 2, 1]


def test_merge_asks_about_every_source_at_once(tmp_path):
    sources = []
    for name, cell in (("a", "1.5"), ("b", '"1,5"')):
        path = tmp_path / f"{name}.csv"
        path.write_text(f"when,{name}\n" + "".join(f"{day:02d}/03/2031 10:00,{cell}\n" for day in range(13, 19)))
        roles = {"feature_cols": [name], "timestamp_col": "when"}
        sources.append({"source_id": name, "path": str(path), "roles": roles})
    plan = create_merge_plan(sources)
    clock = ["TIMESTAMP_FORMAT_UNDECLARED", "TIMEZONE_UNDECLARED"]
    assert reasons(plan) == ["JOIN_UNDECLARED", *clock, "VALUE_READING_UNDECLARED", *clock]
    for source in sources:
        source.update(timestamp_format="%d/%m/%Y %H:%M", timezone="UTC")
    sources[1]["readings"] = {"b": {"decimal": ","}}
    assert reasons(create_merge_plan(sources, join="left")) == [
        "SINGLE_SERIES_NOT_CONFIRMED",
        "METADATA_RETENTION_UNDECLARED",
        "METADATA_RETENTION_UNDECLARED",
    ]
