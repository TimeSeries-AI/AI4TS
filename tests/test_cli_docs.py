"""Keep the published CLI reference in sync with Click."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from scripts.gen_cli_docs import render_cli_docs


def test_cli_reference_is_current():
    path = Path(__file__).resolve().parents[1] / "docs" / "cli.md"
    assert path.read_text(encoding="utf-8") == render_cli_docs(), "Run python scripts/gen_cli_docs.py"
