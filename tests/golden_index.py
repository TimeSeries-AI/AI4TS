"""Bind reviewed golden fixtures to successful comparisons by actual producer tests."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent / "."
INDEX = HERE / "golden-index.json"
GOLDEN = HERE / "golden"


def assert_golden(path, actual):
    """Record the observed fixture only after the full comparison succeeds."""
    # Native paths and fixture byte digests differ on Windows, and pandas 2 names a text column "object" instead of
    # "str". Never attest a skipped comparison.
    if os.name == "nt" or pd.__version__.startswith("2."):
        return
    raw = path.read_bytes()
    expected = json.loads(raw)
    assert actual == expected, (path.name, actual, expected)
    if os.getenv("TSA_CONFORMANCE_RELEASE") == "1":
        record = {
            "run": os.environ["TSA_CONFORMANCE_RUN_ID"],
            "node": os.environ["PYTEST_CURRENT_TEST"],
            "fixture": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        destination = Path(os.environ["TSA_CONFORMANCE_DIR"]) / f"goldens-{os.getpid()}.ndjson"
        with destination.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")


def release_problems(directory, run_id):
    """Require every golden to have been compared by the indexed producer in this run."""
    index = json.loads(INDEX.read_bytes())
    missing = set(index["cases"])
    errors = []
    for file in sorted(Path(directory).glob("goldens-*.ndjson")):
        for line in file.read_bytes().splitlines():
            record = json.loads(line)
            name = record["fixture"]
            case = index["cases"].get(name)
            node = record["node"].split("[", 1)[0].split("/")[-1]
            if not case or record["run"] != run_id or record["sha256"] != case["sha256"] or node != case["producer"]:
                errors.append(f"wrong fixture, producer or run: {record}")
            else:
                missing.discard(name)
    return errors + [f"unreferenced golden: {name}" for name in sorted(missing)]
