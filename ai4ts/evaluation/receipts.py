"""Source-bound evaluation receipts and the held-out access ledger."""

# SPDX-License-Identifier: BSD-3-Clause

import json
import os
import shlex
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from ai4ts.data_protocols.preparation.registry import file_sha256


def read_json(path):
    return json.loads(path.read_bytes())


def write_bytes(path, contents):
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_bytes(contents)
    os.replace(pending, path)


def write_text(path, contents):
    write_bytes(path, contents.encode("utf-8"))


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def artifact_hashes(directory, excluded=()):
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.relative_to(directory).as_posix() not in excluded
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )
    return {path.relative_to(directory).as_posix(): file_sha256(path) for path in files}


TEST_ARTIFACTS = ("test.json", "test_forecasts.csv", "test_registry.json")
IMPUTATION_TEST_ARTIFACTS = ("test.json", "test_imputations.csv")


def check_artifacts(output, manifest, *, ignore=()):
    expected = {name: digest for name, digest in manifest["artifacts"].items() if name not in ignore}
    actual = artifact_hashes(output, ("manifest.json", *ignore))
    for name in sorted(expected.keys() | actual.keys()):
        if expected.get(name) != actual.get(name):
            raise ValueError(f"Artifact hash mismatch for {name}. Restore the run artifacts or use a new run.")


def read_run(output):
    """Load a Phase B run and authenticate its source and plan before using them."""
    try:
        manifest = read_json(output / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(output)])
        raise ValueError(
            f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."
        ) from error
    if manifest.get("version") != 2:
        raise ValueError("This run predates test access tracking. Run backtest select in a new directory.")
    if manifest.get("selection_status") != "completed":
        raise ValueError("Selection is incomplete. Repeat the original backtest select command with --resume.")
    state = read_json(output / "run.json")
    source = Path(state["source"])
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("Source SHA-256 mismatch. Restore the original source CSV.")
    if file_sha256(output / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Plan SHA-256 mismatch. Restore the bound plan.json.")
    return manifest, source, read_json(output / "plan.json")


def write_manifest(
    output: Path,
    state,
    temporal_result,
    access,
    protocol_receipt,
    *,
    protocol="forecast",
):
    """Hash run artifacts, excluding the manifest itself."""
    identity = state["identity"]
    manifest = {
        "version": 2,
        "selection_status": "completed",
        "test_access": access,
        "active_test": None,
        "commands": state["commands"],
        "versions": identity["versions"],
        "device": identity["device"],
        "seed": identity["seed"],
        "plan_sha256": identity["plan_sha256"],
        "source_sha256": identity["source_sha256"],
        "temporal_result": temporal_result,
        f"{protocol}_protocol": {"val": protocol_receipt},
        "artifacts": artifact_hashes(output, ("manifest.json",)),
    }
    write_json(output / "manifest.json", manifest)


def _receipt(run, name, digest):
    raw = (run / name).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Artifact hash mismatch for {name}. Restore the original {name} listed in manifest.json.")
    return json.loads(raw)


def read_receipts(run, *, selection=False, test=False):
    try:
        manifest = read_json(run / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(run)])
        raise ValueError(
            f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."
        ) from error
    if manifest.get("version") != 2:
        raise ValueError("A version 2 selection receipt is required. Run backtest select with a new --output_dir.")
    if manifest.get("selection_status") != "completed":
        raise ValueError("Selection is incomplete. Repeat the original backtest select command with --resume.")
    hashes = manifest["artifacts"]
    selected = _receipt(run, "selection.json", hashes["selection.json"]) if selection else None
    tested = None
    active = manifest["active_test"]
    if test and active is not None:
        attempt = manifest["test_access"][active]
        if attempt["status"] == "completed":
            if attempt["selection_sha256"] != hashes["selection.json"] or (
                attempt["artifacts"]["test.json"] != hashes["test.json"]
            ):
                raise ValueError("Test receipt does not match the selection and test artifacts. Inspect manifest.json.")
            tested = _receipt(run, "test.json", hashes["test.json"])
    return selected, tested, hashes


def require_unaccessed(access, force, action):
    """Require explicit authorization before accessing the test role again."""
    if access and not force:
        raise ValueError(f"Test was already accessed. Use --force_reevaluate to {action}.")


def begin_test(output, bootstrap, force, command, *, test_artifacts=TEST_ARTIFACTS):
    """Persist test intent before the caller opens the test role. Hold the run lock throughout."""
    manifest = read_json(output / "manifest.json")
    access = manifest["test_access"]
    require_unaccessed(access, force, "record a new attempt")
    active = manifest["active_test"]
    recovering = active is not None and access[active]["status"] == "incomplete"
    check_artifacts(output, manifest, ignore=test_artifacts if recovering else ())
    attempt = {
        "status": "incomplete",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "force_reevaluate": force,
        "command": list(command),
        "selection_sha256": manifest["artifacts"]["selection.json"],
        "bootstrap": bootstrap,
    }
    manifest["active_test"] = len(access)
    access.append(attempt)
    manifest["commands"].append(list(command))
    write_json(output / "manifest.json", manifest)
    return manifest


def complete_test(
    output,
    manifest,
    protocol_receipt,
    *,
    protocol="forecast",
    test_artifacts=TEST_ARTIFACTS,
):
    """Seal the test artifacts and complete the recorded access. Hold the run lock throughout."""
    attempt = manifest["test_access"][manifest["active_test"]]
    if attempt["status"] != "incomplete":
        raise ValueError("Expected an incomplete test access receipt.")
    attempt.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat())
    manifest["artifacts"] = artifact_hashes(output, ("manifest.json",))
    attempt["artifacts"] = {name: manifest["artifacts"][name] for name in test_artifacts}
    manifest.setdefault(f"{protocol}_protocol", {})["test"] = protocol_receipt
    write_json(output / "manifest.json", manifest)
