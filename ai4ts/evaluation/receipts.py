"""Source-bound evaluation receipts and the held-out access ledger."""

# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
import shlex
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from ai4ts.data_protocols.preparation.registry import file_sha256
from ai4ts.refusals import refusal


def read_json(path):
    return json.loads(path.read_bytes())


def _read_record(path):
    """Read an existing run record, preserving the original read/decode failure."""
    try:
        return read_json(path)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": path.name, "field": "json", "check": "decode"},
        )
    except FileNotFoundError as error:
        raise refusal(
            error,
            "ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": path.name, "artifact": "run record", "check": "file_missing"},
        )
    except OSError as error:
        raise refusal(
            error,
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details={"path": path.name, "error": type(error).__name__},
        )


def read_recorded_task_state(path, task):
    """Read a task state the tools recorded in a run; invalid content is recorded state, not a supplied declaration."""
    from ai4ts.data_protocols.preparation.task_state import validate_task_state

    state = _read_record(path)
    try:
        return validate_task_state(state, task)
    except ValueError as error:
        if getattr(error, "reason", None) != "DECLARATION_INVALID":
            raise
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": path.name, "field": "task_state", "check": error.details.get("check", "structure")},
        )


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
ANOMALY_TEST_ARTIFACTS = ("test.json", "test_anomaly_scores.csv")
SAMPLE_TEST_ARTIFACTS = ("test.json", "test_predictions.csv")

_TEST_ARTIFACTS = {
    "forecast": TEST_ARTIFACTS,
    "imputation": IMPUTATION_TEST_ARTIFACTS,
    "anomaly": ANOMALY_TEST_ARTIFACTS,
    "classification": SAMPLE_TEST_ARTIFACTS,
    "clustering": SAMPLE_TEST_ARTIFACTS,
}
NO_CONFIRMATORY = "The test was used and its confirmatory result is unavailable. Start a new run directory."


def check_artifacts(output, manifest, *, ignore=()):
    expected = {name: digest for name, digest in manifest["artifacts"].items() if name not in ignore}
    actual = artifact_hashes(output, ("manifest.json", *ignore))
    # Scores of a test that the manifest does not know may show a use of the test, so nobody is told to move them.
    scores = actual.keys() & {name for names in _TEST_ARTIFACTS.values() for name in names}
    for name in sorted(expected.keys() | scores):
        if expected.get(name) != actual.get(name):
            raise refusal(
                ValueError(f"Artifact hash mismatch for {name}. Restore the run artifacts or use a new run."),
                "ARTIFACT_DIGEST_MISMATCH",
                variant="recover",
                message="A run artifact differs from its recorded digest.",
                details={"check": "run_artifact", "path": name},
            )
    extra = sorted(actual.keys() - expected.keys())
    if extra:
        more = f" and {len(extra) - 3} more" if len(extra) > 3 else ""
        raise refusal(
            ValueError(f"The run folder holds files that the run did not record: {', '.join(extra[:3])}{more}."),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="unrecorded",
            details={"check": "unrecorded_file", "path": extra[0][:128]},
        )


def _receipt_version_error(manifest, error):
    version = manifest.get("version")
    if type(version) is int and version == 1:
        return refusal(
            error, "RUN_RECEIPT_LEGACY", variant="choice", details={"version": version, "required_version": 2}
        )
    return refusal(
        error,
        "ANALYSIS_RECORD_INVALID",
        variant="restore",
        details={"path": "manifest.json", "field": "version", "check": "unsupported_version"},
    )


def selection_resume_allowed(output, manifest):
    """Read-only proof of an unused holdout and remaining recorded selection budget."""
    # Only grant the resume recovery if existing records establish an unused
    # holdout and remaining recorded budget. Unknown evidence is blocked.
    resumable = False
    try:
        unused = (
            manifest.get("selection_status") == "incomplete"
            and manifest.get("test_access") == []
            and manifest.get("active_test") is None
            and not manifest.get("failed_test_attempts")
            and not (output / ".test-attempts").exists()
            and not any((output / name).exists() for names in _TEST_ARTIFACTS.values() for name in names)
        )
        if unused:
            state_path = output / "run.json"
            progress_path = output / "progress.jsonl"
            if state_path.stat().st_size <= 1048576 and progress_path.stat().st_size <= 1048576:
                state = read_json(state_path)
                budget = state["identity"]["budget_seconds"]
                spent = json.loads(progress_path.read_text(encoding="utf-8").splitlines()[-1])["budget_used_seconds"]
                commands = state["commands"]
                resumable = (
                    type(budget) in (int, float)
                    and type(spent) in (int, float)
                    and math.isfinite(budget)
                    and math.isfinite(spent)
                    and 0 <= spent < budget
                    and isinstance(commands, list)
                    and bool(commands)
                    and isinstance(commands[0], list)
                    and bool(commands[0])
                )
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        pass
    return resumable


def _selection_incomplete_error(output, manifest, error):
    return refusal(
        error,
        "SELECTION_NOT_DONE",
        variant="resume" if selection_resume_allowed(output, manifest) else "blocked",
        details={"stage": "selection", "path": "manifest.json"},
    )


def attempt_option_problem(mode, reason):
    """Independent test-mode declaration check shared with CLI boundaries."""
    reason = reason.strip() if reason else None
    return mode not in ("first", "retry", "exploratory") or bool(mode != "exploratory" and reason)


def read_run(output):
    """Load a Phase B run and authenticate its source and plan before using them."""
    recover_pending(output)
    try:
        manifest = _read_record(output / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(output)])
        raise refusal(
            ValueError(f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."),
            "RUN_MANIFEST_MISSING",
            variant="restore",
            details={"path": "manifest.json"},
        ) from error
    if manifest.get("version") != 2:
        raise _receipt_version_error(
            manifest, ValueError("This run predates test access tracking. Run backtest select in a new directory.")
        )
    if manifest.get("selection_status") != "completed":
        raise _selection_incomplete_error(
            output,
            manifest,
            ValueError("Selection is incomplete. Repeat the original backtest select command with --resume."),
        )
    state = _read_record(output / "run.json")
    source = Path(state["source"])
    try:
        source_digest = file_sha256(source)
    except FileNotFoundError as error:
        raise refusal(
            error,
            "SOURCE_CHANGED",
            variant="bound",
            details={"check": "missing", "stage": "run"},
            message="The source recorded in the run no longer exists.",
        )
    if source_digest != manifest["source_sha256"]:
        raise refusal(
            ValueError("Source SHA-256 mismatch. Restore the original source CSV."),
            "SOURCE_CHANGED",
            variant="bound",
            message="The source differs from its recorded fingerprint.",
            details={"check": "digest", "stage": "run"},
        )
    try:
        plan_digest = file_sha256(output / "plan.json")
    except FileNotFoundError as error:
        raise refusal(
            error,
            "ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": "plan.json", "artifact": "run plan", "check": "file_missing"},
        )
    if plan_digest != manifest["plan_sha256"]:
        raise refusal(
            ValueError("Plan SHA-256 mismatch. Restore the bound plan.json."),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The run plan differs from its recorded content or replay.",
            details={"plan_kind": "run", "path": "plan.json", "check": "digest"},
        )
    return _test_view(output, manifest)[0], source, _read_record(output / "plan.json")


def require_plan_kind(plan, kind):
    if not isinstance(plan, dict) or plan.get("schema") != f"timeseries-{kind}-plan-v1":
        raise refusal(
            ValueError(f"The supplied plan is not of the kind this command needs: {kind}."),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            details={"expected_kind": kind},
        )


def write_manifest(
    output: Path,
    state,
    temporal_result,
    access,
    protocol_receipt,
):
    """Hash run artifacts, excluding the manifest itself."""
    identity = state["identity"]
    manifest = {
        "version": 2,
        "selection_status": "completed",
        "task": state["task"],
        "test_access": access,
        "active_test": None,
        "commands": state["commands"],
        "versions": identity["versions"],
        "device": identity["device"],
        "seed": identity["seed"],
        "plan_sha256": identity["plan_sha256"],
        "source_sha256": identity["source_sha256"],
        "temporal_result": temporal_result,
        f"{_protocol(state)}_protocol": {"val": protocol_receipt},
        "artifacts": artifact_hashes(output, ("manifest.json",)),
    }
    write_json(output / "manifest.json", manifest)


def _receipt(run, name, digest):
    try:
        raw = (run / name).read_bytes()
    except FileNotFoundError as error:
        raise refusal(
            error,
            "ANALYSIS_ARTIFACT_MISSING",
            variant="restore",
            details={"path": name, "artifact": "run receipt", "check": "file_missing"},
        )
    except OSError as error:
        raise refusal(
            error,
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details={"path": str(name), "error": type(error).__name__},
        )
    if sha256(raw).hexdigest() != digest:
        raise refusal(
            ValueError(f"Artifact hash mismatch for {name}. Restore the original {name} listed in manifest.json."),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="recover",
            message="A run artifact differs from its recorded digest.",
            details={"check": "run_artifact", "path": name},
        )
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise refusal(
            error,
            "ANALYSIS_RECORD_INVALID",
            variant="restore",
            details={"path": name, "field": "json", "check": "decode"},
        )


def read_receipts(run, *, selection=False, test=False):
    recover_pending(run)
    try:
        manifest = _read_record(run / "manifest.json")
    except FileNotFoundError as error:
        inspect = shlex.join(["pypots-cli", "backtest", "status", "--run", str(run)])
        raise refusal(
            ValueError(f"Missing manifest.json. Run {inspect}; resume selection with --resume if interrupted."),
            "RUN_MANIFEST_MISSING",
            variant="restore",
            details={"path": "manifest.json"},
        ) from error
    if manifest.get("version") != 2:
        raise _receipt_version_error(
            manifest,
            ValueError("A version 2 selection receipt is required. Run backtest select with a new --output_dir."),
        )
    if manifest.get("selection_status") != "completed":
        raise _selection_incomplete_error(
            run,
            manifest,
            ValueError("Selection is incomplete. Repeat the original backtest select command with --resume."),
        )
    hashes = manifest["artifacts"]
    selected = _receipt(run, "selection.json", hashes["selection.json"]) if selection else None
    tested = None
    if test:
        _, state = _test_view(run, manifest)
        if state["used"] and state["confirmatory"] is None:
            raise refusal(
                ValueError(NO_CONFIRMATORY),
                "CONFIRMATORY_RESULT_MISSING",
                variant="recover",
                details={"path": "manifest.json", "artifact": "test.json"},
            )
        if attempt := state["confirmatory"]:
            _receipt(run, "selection.json", hashes["selection.json"])
            tested = _receipt(run / attempt.get("directory", "."), "test.json", attempt["artifacts"]["test.json"])
    return selected, tested, hashes


def _protocol(manifest):
    return {
        "forecasting": "forecast",
        "imputation": "imputation",
        "anomaly_detection": "anomaly",
        "classification": "classification",
        "clustering": "clustering",
    }[manifest["task"]]


def _test_hashes(directory, names):
    return {name: file_sha256(directory / name) for name in names if (directory / name).is_file()}


def _settle(attempt, hashes):
    if hashes:
        return {**attempt, "status": "completed", "artifacts": hashes, "sealed_late": True}
    return {**attempt, "status": "failed"}


def _legacy_attempts(output, manifest, names):
    active = manifest.get("active_test")
    hashes = manifest["artifacts"]
    root = _test_hashes(output, names)
    known = {item for entry in manifest["test_access"] for item in entry.get("artifacts", {}).items()}
    unknown = {name: digest for name, digest in root.items() if (name, digest) not in known}
    attempts = []
    for index, entry in enumerate(manifest["test_access"]):
        attempt = dict(entry)
        if entry["status"] == "completed":
            artifacts = entry.get("artifacts", {})
            archived = f".test-attempts/{index}"
            if artifacts and artifacts != root and _test_hashes(output / archived, names) == artifacts:
                attempt["directory"] = archived
            elif not artifacts or any(hashes.get(name) != digest for name, digest in artifacts.items()):
                attempt["unrecoverable"] = True
        elif entry["status"] in ("incomplete", "failed"):
            attributable = unknown if index == active else {}
            attempt = _settle(attempt, attributable)
            if not attributable and entry["status"] == "incomplete":
                attempt.update(status="completed", unrecoverable=True)
        attempts.append(attempt)
    for entry in manifest.get("failed_test_attempts", ()):
        attempts.append(dict(entry))
    attempts.sort(key=lambda entry: entry.get("started_at", ""))
    if attempts and attempts[-1]["status"] == "failed" and unknown:
        attempts[-1] = _settle(attempts[-1], unknown)
    return attempts


def _test_view(output, manifest):
    names = _TEST_ARTIFACTS[_protocol(manifest)]
    hashes = dict(manifest["artifacts"])
    if manifest.get("test_attempt_version") == 1:
        attempts = list(manifest["test_access"])
        if attempts and attempts[-1]["status"] == "started":
            last = attempts[-1]
            attempts[-1] = _settle(last, _test_hashes(output / last.get("directory", "."), names))
    else:
        attempts = _legacy_attempts(output, manifest, names)
    for attempt in attempts:
        if attempt.get("sealed_late") and not attempt.get("directory"):
            hashes.update(attempt["artifacts"])
    active = next(
        (
            index
            for index, attempt in enumerate(attempts)
            if attempt["status"] == "completed"
            and not attempt.get("exploratory")
            and attempt.get("selection_sha256") == hashes.get("selection.json")
        ),
        None,
    )
    confirmatory = attempts[active] if active is not None else None
    if confirmatory and (
        confirmatory.get("unrecoverable")
        or not (output / "selection.json").is_file()
        or set(confirmatory.get("artifacts", {})) != set(names)
        or any(not (output / confirmatory.get("directory", ".") / name).is_file() for name in names)
    ):
        active = confirmatory = None
    used = any(attempt["status"] == "completed" for attempt in attempts)
    return {**manifest, "test_access": attempts, "active_test": active, "artifacts": hashes}, {
        "used": used,
        "confirmatory": confirmatory,
        "retry_allowed": bool(attempts) and not used,
        "attempts": attempts,
    }


def inspect_test_state(output, manifest):
    """Return the effective manifest and test state without recovering or writing any files.

    Callers must authenticate their recorded artifact inventory. A pending
    selection commit is not safe to use as recovery evidence.
    """
    if (output / _SELECTION_JOURNAL).exists():
        return None, None
    return _test_view(output, manifest)


def test_state(output):
    """Read the test ledger, including the effective outcome of any interrupted attempt."""
    recover_pending(output)
    return _test_view(output, read_json(output / "manifest.json"))[1]


def confirmatory_evidence(output, manifest):
    """Return the authenticated test artifact directory and available protocol receipt."""
    attempt = manifest["test_access"][manifest["active_test"]]
    directory = output / attempt.get("directory", ".")
    protocol = _protocol(manifest)
    hashes = _test_hashes(directory, _TEST_ARTIFACTS[protocol])
    if hashes != attempt["artifacts"]:
        raise refusal(
            ValueError("Test artifact hash mismatch. Restore the confirmatory artifacts."),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="recover",
            message="The confirmatory artifact inventory differs from its receipt.",
            details={"check": "test_artifacts"},
        )
    receipt = manifest.get(f"{protocol}_protocol", {}).get("test")
    if attempt.get("directory") and receipt and receipt.get("table_sha256") not in hashes.values():
        receipt = None
    return directory, receipt


def recover_test(output):
    """Seal a stopped current-format attempt while holding the run lock."""
    recover_pending(output)
    path = output / "manifest.json"
    manifest = read_json(path)
    view, state = _test_view(output, manifest)
    access = manifest["test_access"]
    if manifest.get("test_attempt_version") == 1 and access and access[-1]["status"] == "started":
        write_json(path, view)
    return state


def begin_test(output, *, mode, reason=None, bootstrap=None, command=()):
    """Persist intent and return the attempt and its artifact directory. Hold the run lock throughout."""
    path = output / "manifest.json"
    recover_test(output)
    manifest, state = _test_view(output, read_json(path))
    reason = reason.strip() if reason else None
    if attempt_option_problem(mode, reason):
        raise refusal(
            ValueError("Use a first attempt, --retry, or --exploratory with --reason."),
            "TEST_ATTEMPT_DECLARATION_INVALID",
            variant="recover",
            details={"check": "mode_reason"},
        )
    if mode == "exploratory" and (not state["used"] or not reason):
        raise refusal(
            ValueError("Use --exploratory with a nonempty --reason after a test use."),
            "TEST_ATTEMPT_NOT_READY",
            variant=None,
            details={"stage": "exploratory"},
        )
    if mode != "exploratory" and state["used"]:
        raise refusal(
            ValueError("Test was already used. Use --exploratory with --reason for a new attempt."),
            "TEST_ALREADY_USED",
            variant="choice",
            details={"action": mode, "test_access": "used"},
        )
    if mode == "first" and state["attempts"]:
        raise refusal(
            ValueError("An earlier attempt failed before metrics. Use --retry."),
            "TEST_ATTEMPT_NOT_READY",
            variant="retry_allowed",
            details={"stage": "first"},
        )
    if mode == "retry" and not state["retry_allowed"]:
        raise refusal(
            ValueError("--retry requires an earlier failed attempt. Start with a first attempt."),
            "TEST_ATTEMPT_NOT_READY",
            variant=None,
            details={"stage": "retry"},
        )
    selection = manifest["artifacts"]["selection.json"]
    if mode == "exploratory" and any(
        attempt.get("mode") and attempt["selection_sha256"] != selection
        for attempt in state["attempts"]
        if attempt["status"] == "completed"
    ):
        raise refusal(
            ValueError("The selection digest differs from the frozen scoring attempt. Restore the selection."),
            "SELECTION_CHANGED",
            variant="restore",
            details={"check": "selection_sha256", "path": "selection.json"},
        )
    check_artifacts(output, manifest)
    number = len(state["attempts"]) + 1
    attempt = {
        "number": number,
        "status": "started",
        "mode": mode,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "selection_sha256": selection,
        "bootstrap": bootstrap,
    }
    if mode == "exploratory":
        attempt.update(exploratory=True, reason=reason, directory=f".test-attempts/{number}")
        (output / attempt["directory"]).mkdir(parents=True, exist_ok=True)
    manifest.pop("failed_test_attempts", None)
    manifest["test_attempt_version"] = 1
    manifest["test_access"].append(attempt)
    manifest["commands"].append(list(command))
    write_json(path, manifest)
    return attempt


def _close_test(output, attempt, protocol_receipt, error):
    path = output / "manifest.json"
    manifest = read_json(path)
    recorded = manifest["test_access"][-1]
    if recorded != attempt or recorded["status"] != "started":
        raise refusal(
            ValueError("Expected the current started test attempt."),
            "TEST_ATTEMPT_NOT_READY",
            variant=None,
            details={"stage": "close"},
        )
    protocol = _protocol(manifest)
    directory = output / attempt.get("directory", ".")
    names = _TEST_ARTIFACTS[protocol]
    hashes = _test_hashes(directory, names)
    if error is None:
        if set(hashes) != set(names):
            if attempt.get("exploratory"):
                raise refusal(
                    ValueError("Cannot complete the test attempt without all expected artifacts."),
                    "TEST_ATTEMPT_NOT_READY",
                    details={"stage": "close_exploratory"},
                )
            raise refusal(
                ValueError("Cannot complete the test attempt without all expected artifacts."),
                "CONFIRMATORY_RESULT_MISSING",
                variant="recover",
                details={"path": "manifest.json"},
            )
        recorded.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(), artifacts=hashes)
        if not attempt.get("exploratory"):
            manifest.setdefault(f"{protocol}_protocol", {})["test"] = protocol_receipt
        else:
            recorded["protocol_receipt"] = protocol_receipt
    else:
        recorded.update(_settle(recorded, hashes), error=f"{type(error).__name__}: {error}")
    if not attempt.get("exploratory"):
        manifest["artifacts"].update(hashes)
    write_json(path, _test_view(output, manifest)[0])


def complete_test(output, attempt, protocol_receipt):
    """Seal the started attempt and its artifacts under the run lock."""
    _close_test(output, attempt, protocol_receipt, None)


def fail_test(output, attempt, error):
    """Record a failed attempt or seal it late if it wrote artifacts."""
    _close_test(output, attempt, None, error)


_SELECTION_JOURNAL = ".selection-commit.json"


@contextmanager
def _selection_lock(output):
    fd = os.open(output / ".selection-commit.lock", os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(fd, "rb"):
        if os.name == "nt":
            from msvcrt import LK_LOCK, locking

            locking(fd, LK_LOCK, 1)
        else:
            from fcntl import LOCK_EX, flock

            flock(fd, LOCK_EX)
        yield


def _apply_selection(output):
    pending = output / _SELECTION_JOURNAL
    if not pending.is_file():
        return
    update = read_json(pending)
    for name, contents, prior in (
        ("selection.json", update["selection"], update["before_selection"]),
        ("manifest.json", update["manifest"], update["before_manifest"]),
    ):
        if file_sha256(output / name) not in (prior, sha256(contents.encode()).hexdigest()):
            raise refusal(
                ValueError(f"{name} changed during a pending selection commit. Restore the run receipts."),
                "SELECTION_CHANGED",
                variant="restore",
                details={"check": "pending_commit", "path": name},
            )
    write_text(output / "selection.json", update["selection"])
    write_text(output / "manifest.json", update["manifest"])
    if update.get("legacy"):
        (output / ".workflow-selection.json").unlink(missing_ok=True)
    pending.unlink()


def recover_pending(output):
    """Finish a staged selection commit before its receipts are read."""
    if (output / _SELECTION_JOURNAL).is_file():
        with _selection_lock(output):
            _apply_selection(output)


def commit_selection(output, receipt, *, selector, prior_sha256):
    """Commit a validation selection with compare-and-swap under the caller's run lock."""
    selection_path = output / "selection.json"
    manifest_path = output / "manifest.json"
    with _selection_lock(output):
        _apply_selection(output)
        manifest = read_json(manifest_path)
        if manifest.get("selection_status") != "completed":
            raise _selection_incomplete_error(
                output, manifest, ValueError("Complete validation selection before committing a choice.")
            )
        if _test_view(output, manifest)[1]["used"] or (output / "test.json").exists():
            raise refusal(
                ValueError("Selection is frozen after test use. Start a new run directory."),
                "TEST_ALREADY_USED",
                variant="choice",
                details={"action": "commit_selection", "test_access": "used_or_artifact_present"},
            )
        contents = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        digest = sha256(contents.encode()).hexdigest()
        legacy_path = output / ".workflow-selection.json"
        legacy = legacy_path.is_file() and read_json(legacy_path) == {
            "prior_sha256": prior_sha256,
            "receipt": contents,
        }
        accepted = (prior_sha256, digest) if legacy else (prior_sha256,)
        previous = file_sha256(selection_path)
        if previous not in accepted or manifest["artifacts"]["selection.json"] not in accepted:
            raise refusal(
                ValueError("The validation selection changed. Read the current selection receipt and try again."),
                "SELECTION_CHANGED",
                variant="restore",
                details={"check": "compare_and_swap", "path": "selection.json"},
            )
        manifest["artifacts"]["selection.json"] = digest
        manifest["selector"] = selector
        write_json(
            output / _SELECTION_JOURNAL,
            {
                "selection": contents,
                "manifest": json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                "before_selection": previous,
                "before_manifest": file_sha256(manifest_path),
                "legacy": legacy,
            },
        )
        _apply_selection(output)
        return digest
