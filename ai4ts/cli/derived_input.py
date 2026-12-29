"""Resolve result inputs and surface lineage notices on CLI responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
from functools import wraps
from pathlib import Path
from shlex import quote

import click

from ai4ts.refusals import refusal, shown

RESULTS = ("temporal_result", "reshape_result", "merge_result")
LABELS = {
    "temporal_result": "data compose or data temporal run",
    "reshape_result": "data reshape",
    "merge_result": "data merge",
}


def as_click(error):
    """The same refusal as a Click error, for code outside a command's own error handling (no human traceback).

    Human mode shows the message with its fix; the machine diagnostic keeps the message alone.
    """
    clicked = click.ClickException(str(error))
    clicked.__dict__.update(vars(error))
    clicked.diagnostic_message = getattr(error, "diagnostic_message", None) or str(error)
    clicked.message = shown(error)
    return clicked


def flag(name):
    return "--result" if name in RESULTS else "--" + name.replace("_", "-")


def explicit_result_kind(root, problem, *, accepted=RESULTS):
    """Classify the actual receipt read; a broken receipt is refused by the reader, not as a wrong option."""
    from ..derived_sources import result_option, result_receipt

    try:
        saved = result_receipt(root)
    except (OSError, ValueError) as error:
        raise as_click(error) from error
    kind = result_option(saved)
    if kind not in accepted:
        raise refusal(
            problem,
            "DECLARATION_INVALID",
            variant="recover",
            details={"field": "result_kind", "path": "result.json"},
        )
    require_derived_bytes(root, saved)
    return kind


def require_derived_bytes(root, saved):
    """Refuse a saved result whose data.csv changed after it was written, before anything parses that file.

    data.csv is read under the verifier's own guards first: not a link, a regular file inside the result, within its
    byte bound. A file that cannot be read is an access problem with its own refusal.
    """
    root = Path(root)
    data = root / "data.csv"
    if not saved.get("derived_sha256") or not os.path.lexists(data):
        return  # a missing derived CSV has its own refusal
    from ..data_protocols.contracts.limits import MAX_CSV_BYTES, REDUCE_SOURCE, enforce_limit
    from ..data_protocols.preparation.composition import SCHEMA as COMPOSITION
    from ..data_protocols.preparation.registry import file_sha256
    from ..data_protocols.temporal.artifact_files import _read

    try:
        _read(root, "data.csv")
        if saved.get("schema") == COMPOSITION:  # the bound a composition is verified against
            size = data.stat().st_size
            enforce_limit(size, MAX_CSV_BYTES, "Composed CSV", "bytes", REDUCE_SOURCE, budget="csv_bytes", bound=True)
        digest = file_sha256(data)
    except OSError as error:
        unreadable = click.ClickException(f"data.csv in {root} cannot be read: {error.strerror or error}.")
        refused = refusal(unreadable, "FILE_INACCESSIBLE", variant="restore_access", details={"path": "data.csv"})
        raise as_click(refused) from error
    except ValueError as error:
        raise as_click(error) from error
    if digest != saved["derived_sha256"]:
        from .agent_contract import CommandError

        # A saved result changed after it was written: a state of the files, not a malformed invocation.
        raise refusal(
            CommandError(
                f"SHA-256 mismatch for {data}: data.csv differs from its result.json. "
                f"Restore or regenerate the result, then use --result {quote(str(root))}.",
                category="STATE",
            ),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="recover",
            message="The derived CSV differs from its recorded result digest.",
            details={"path": "data.csv"},
        )


def derived_result_option(
    *accepted, help="Verified result directory to use as the source; its kind is read from result.json"
):
    """One --result option for every derived result. The kind recorded in result.json selects the internal input."""

    def decorate(function):
        @wraps(function)
        def wrapper(*args, result=None, **kwargs):
            for name in accepted:
                kwargs.setdefault(name, None)
            if result is not None:
                root = Path(result).absolute()
                problem = click.UsageError(
                    f"--result {result} is not a result this command reads. Use a result from "
                    + " or ".join(LABELS[name] for name in accepted)
                    + "."
                )
                kind = explicit_result_kind(root, problem, accepted=accepted)
                kwargs[kind] = result
            return function(*args, **kwargs)

        return click.option("--result", type=click.Path(exists=True, file_okay=False), help=help)(wrapper)

    return decorate


def resolve_input(input_path, **results):
    """Resolve the result's canonical data path and leave verification to its consumer."""
    chosen = [(name, path) for name, path in results.items() if path is not None]
    if len(chosen) > 1:
        flags = ", ".join(flag(name) for name, _ in chosen)
        raise click.UsageError(f"Choose one top-level derived result option. Keep only one of {flags}.")
    if not chosen:
        if input_path is None:
            options = ", ".join(flag(name) for name in results)
            raise click.UsageError(f"Supply --input or one of {options}")
        return input_path

    name, result = chosen[0]
    option = flag(name)
    derived = Path(result).absolute() / "data.csv"
    if input_path is not None and Path(input_path).resolve() != derived.resolve():
        raise click.UsageError(f"--input must point to {derived} when using {option}, or omit --input")
    if not derived.is_file():
        from ..derived_sources import result_manifest, result_option

        problem = click.UsageError(f"{option} has no derived CSV at {derived}. Supply a completed result directory")
        if result_option(result_manifest(Path(result).absolute())) is not None:
            raise refusal(
                problem,
                "ANALYSIS_ARTIFACT_MISSING",
                variant="restore",
                details={"path": "data.csv", "artifact": "derived result", "check": "missing"},
            )
        raise refusal(
            problem, "DECLARATION_INVALID", variant="recover", details={"field": "result_kind", "path": "result.json"}
        )
    return str(derived)


def resolve_handoff(input_path, results):
    """Hand a saved result's data.csv given as input over exactly as --result DIR, for every result kind.

    RESULTS maps every result kind to the chosen directory, and is updated in place.
    """
    if input_path is None or any(path is not None for path in results.values()):
        return {}
    from ..derived_sources import input_result, result_option

    found = input_result(input_path)
    if found is None:
        return {}
    root, saved = found
    option = f"--result {quote(str(root))}"
    if Path(input_path).absolute() != root / "data.csv":
        raise refusal(
            ValueError(f"{input_path} holds the data of the saved result in {root} under another name."),
            "RESULT_INPUT_UNSUPPORTED",
            variant="result_copy",
            details={"path": str(root), "schema": saved["schema"]},
        )
    require_derived_bytes(root, saved)
    results[result_option(saved)] = str(root)
    return {"notices": [f"Resolved {option} from --input."]}
