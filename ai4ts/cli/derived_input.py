"""Resolve result inputs and surface lineage notices on CLI responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from functools import wraps
from pathlib import Path
from shlex import quote

import click

from ai4ts.refusals import refusal

RESULTS = ("temporal_result", "reshape_result", "merge_result")
LABELS = {
    "temporal_result": "data compose or data temporal run",
    "reshape_result": "data reshape",
    "merge_result": "data merge",
}


def flag(name):
    return "--result" if name in RESULTS else "--" + name.replace("_", "-")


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
                from ..derived_sources import result_manifest, result_option

                root = Path(result).absolute()
                kind = result_option(result_manifest(root))
                if kind is None and len(accepted) == 1:
                    kind = accepted[0]  # its own verification reports why the manifest is unusable
                if kind not in accepted:
                    problem = click.UsageError(
                        f"--result {result} is not a result this command reads. Use a result from "
                        + " or ".join(LABELS[name] for name in accepted)
                        + "."
                    )
                    manifest = root / "result.json"
                    if manifest.is_file():
                        try:
                            with manifest.open("rb") as stream:
                                stream.read(1)
                        except OSError as error:
                            raise refusal(
                                problem, "FILE_INACCESSIBLE", variant="restore_access", details={"path": "result.json"}
                            ) from error
                    raise refusal(
                        problem,
                        "DECLARATION_INVALID",
                        variant="recover",
                        details={"field": "result_kind", "path": "result.json"},
                    )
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


def resolve_temporal_handoff(input_path, results):
    """Bind a recognized result's canonical CSV before the command inspects it."""
    if input_path is None or any(path is not None for path in results.values()):
        return {}
    from ..derived_sources import temporal_handoff

    found = temporal_handoff(input_path)
    if found is None:
        return {}
    source, matches_digest = found
    root = source.parent
    option = f"--result {quote(str(root))}"
    if not matches_digest:
        from .agent_contract import CommandError

        # A saved result changed after it was written: a state of the files, not a malformed invocation.
        raise refusal(
            CommandError(
                f"SHA-256 mismatch for {source}: data.csv differs from its result.json. "
                f"Restore or regenerate the result, then use {option}.",
                category="STATE",
            ),
            "ARTIFACT_DIGEST_MISMATCH",
            variant="recover",
            message="The derived CSV differs from its recorded result digest.",
            details={"path": "data.csv"},
        )
    results["temporal_result"] = str(root)
    return {"notices": [f"Resolved {option} from --input."]}


def input_notices(input_path, source_sha256, **results):
    """Recognize derived bytes without adopting a result or modifying a saved plan."""
    if not source_sha256 or any(path is not None for path in results.values()):
        return {}
    from ..derived_sources import result_manifest, result_option

    root = Path(input_path).absolute().parent
    saved = result_manifest(root)
    name = result_option(saved)
    if name not in results or saved.get("status") != "success" or saved.get("derived_sha256") != source_sha256:
        return {}
    return {"notices": [f"To bind verified source lineage, add {flag(name)} {quote(str(root))}"]}
