"""Resolve result inputs and surface lineage notices on CLI responses."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from shlex import quote

import click


def resolve_input(input_path, **results):
    """Resolve the result's canonical data path and leave verification to its consumer."""
    chosen = [(name, path) for name, path in results.items() if path is not None]
    if len(chosen) > 1:
        flags = ", ".join("--" + name.replace("_", "-") for name, _ in chosen)
        raise click.UsageError(f"Choose one top-level derived result option. Keep only one of {flags}.")
    if not chosen:
        if input_path is None:
            options = ", ".join("--" + name.replace("_", "-") for name in results)
            raise click.UsageError(f"Supply --input or one of {options}")
        return input_path

    name, result = chosen[0]
    option = "--" + name.replace("_", "-")
    derived = Path(result).absolute() / "data.csv"
    if input_path is not None and Path(input_path).resolve() != derived.resolve():
        raise click.UsageError(f"--input must point to {derived} when using {option}, or omit --input")
    if not derived.is_file():
        raise click.UsageError(f"{option} has no derived CSV at {derived}. Supply a completed result directory")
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
    option = f"--temporal-result {quote(str(root))}"
    if not matches_digest:
        raise click.UsageError(
            f"SHA-256 mismatch for {source}: data.csv differs from its result.json. "
            f"Restore or regenerate the temporal result, then use {option}."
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
    option = "--" + name.replace("_", "-")
    return {"notices": [f"To bind verified source lineage, add {option} {quote(str(root))}"]}
