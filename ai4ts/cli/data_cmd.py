"""
Data protocol commands for the AI4TS CLI.

Provides inspection and conversion of time-series data files.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import csv
from functools import partial
from itertools import islice
from pathlib import Path
from shlex import quote

import click

from ..refusals import classified, refusal, shown, stated
from .agent_contract import publish
from .derived_input import as_click, explicit_result_kind, resolve_handoff
from .json_output import JsonCommand, cli_diagnostics, emit_json_result, json_option, record_option, summary_requested
from .merge import merge
from .plan import data_plan, data_plan_summary
from .profile import data_profile
from .reshape import reshape
from .result_payloads import bound_raw, claim, collect_export, collect_raw, inspect_result
from .source_account import describe
from .summaries import MAX_ITEMS
from .temporal import compose, temporal
from .time_basis import time_basis


@click.group()
def data():
    """Inspect, plan, and prepare time-series data."""


@data.command("select-entities", cls=JsonCommand)
@json_option
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), help="Input CSV file path")
@click.option(
    "--result", type=click.Path(exists=True, file_okay=False), help="Use a verified parent instead of --input."
)
@click.option("--sample-id", required=True, help="Confirmed entity column")
@click.option("--timestamp", required=True, help="Confirmed timestamp column")
@click.option("--max-entities", required=True, type=int, help="Positive whole-series cap")
@click.option("--seed", required=True, type=int, help="Unsigned 64-bit ranking seed")
@click.option("--output", required=True, type=click.Path(), help="New result directory, only when selection is needed")
def select_entities(input_path, result, sample_id, timestamp, max_entities, seed, output):
    """Select whole series in source order, preserving verified readings and lineage."""
    from .result_payloads import collect_selection

    def action():
        from ..data_protocols.temporal.entity_selection import select_entities as select
        from .derived_input import resolve_input

        if (input_path is None) == (result is None):
            raise click.UsageError("Supply exactly one of --input and --result.")
        refs = {}
        if result is not None:
            key = explicit_result_kind(result, click.UsageError("Supply a supported parent result."))
            refs[key] = result
        path = resolve_input(input_path, **refs)
        claim(output)
        value = select(
            path, output, sample_id_col=sample_id, timestamp_col=timestamp, max_entities=max_entities, seed=seed, **refs
        )
        return collect_selection(value, path)

    emit_json_result(action)


def _verify_result(result, seconds):
    from ai4ts.data_protocols.tabular.merge import _inspect_merge_receipt
    from ai4ts.data_protocols.tabular.reshape_results import inspect_reshape_result
    from ai4ts.data_protocols.temporal.results import inspect_temporal_result

    kind = explicit_result_kind(
        Path(result).absolute(),
        click.UsageError(
            f"{result} does not provide a readable, supported result.json from data compose, select-entities, temporal run, reshape or merge."
        ),
    )
    verify = {
        "temporal_result": inspect_temporal_result,
        "reshape_result": inspect_reshape_result,
        "merge_result": _inspect_merge_receipt,
    }[kind]
    from .resource_options import validate_worker_seconds

    validate_worker_seconds(seconds, "inspect")
    return verify(result, timeout=seconds)


@data.command()
@click.argument("file", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--result",
    type=click.Path(file_okay=False),
    help="Verify a composition, selection, temporal, reshape or merge result instead.",
)
@click.option("--seconds", default=30.0, type=float, show_default=True, help="Time limit for verifying --result.")
@click.option("--all-columns", is_flag=True, help="Show every column instead of a preview.")
@click.option("--sample-id", help="Confirmed entity column")
@click.option("--timestamp", help="Confirmed timestamp column")
@record_option
def inspect(file, result, seconds, all_columns, sample_id, timestamp):
    """Report columns, inferred types, and missing cells in a CSV, or verify a derived result."""
    # Confirmed roles refine the column account of a raw CSV and of a verified result alike.
    roles = {key: val for key, val in (("sample_id_col", sample_id), ("timestamp_col", timestamp)) if val}
    if result is not None:
        if file is not None:
            raise click.UsageError("Inspect either a CSV FILE or a --result directory, not both.")
        return emit_json_result(lambda: inspect_result(result, lambda: _verify_result(result, seconds), roles))
    if file is None:
        raise click.UsageError("Supply a CSV FILE, or --result DIR to verify a derived result.")
    reference = {"temporal_result": None, "reshape_result": None, "merge_result": None}
    try:
        handoff = resolve_handoff(file, reference)
    except (OSError, ValueError) as error:
        raise as_click(error) from error
    if chosen := next((path for path in reference.values() if path is not None), None):
        # A saved result's data.csv is inspected exactly as --result DIR, with the notice.
        verify = partial(_verify_result, chosen, seconds)
        discovered = Path(chosen).absolute()  # a discovered result, not a path the caller gave
        return emit_json_result(lambda: dict(inspect_result(chosen, verify, roles, discovered), **handoff))
    from ai4ts.data_protocols.contracts.constants import CLAF_TARGET_SYMBOL, COL_NAME_SAMPLE_ID, COL_NAME_TIMESTAMP
    from ai4ts.data_protocols.contracts.csv_records import workbook_refusal
    from ai4ts.data_protocols.preparation.ingestion_plans import _inspect_csv

    try:
        suffix = Path(file).suffix
        if suffix.lower() in (".xlsx", ".xlsm", ".xls", ".ods"):
            raise workbook_refusal()
        if suffix.lower() != ".csv":
            raise stated(
                ValueError(f"Unsupported file extension: {suffix}"), "Pass a .csv file.", requires_approval=False
            )
        with cli_diagnostics():
            facts, frame = bound_raw(file, partial(_inspect_csv, file, roles=roles))
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        raise click.ClickException(f"Inspection failed: {shown(error)}") from error

    rows, columns = frame.shape
    counts = frame.isna().sum()
    total = int(counts.sum())
    targets = [column for column in frame.columns if CLAF_TARGET_SYMBOL in column]

    if summary_requested():
        value = {
            "status": "success",
            "path": file,
            "rows": rows,
            "columns": columns,
            "missing_cells": total,
            "targets": targets,
            "column_details": [
                {"name": name, "dtype": str(dtype), "missing": int(missing)}
                for name, dtype, missing in islice(
                    zip(frame.columns, frame.dtypes, counts), None if all_columns else MAX_ITEMS
                )
            ],
        }
        return emit_json_result(lambda: collect_raw(describe(value, facts["column_account"]), file, facts, frame))
    click.echo(f"Dataset: {file}")
    click.echo(f"  Rows          : {rows}")
    click.echo(f"  Columns       : {columns}")
    click.echo(f"  Has SAMPLE_ID : {COL_NAME_SAMPLE_ID in frame.columns}")
    click.echo(f"  Has TIMESTAMP : {COL_NAME_TIMESTAMP in frame.columns}")
    click.echo(f"  Has targets   : {bool(targets)}")
    if targets:
        click.echo(f"  Target cols   : {', '.join(targets if all_columns else targets[:MAX_ITEMS])}")
    click.echo(f"  Missing cells : {total}/{frame.size} ({total / frame.size:.2%}) across all columns")

    click.echo("\nColumn Details")
    click.echo(f"  {'Column':<30} {'Inferred dtype':<15} {'Non-null':<10} Missing")
    display_columns = zip(frame.columns, frame.dtypes, counts)
    for name, dtype, missing in islice(display_columns, None if all_columns else MAX_ITEMS):
        click.echo(f"  {name:<30} {dtype!s:<15} {rows - missing:<10} {missing}/{rows} ({missing / rows:.2%})")
    for name, candidate in islice(facts["candidates"].items(), None if all_columns else MAX_ITEMS):
        click.echo(f"  {name}: {candidate['role']}. {candidate['reason']}")
    for question in facts["column_account"]["questions"]:
        click.echo(f"  {question}")
    if not all_columns and columns > MAX_ITEMS:
        click.echo(f"  All columns: ai4ts-cli data inspect {quote(file)} --all-columns")


@data.command()
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", type=click.Path(), default=None, help="Output file path.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["csv", "npy"], case_sensitive=False),
    default=None,
    help="Target format (auto-detected from input if omitted).",
)
@click.option(
    "--mode",
    type=click.Choice(["table", "samples"]),
    help="Required dimensions of an NPY or NPZ array: 2D table or 3D samples. A CSV is always a 2D table.",
)
@click.option("--key", help="Array key to extract for NPZ input.")
@cli_diagnostics()
def convert(file, output, fmt, mode, key):
    """Convert CSV and NPY data or extract a selected NPZ array to NPY."""
    source = Path(file)
    ext = source.suffix.lower()
    fmt = fmt or ("npy" if ext in (".csv", ".npz") else "csv")
    if (ext, fmt) not in ((".csv", "npy"), (".npy", "csv"), (".npz", "npy")):
        raise click.UsageError(
            "Supported conversions: CSV to NPY, NPY to CSV, and NPZ to NPY. Use --format npy for CSV/NPZ or --format csv for NPY."
        )
    if ext == ".npz" and key is None:
        raise click.UsageError("NPZ extraction requires --key.")
    if ext != ".npz" and key is not None:
        raise click.BadParameter("Only supported for NPZ extraction. Remove --key for this file.", param_hint="--key")
    if ext == ".csv" and mode == "samples":
        raise click.BadParameter(
            "A CSV converts as a 2D table. For 3D samples, plan the source with ai4ts-cli data plan and prepare it "
            "with pypots-cli data prepare.",
            param_hint="--mode",
        )

    from ..derived_sources import refuse_saved_result

    try:
        refuse_saved_result(file, "original_source")
    except (OSError, ValueError) as error:
        raise as_click(error) from error
    out_path = output or str(source.with_suffix(f".{fmt}"))
    if fmt == "npy" and not out_path.endswith(".npy"):
        out_path += ".npy"
    try:
        from ..file_conversion import convert_file

        shape = convert_file(
            source,
            out_path,
            fmt,
            mode=mode,
            key=key,
        )
    except ImportError as error:
        raise classified(
            click.ClickException(
                f"Conversion dependencies unavailable: {error}. Use the AI4TS environment with NumPy and pandas."
            ),
            "ENVIRONMENT",
        ) from error
    except Exception as error:
        raise click.ClickException(f"Conversion failed: {shown(error)}") from error

    if publish({"path": str(out_path), "format": fmt, "shape": list(shape)}):
        return
    click.echo(f"Converted to {out_path}")
    if fmt == "npy":
        click.echo(f"  Shape: {shape}")


@data.command("export-tsfm", cls=JsonCommand)
@json_option
@click.option(
    "--input", "input_path", required=True, type=click.Path(exists=True, dir_okay=False), help="Input CSV file path"
)
@click.option(
    "--future",
    type=click.Path(exists=True, dir_okay=False),
    help="CSV file with future timestamps and any known future covariates",
)
@click.option("--sample-id", help="Entity column. Omit for a single series with no entity column.")
@click.option("--timestamp", required=True, help="Confirmed timestamp column")
@click.option("--features", required=True, help="Comma-separated ordered context features, including targets.")
@click.option("--targets", required=True, help="Comma-separated ordered target features.")
@click.option("--n-pred-steps", required=True, type=int, help="Forecast horizon as a positive number of steps")
@click.option("--frequency", help="Pandas offset alias or fixed duration, inferred from history if omitted.")
@click.option(
    "--covariates", type=click.Path(exists=True, dir_okay=False), help="JSON declaration of forecast covariates"
)
@click.option(
    "--output",
    required=True,
    type=click.Path(file_okay=False),
    help="New directory for context.csv, future.csv and manifest.json",
)
def export_tsfm(
    input_path, future, sample_id, timestamp, features, targets, n_pred_steps, frequency, covariates, output
):
    """Export raw-scale forecast context, future inputs, and a manifest."""

    def action():
        from ai4ts.data_protocols.temporal.sources import declaration

        from ..data_protocols import export_tsfm_frames
        from ..data_protocols.contracts.entries import Clarification, asked
        from ..data_protocols.preparation.covariates import valid_horizon
        from ..derived_sources import input_result
        from .derived_input import require_derived_bytes

        notices = []
        for option, path in (("--input", input_path), ("--future", future)):
            if path is not None and (found := input_result(path)) is not None:
                require_derived_bytes(*found)  # a changed result is refused before it is parsed
                notices.append(
                    f"Read {option} as the saved result in {found[0]}, verified, with its recorded readings."
                )

        if not valid_horizon(n_pred_steps):
            raise refusal(
                click.UsageError("n_pred_steps must be a positive integer"),
                "RESOURCE_OPTIONS_INVALID",
                variant="rerun",
                details={"option": "--n-pred-steps", "actual": n_pred_steps, "minimum": 1},
            )
        claim(output)
        try:
            manifest = export_tsfm_frames(
                input_path,
                output,
                sample_id_col=sample_id,
                timestamp_col=timestamp,
                feature_columns=features.split(","),
                target_features=targets.split(","),
                n_pred_steps=n_pred_steps,
                covariates=declaration(covariates) if covariates is not None else None,
                future_csv=future,
                frequency=frequency,
            )
        except Clarification as error:
            collect_export({"status": "needs_clarification"})
            return {"status": "needs_clarification", "unresolved": [str(error)], **asked(error), "notices": notices}
        manifest = collect_export(manifest)
        return {**manifest, "notices": notices} if notices else manifest

    root = Path(output)
    emit_json_result(
        action,
        files={"manifest": root / "manifest.json", "context": root / "context.csv", "future": root / "future.csv"},
    )


data.add_command(data_profile)
data.add_command(data_plan)
data.add_command(data_plan_summary)
data.add_command(time_basis)
data.add_command(temporal)
data.add_command(compose)
data.add_command(reshape)
data.add_command(merge)
