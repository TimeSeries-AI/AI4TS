"""Display of results and the temporal preparation step; recoveries are stated where refusals are raised."""

from pathlib import Path
from shlex import join, quote


def temporal_preparation_argv(step, params):
    """Display the historical terminal example only; live machine guidance comes from the plan producer."""
    if not isinstance(step, dict) or step.get("operation") != "temporal":
        return None
    # The temporal planner supports raw input, reshape and merge lineage.
    # A second temporal transformation requires a new verified plan.
    if params.get("temporal_result") or not any(
        params.get(key) for key in ("reshape_result", "merge_result", "input_path")
    ):
        return None
    args = ["ai4ts-cli", "data", "temporal", "plan", "--mode", step["mode"]]
    for key in ("reshape_result", "merge_result", "input_path"):
        if params.get(key):
            args.extend(["--input" if key == "input_path" else "--result", params[key]])
            break
    for key in ("sample_id", "timestamp", "label", "features"):
        if params.get(key):
            args.extend(["--" + key.replace("_", "-"), params[key]])
    if step.get("timezone"):
        args.extend(["--timezone", step["timezone"]])
    grid = step.get("grid") or {}
    for key in ("frequency", "origin", "reducers", "drop_columns"):
        value = grid.get(key)
        if value:
            if key == "reducers":
                value = ",".join(f"{name}={method}" for name, method in value.items())
            elif key == "drop_columns":
                value = ",".join(value)
            args.extend(["--" + key.replace("_", "-"), value])
    from .answers import beside

    return [*args, "--output", beside(params, "temporal-plan"), "--json"]


def presentation(result, params, *, summary=False):
    """Show each recorded error with the fix its structured entry states, retaining the saved records."""
    shown = dict(result)
    # Each error text pairs with its own stored entry by position; text is never used as an identity.
    entries = [item for item in result.get("diagnostics") or () if item.get("severity", "error") == "error"]
    if result.get("errors") and len(entries) == len(result["errors"]):
        shown["errors"] = [
            f"{text.rstrip('. ')}. {item['fix']}"
            if item.get("fix") and item["fix"] not in text and item.get("reason") != "RESOURCE_LIMIT_EXCEEDED"
            else text
            for text, item in zip(result["errors"], entries, strict=True)
        ]
    if result.get("partial_evidence") and result.get("error"):
        log = Path(result["partial_evidence"]) / "worker.stderr.log"
        if log.is_file():
            shown["error"] += f" Inspect worker diagnostics in {quote(str(log))}."
    if (
        result.get("error")
        and shown["error"] == result["error"]
        and (params.get("result_path") or (params.get("analysis") and not result.get("analysis")))
    ):
        path = quote(str(params.get("result_path") or params["analysis"]))
        shown["error"] += f" Inspect the manifest, source bindings and files in {path} against this check."
    if result.get("analysis") and result.get("error"):
        log = Path(result["analysis"]) / "compute.stderr.log"
        if log.is_file():
            shown["error"] += f" Inspect worker diagnostics in {quote(str(log))}."
    if summary and result.get("next_step"):
        argv = temporal_preparation_argv(result["next_step"], params)
        if argv:
            planned = argv[argv.index("--output") + 1]
            shown["next_steps"] = [
                join(argv),
                (
                    f"ai4ts-cli data temporal run --input SOURCE_CSV --plan {quote(planned + '/plan.json')} "
                    "--output NEW_RESULT_DIR --json"
                ),
                "ai4ts-cli data inspect --result NEW_RESULT_DIR --json",
                "After verification, pass --result NEW_RESULT_DIR and the saved --time-selection to data plan.",
            ]
    return shown
