"""Size and artifact contracts for explicit machine-readable CLI output."""

import json
from itertools import islice
from pathlib import Path
from shlex import join
from tempfile import mkdtemp

from .guidance import presentation

SUMMARY_SCHEMA = "ai4ts-cli-summary-v1"
MAX_STDOUT_BYTES = 8192
MAX_ITEMS = 12
MAX_TEXT_BYTES = 1536


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _compact(value, depth=0):
    if isinstance(value, str):
        data = value.encode("utf-8")
        if len(data) > MAX_TEXT_BYTES:
            return data[: MAX_TEXT_BYTES - 3].decode("utf-8", errors="ignore") + "…", True
    elif isinstance(value, (dict, list)):
        if depth >= 7:
            return type(value)(), bool(value)
        if isinstance(value, list):
            items = [_compact(item, depth + 1) for item in islice(value, MAX_ITEMS)]
            return [item for item, _ in items], len(value) > MAX_ITEMS or any(cut for _, cut in items)
        selected = {}
        truncated = len(value) > MAX_ITEMS
        for key, item in islice(value.items(), MAX_ITEMS):
            if len(key.encode("utf-8")) > MAX_TEXT_BYTES:
                truncated = True
                continue
            selected[key], cut = _compact(item, depth + 1)
            truncated |= cut
        return selected, truncated
    return value, False


def _artifact(path):
    from ai4ts.data_protocols.preparation.registry import file_sha256

    path = Path(path).absolute()
    return {"path": str(path), "sha256": file_sha256(path)}


def _artifacts(result, files):
    paths = dict(files or {})
    for key in ("plan", "preview", "data", "report"):
        if isinstance(result.get(key), str):
            paths[key] = result[key]
    if result.get("result"):
        root = Path(result["result"])
        paths["result"] = root / "result.json"
        paths.setdefault("data", root / "data.csv")
    if result.get("analysis"):
        paths["analysis"] = Path(result["analysis"]) / "analysis.json"
        paths["results"] = Path(result["analysis"]) / "results.json"
    if result.get("export"):
        paths["view"] = Path(result["export"]) / "view.json"
    return {key: _artifact(path) for key, path in paths.items() if Path(path).is_file()}


def inspection_argv(result, command):
    """Construct the next read-only inspection from known command and result fields."""
    args = None
    if command == ["data", "plan"] and result.get("plan"):
        args = ["data", "plan-summary", "--plan", result["plan"]]
    elif result.get("result") and command[:1] == ["data"] and command[-1] == "run":
        args = ["data", "inspect", "--result", result["result"]]  # one inspection verifies every result kind
    elif result.get("analysis") and command == ["analyze", "run"] and result["status"] != "failed":
        args = ["analyze", "inspect", "--analysis", result["analysis"]]
    return ["ai4ts-cli", *args, "--json"] if args else None


def next_steps(result, command):
    """Legacy display only: the machine contract never parses these strings."""
    if result.get("next_steps"):
        return result["next_steps"]
    steps = [result["next_step"]] if result.get("next_step") else []
    if argv := inspection_argv(result, command):
        steps.append(join(argv))
    return steps


def summarize(result, command, project=None, detail_output=None, files=None, params=None, uncut=False):
    """The machine presentation of RESULT. UNCUT keeps every value whole for tsa-cli/1, where only the shared core
    compacts stdout (round 8 §3); legacy records are written by the same rules either way."""
    artifacts = _artifacts(result, files)
    original = presentation(result, params or {}, summary=not uncut)
    original["errors"] = original.get("errors") or ([original["error"]] if original.get("error") else [])
    original.setdefault("notices", [])
    if uncut:
        # The TSA envelope gets typed actions from its producer, not a hypothetical display path.
        # A record below still writes the original object, including any historical display hints.
        original.pop("next_steps", None)
    else:
        original["next_steps"] = next_steps(original, command)
    value = project(original) if project else original

    if detail_output or project:
        artifacts["detail"] = _write_detail(result, detail_output)

    reply = {"summary_schema": SUMMARY_SCHEMA, "status": result["status"], "artifacts": artifacts, "truncated": []}
    identity = [key for key in ("semantic_version", "producer") if key in value]
    order = ("errors", "notices", "next_steps", "unresolved", *identity, "column_account", "column_accounts", *value)
    for key in order:
        if key in reply or key not in value:
            continue
        # Signed selections and executable commands must be complete when included.
        item, cut = (
            (value[key], False)
            if key in ("time_selection", "next_steps", "column_account", "column_accounts")
            else _compact(value[key])
        )
        reply[key] = item
        if len(encode(reply).encode("utf-8")) + 512 >= MAX_STDOUT_BYTES:
            reply.pop(key)
            if key in ("errors", "notices", "next_steps"):
                reply[key] = []
            cut = True
        if cut:
            reply["truncated"].append(key)

    # Inspection facts can be larger than their saved manifests.
    if (
        reply["truncated"]
        and "detail" not in artifacts
        and (
            not artifacts
            or {"column_account", "column_accounts"} & set(reply["truncated"])
            or (command and command[-1] == "inspect" and "view" not in artifacts)
        )
    ):
        artifacts["detail"] = _write_detail(result)

    if uncut:
        whole = {"summary_schema": SUMMARY_SCHEMA, "status": result["status"], "artifacts": artifacts, "truncated": []}
        whole.update((key, value[key]) for key in order if key in value and key not in whole)
        return encode(whole)

    if len(encode(reply).encode("utf-8")) >= MAX_STDOUT_BYTES:
        # Keep full paths and diagnostics retrievable even for unusually deep output paths.
        detail = _write_detail({"result": result, "artifacts": artifacts})
        reply = {
            "summary_schema": SUMMARY_SCHEMA,
            "status": result["status"],
            "errors": [],
            "notices": [],
            "next_steps": [],
            "artifacts": {"detail": detail},
            "truncated": ["summary"],
        }
    return encode(reply)


def _write_detail(result, path=None):
    from ai4ts.data_protocols.temporal.artifacts import write_json

    path = path or Path(mkdtemp(prefix="ai4ts-cli-")) / "detail.json"
    record = result if "schema" in result else {"schema": "ai4ts-cli-detail-v1", **result}
    write_json(path, record)
    return _artifact(path)
