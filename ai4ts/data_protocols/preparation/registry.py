"""
Window registry for tracking how original time series samples are sliced into
fixed-length windows during data preparation.

The registry enables exact reconstruction: after model inference on fixed-length
windows, the registry maps each window back to its original sample and position,
allowing padding to be stripped and windows to be reassembled in order.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, asdict, dataclass, field, fields
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from ai4ts.refusals import refusal


def _string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _comparable_ids(entries):
    """Sample IDs are all text or all numbers, so outputs can be ordered by them."""

    def kind(value):
        if isinstance(value, str):
            return "text"
        return "number" if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) else None

    kinds = {kind(entry["original_sample_id"]) for entry in entries}
    return None not in kinds and len(kinds) <= 1


def _entry_shape(entry):
    """Field types and step order a consumer relies on; NumPy scalars from an in-memory registry are accepted."""
    return (
        all(_integer(entry.get(key, 0)) for key in ("window_id", "start_step", "end_step", "pad_length"))
        and 0 <= entry["start_step"] < entry["end_step"]
        and isinstance(entry.get("is_padded", False), (bool, np.bool_))
        and not isinstance(entry["original_sample_id"], (dict, list))
        # A NaN sample id never equals itself, so its window would silently drop out of the reconstruction.
        and entry["original_sample_id"] == entry["original_sample_id"]
        and all(
            isinstance(entry.get(key, []), list) and all(_integer(item) for item in entry.get(key, []))
            for key in ("row_indices", "target_row_indices")
        )
        and (entry.get("forecast_origin") is None or _integer(entry["forecast_origin"]))
    )


@dataclass
class WindowEntry:
    """A single window's mapping back to its source sample.

    Attributes
    ----------
    window_id : int
        Index of this window in the output 3D array (axis 0).
    original_sample_id : Any
        The SAMPLE_ID value from the original CSV data.
    start_step : int
        The starting timestep index within the original sample.
    end_step : int
        The ending timestep index (exclusive) within the original sample.
    is_padded : bool
        Whether this window required NaN padding at the end.
    pad_length : int
        Number of NaN-padded timesteps at the tail of this window.
    """

    window_id: int
    original_sample_id: Any
    start_step: int
    end_step: int
    is_padded: bool = False
    pad_length: int = 0
    row_indices: list[int] = field(default_factory=list)
    target_row_indices: list[int] = field(default_factory=list)
    forecast_origin: int | None = None

    @property
    def actual_length(self) -> int:
        """Number of real (non-padded) timesteps in this window."""
        return self.end_step - self.start_step


@dataclass
class WindowRegistry:
    """Collection of window-to-sample mappings for a prepared dataset.

    The registry is the key to reversing the windowing transformation.
    It records exactly how each fixed-length window was carved from
    the original variable-length samples.

    Attributes
    ----------
    entries : list[WindowEntry]
        One entry per window in the output tensor.
    window_size : int
        The fixed window size (n_steps in the output tensor).
    n_features : int
        Number of features per timestep.
    task_type : str
        The task type used during preparation.
    strategy : str
        The windowing strategy: "pad_only" (classification) or
        "sliding_window" (non-classification with long/variable data) or
        "direct" (uniform length ≤ threshold).
    """

    entries: list[WindowEntry] = field(default_factory=list)
    window_size: int = 0
    n_features: int = 0
    task_type: str = ""
    strategy: str = "direct"
    format_version: int = 1
    source_sha256: str = ""
    source_row_count: int = 0
    columns: list[str] = field(default_factory=list)
    column_roles: dict[str, Any] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    ordering: str = "row_order"
    split_info: dict[str, Any] = field(default_factory=dict)
    preprocessing: str | None = None
    scaler_sha256: str = ""
    task_state_sha256: str = ""
    target_features: list[str] = field(default_factory=list)
    n_pred_steps: int = 0
    feature_semantics: dict | None = None
    feature_semantics_sha256: str = ""
    covariates: dict | None = None
    covariates_sha256: str = ""
    window_stride: int = 1
    window_phase: str = "split"

    def add(self, entry: WindowEntry) -> None:
        """Add a window entry to the registry."""
        self.entries.append(entry)

    @property
    def n_windows(self) -> int:
        """Total number of windows in the registry."""
        return len(self.entries)

    @property
    def original_sample_ids(self) -> list:
        """Unique original sample IDs in order of first appearance."""
        seen = set()
        result = []
        for e in self.entries:
            if e.original_sample_id not in seen:
                seen.add(e.original_sample_id)
                result.append(e.original_sample_id)
        return result

    def get_entries_for_sample(self, sample_id: Any) -> list[WindowEntry]:
        """Get all window entries belonging to a given original sample, sorted by start_step."""
        entries = [e for e in self.entries if e.original_sample_id == sample_id]
        entries.sort(key=lambda e: e.start_step)
        return entries

    def to_dict(self) -> dict:
        """Serialize to a plain dict for JSON storage."""
        result = {
            "window_size": self.window_size,
            "n_features": self.n_features,
            "task_type": self.task_type,
            "strategy": self.strategy,
            "format_version": self.format_version,
            "source_sha256": self.source_sha256,
            "source_row_count": self.source_row_count,
            "columns": self.columns,
            "column_roles": self.column_roles,
            "feature_columns": self.feature_columns,
            "ordering": self.ordering,
            "split_info": self.split_info,
            "entries": [
                {
                    k: v
                    for k, v in asdict(e).items()
                    if self.task_type == "forecasting" or k not in ("target_row_indices", "forecast_origin")
                }
                for e in self.entries
            ],
        }
        if self.preprocessing:
            result.update(preprocessing=self.preprocessing, scaler_sha256=self.scaler_sha256)
        if self.task_state_sha256:
            result["task_state_sha256"] = self.task_state_sha256
        if self.task_type == "forecasting":
            result.update(target_features=self.target_features, n_pred_steps=self.n_pred_steps)
        self.validate_semantics()
        if self.window_stride != 1:
            result["window_stride"] = self.window_stride
        if self.window_phase != "split":
            result["window_phase"] = self.window_phase
        if self.feature_semantics is not None:
            result.update(
                feature_semantics=self.feature_semantics, feature_semantics_sha256=self.feature_semantics_sha256
            )
        if self.covariates is not None:
            result.update(covariates=self.covariates, covariates_sha256=self.covariates_sha256)
        return result

    def to_json(self, path: str | Path) -> None:
        """Save registry to a JSON file."""
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_serializer)

    @classmethod
    def from_dict(cls, d: dict) -> WindowRegistry:
        """Reconstruct from a plain dict."""
        entry_fields = {item.name for item in fields(WindowEntry)}
        required = {
            item.name for item in fields(WindowEntry) if item.default is MISSING and item.default_factory is MISSING
        }
        if (
            not isinstance(d, dict)
            or not {"window_size", "n_features"} <= d.keys()
            or not all(_integer(d[key]) and d[key] >= 0 for key in ("window_size", "n_features"))
            or not isinstance(d.get("column_roles", {}), dict)
            or not _string_list(d.get("column_roles", {}).get("feature_cols", []))
            or not all(_string_list(d.get(key, [])) for key in ("columns", "feature_columns", "target_features"))
            or not isinstance(d.get("entries", []), list)
            or any(
                not isinstance(entry, dict) or not required <= entry.keys() <= entry_fields or not _entry_shape(entry)
                for entry in d.get("entries", [])
            )
            # Each window id indexes one prediction window: producers number them 0..n-1.
            or sorted(entry["window_id"] for entry in d.get("entries", [])) != list(range(len(d.get("entries", []))))
            or not _comparable_ids(d.get("entries", []))
        ):
            raise refusal(
                ValueError("Invalid registry structure"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "structure"},
            )
        reg = cls(
            window_size=d["window_size"],
            n_features=d["n_features"],
            task_type=d.get("task_type", ""),
            strategy=d.get("strategy", "direct"),
            **{
                k: d[k]
                for k in (
                    "format_version",
                    "source_sha256",
                    "source_row_count",
                    "columns",
                    "column_roles",
                    "feature_columns",
                    "ordering",
                    "split_info",
                    "preprocessing",
                    "scaler_sha256",
                    "task_state_sha256",
                    "target_features",
                    "n_pred_steps",
                    "window_stride",
                    "window_phase",
                    "feature_semantics",
                    "feature_semantics_sha256",
                    "covariates",
                    "covariates_sha256",
                )
                if k in d
            },
        )
        if reg.format_version not in (1, 2):
            raise refusal(
                ValueError(f"Unsupported registry format: {reg.format_version}"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "format_version"},
            )
        if reg.preprocessing not in (None, "standard-v1") or bool(reg.preprocessing) != bool(reg.scaler_sha256):
            raise refusal(
                ValueError("Invalid registry preprocessing binding"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "preprocessing"},
            )
        if ("feature_semantics" in d or "feature_semantics_sha256" in d) and (
            d.get("feature_semantics") is None or not d.get("feature_semantics_sha256")
        ):
            raise refusal(
                ValueError("Incomplete registry feature semantics"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "feature_semantics"},
            )
        if ("covariates" in d or "covariates_sha256" in d) and d.get("covariates") is None:
            raise refusal(
                ValueError("Incomplete registry covariate binding"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "covariates"},
            )
        for entry_dict in d.get("entries", []):
            reg.add(WindowEntry(**entry_dict))
        reg.validate_semantics()
        return reg

    @classmethod
    def from_json(cls, path: str | Path) -> WindowRegistry:
        """Load registry from a JSON file."""
        path = Path(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise refusal(
                error, "DECLARATION_INVALID", variant="recover", details={"field": "registry", "check": "decode"}
            )
        return cls.from_dict(d)

    def fingerprint(self) -> str:
        """Return a stable SHA-256 of the registry's semantic contents."""
        payload = json.dumps(self.to_dict(), sort_keys=True, default=_json_serializer).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def prediction_binding(self) -> dict:
        """Return metadata required to bind a prediction to this registry."""
        result = {
            "registry_sha256": self.fingerprint(),
            "source_sha256": self.source_sha256,
            "feature_columns": self.feature_columns,
        }
        if self.preprocessing:
            result.update(preprocessing=self.preprocessing, scaler_sha256=self.scaler_sha256)
        if self.task_state_sha256:
            result.update(task=self.task_type, task_state_sha256=self.task_state_sha256)
        if self.task_type == "forecasting":
            result.update(target_features=self.target_features, n_pred_steps=self.n_pred_steps)
        if self.feature_semantics is not None:
            result["feature_semantics_sha256"] = self.feature_semantics_sha256
        return result

    def validate_semantics(self) -> None:
        """Check optional units and covariates while preserving legacy registry identities."""
        from ..metadata.feature_semantics import validate_covariate_binding, validate_semantic_binding
        from .forecast_windows import validate_window_phase, validate_window_stride

        validate_window_stride(self.task_type, self.window_stride)
        validate_window_phase(self.task_type, self.window_phase)
        features = self.feature_columns
        if self.task_type == "forecasting":
            features = self.column_roles.get("feature_cols", features)
        validate_semantic_binding(
            self.feature_semantics, self.feature_semantics_sha256 or None, features, self.source_sha256
        )
        if self.covariates is not None or self.covariates_sha256:
            if self.task_type != "forecasting":
                raise refusal(
                    ValueError("Covariate declarations require forecasting"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "task"},
                )
            try:
                validate_covariate_binding(self.covariates, self.covariates_sha256, features, self.target_features)
            except ValueError as error:
                if getattr(error, "reason", None) != "FEATURE_SEMANTICS_MISMATCH":
                    raise
                raise refusal(
                    error,
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": error.details["check"]},
                )

    def validate_task_binding(self, source_csv, binding, task_state) -> None:
        """Check split-aware source, training state, and task-specific positions."""
        from .forecast_inputs import categorical_columns
        from .forecast_windows import clock_offsets, forecast_starts, phase_position
        from .scaling import state_sha256
        from .task_state import validate_task_state

        validate_task_state(task_state, self.task_type)
        source_features = task_state["roles"]["feature_cols"]
        if (
            self.format_version != 2
            or file_sha256(source_csv) != self.source_sha256
            or binding != self.prediction_binding()
            or state_sha256(task_state) != self.task_state_sha256
            or task_state["roles"] != self.column_roles
            or task_state["window_size"] != self.window_size
            or self.n_features != len(self.feature_columns)
            or self.feature_columns != task_state.get("input_features", source_features)
        ):
            raise refusal(
                ValueError("Task prediction/source/state/registry binding mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "task_binding"},
            )
        if self.preprocessing and state_sha256(task_state["scaler_state"]) != self.scaler_sha256:
            raise refusal(
                ValueError("Task scaler/registry binding mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "scaler"},
            )
        if self.covariates is not None or task_state.get("covariates") is not None:
            from ..metadata.feature_semantics import resolve_covariates

            saved_covariates = task_state.get("covariates")
            if saved_covariates is None:
                saved_covariates = resolve_covariates(None, source_features, self.target_features)
            if self.covariates != saved_covariates:
                raise refusal(
                    ValueError("Task covariate/registry binding mismatch"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "covariates"},
                )
        if task_state.get("feature_semantics") is not None:
            from ..metadata.feature_semantics import prepare_feature_semantics

            if self.feature_semantics is None:
                raise refusal(
                    ValueError("Registry is missing declared training units"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "feature_semantics"},
                )
            prepare_feature_semantics(
                self.feature_semantics["units"], source_features, self.source_sha256, task_state["feature_semantics"]
            )
        selected = set(self.split_info.get("rows", {}).get(self.split_info.get("role"), range(self.source_row_count)))
        from .source_data import read_source
        from .source_splits import is_shared_split, kept_rows

        categorical = categorical_columns(task_state.get("covariates")) if "input_features" in task_state else []
        source, _ = read_source(source_csv, self.task_type, self.column_roles, True, categorical)
        source = kept_rows(source, self.split_info)
        offsets = clock_offsets(self.window_phase, source, self.column_roles)
        id_col = self.column_roles["sample_id_col"]
        original_groups = (
            {sid: list(g.index) for sid, g in source.groupby(id_col, sort=True)} if id_col else {0: list(source.index)}
        )
        source = source.loc[source.index.isin(selected)]
        groups = (
            {sid: list(g.index) for sid, g in source.groupby(id_col, sort=True)} if id_col else {0: list(source.index)}
        )
        if self.task_type == "forecasting":
            full = self.split_info.get("role") == "full"
            minimum = self.window_size + (0 if full else self.n_pred_steps)
            positions = {row: i for rows in original_groups.values() for i, row in enumerate(rows)}
            expected = [
                (sid, start, start + self.window_size)
                for sid, rows in groups.items()
                if rows
                for start in forecast_starts(
                    len(rows),
                    self.window_size,
                    self.n_pred_steps,
                    self.window_stride,
                    full,
                    phase_position(self.window_phase, rows, positions, offsets.get(sid, 0)),
                )
            ]
            actual = [(e.original_sample_id, e.start_step, e.end_step) for e in self.entries]
            short = not is_shared_split(self.split_info) or full
            short = short and any(len(rows) < minimum for rows in groups.values())
            if not expected or short or actual != expected:
                raise refusal(
                    ValueError("Invalid forecast window stride or coverage"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "forecast_window_coverage"},
                )
        seen, samples = set(), set()
        for i, e in enumerate(self.entries):
            rows = groups.get(e.original_sample_id, [])
            if (
                e.window_id != i
                or not 0 < e.actual_length <= self.window_size
                or len(e.row_indices) != e.actual_length
                or len(set(e.row_indices)) != len(e.row_indices)
                or e.pad_length != self.window_size - e.actual_length
                or e.is_padded != bool(e.pad_length)
                or not set(e.row_indices).issubset(selected)
            ):
                raise refusal(
                    ValueError("Invalid task input window coverage"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "window_coverage"},
                )
            if e.row_indices != rows[e.start_step : e.end_step]:
                raise refusal(
                    ValueError("Task window/sample/source position mismatch"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "source_positions"},
                )
            if self.task_type in ("classification", "clustering", "anomaly_detection", "representation"):
                if (
                    self.task_type != "anomaly_detection" and samples.intersection([e.original_sample_id])
                ) or seen.intersection(e.row_indices):
                    raise refusal(
                        ValueError("Duplicate classification sample/rows"),
                        "DECLARATION_INVALID",
                        variant="recover",
                        details={"field": "registry", "check": "duplicate_sample_rows"},
                    )
                samples.add(e.original_sample_id)
                seen.update(e.row_indices)
            else:
                if (
                    self.n_pred_steps != task_state["n_pred_steps"]
                    or self.target_features != task_state["target_features"]
                    or len(e.target_row_indices) not in (0, self.n_pred_steps)
                    or not set(e.target_row_indices).issubset(selected)
                    or set(e.target_row_indices).intersection(e.row_indices)
                    or e.forecast_origin != positions[e.row_indices[-1]]
                    or e.target_row_indices != rows[e.end_step : e.end_step + self.n_pred_steps]
                ):
                    raise refusal(
                        ValueError("Invalid future target coverage"),
                        "DECLARATION_INVALID",
                        variant="recover",
                        details={"field": "registry", "check": "future_target_coverage"},
                    )
        if (
            self.task_type in ("classification", "clustering", "anomaly_detection", "representation")
            and seen != selected
        ):
            raise refusal(
                ValueError("Classification rows must be covered exactly once"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "row_coverage"},
            )

    def validate_binding(self, predictions: np.ndarray, source_csv: str | Path, binding: dict) -> None:
        """Validate a complete semantic prediction before any CSV is written.

        Parameters
        ----------
        predictions : np.ndarray
            Output tensor in registry window and feature order.
        source_csv : str or Path
            Unmodified source snapshot.
        binding : dict
            Metadata saved with the predictions.
        """
        if self.format_version != 2 or not self.source_sha256 or not self.columns:
            raise refusal(
                ValueError("Semantic export requires a version 2 source-aware registry"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "format_version"},
            )
        if file_sha256(source_csv) != self.source_sha256 or binding != self.prediction_binding():
            raise refusal(
                ValueError("Prediction/source/registry binding mismatch"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "prediction_binding"},
            )
        if predictions.shape != (self.n_windows, self.window_size, self.n_features):
            raise refusal(
                ValueError("Prediction shape does not match registry"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "prediction_shape"},
            )
        if len(self.feature_columns) != self.n_features or len(set(self.feature_columns)) != self.n_features:
            raise refusal(
                ValueError("Invalid registry feature order"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "feature_order"},
            )
        rows = []
        for i, entry in enumerate(self.entries):
            if (
                entry.window_id != i
                or not 0 < entry.actual_length <= self.window_size
                or entry.pad_length != self.window_size - entry.actual_length
                or entry.is_padded != bool(entry.pad_length)
                or len(entry.row_indices) != entry.actual_length
            ):
                raise refusal(
                    ValueError("Invalid window coverage or padding"),
                    "DECLARATION_INVALID",
                    variant="recover",
                    details={"field": "registry", "check": "window_coverage"},
                )
            rows.extend(entry.row_indices)
        if sorted(rows) != list(range(self.source_row_count)):
            raise refusal(
                ValueError("Source rows must be covered exactly once"),
                "DECLARATION_INVALID",
                variant="recover",
                details={"field": "registry", "check": "row_coverage"},
            )


def file_sha256(path: str | Path) -> str:
    """Hash a local file without loading it entirely into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_serializer(obj: Any) -> Any:
    """JSON serializer for numpy types and other non-standard types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
