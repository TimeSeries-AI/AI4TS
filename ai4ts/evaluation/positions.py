"""Plan-bound raw forecast positions and truth."""

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

from ai4ts._deprecations import warn_deprecated_import
from ai4ts.data_protocols.preparation.forecast_inputs import categorical_columns
from ai4ts.data_protocols.preparation.forecast_windows import clock_offsets
from ai4ts.data_protocols.preparation.ingestion_plans import validate_ingestion_plan
from ai4ts.data_protocols.preparation.ingestion_preview import _descriptors, _groups, registry_mapping_sha256
from ai4ts.data_protocols.preparation.registry import WindowEntry, WindowRegistry
from ai4ts.data_protocols.preparation.source_data import read_source
from ai4ts.data_protocols.temporal import formats
from ai4ts.refusals import refusal

POSITION_KEYS = ["entity", "origin_row", "horizon", "target"]
POSITION_COLUMNS = [
    "entity",
    "origin_row",
    "target_row",
    "origin_time",
    "target_time",
    "horizon",
    "target",
]


@dataclass(frozen=True)
class ForecastPositions:
    """One ordered grid of key columns and raw truth for a held-out role."""

    registry: WindowRegistry
    frame: pd.DataFrame
    truth: np.ndarray
    mask: np.ndarray
    sha256: str


def _known_rows(plan, role):
    """The rows before the end of ROLE, also those of series that are only tested."""
    rows = plan["split"]["rows"]
    return rows["train"] + rows["val"] + rows.get("history_only", []) + (rows["test"] if role == "test" else [])


def read_forecast_source(source_path, plan, role):
    """Read source rows in the order used by the forecasting registry."""
    params, roles = plan["parameters"], plan["roles"]
    raw, _ = read_source(
        source_path,
        "forecasting",
        roles,
        params["allow_irregular"],
        categorical_columns(plan["request"].get("covariates")),
    )
    columns = [name for name in (roles["sample_id_col"], roles["timestamp_col"]) if name]
    return raw.loc[raw.index.isin(_known_rows(plan, role)), columns + params["targets"]]


def seasonal_period(plan, value):
    """Resolve a period in observation steps from the plan's regular cadence: by default a day, or a week of daily rows."""
    cadence = {entity["regular_step_seconds"] for entity in plan["sampling"]}
    step = cadence.pop() if plan["time_basis"] == "regular_timestamp" and len(cadence) == 1 else None
    if value is None:
        if step is None or 86400 % step:
            raise ValueError("Set --seasonal_period to a positive number of observation steps for this plan.")
        if step == 86400:
            return {"steps": 7, "source": "default", "value": "7d"}
        return {"steps": int(86400 / step), "source": "default", "value": "24h"}
    if value.isdecimal() and int(value) > 0:
        steps = int(value)
    else:
        try:
            multiple = pd.Timedelta(value).total_seconds() / step if step else 0
        except (ValueError, OverflowError) as error:
            raise ValueError("Use --seasonal_period 24h or a positive number of observation steps.") from error
        if step is None:
            raise ValueError(
                "For a plan without a regular interval, set --seasonal_period to positive observation steps."
            )
        if multiple <= 0 or not multiple.is_integer():
            raise ValueError(
                "Set --seasonal_period to a positive number of observation steps or an exact multiple "
                f"of the plan's regular interval ({step:g} seconds)."
            )
        steps = int(multiple)
    return {"steps": steps, "source": "user", "value": value}


def build_positions(source, plan, role):
    """Build evaluation positions directly from a ready plan, without fitting or preparing tensors."""
    if role not in ("val", "test"):
        raise ValueError("Forecast evaluation requires role 'val' or 'test'.")
    validate_ingestion_plan(plan, source)
    raw = read_forecast_source(source, plan, role)
    return positions_from_registry(raw, plan, role)


def _forecast_registry(raw, plan, role, registry=None):
    if registry is None:
        parameters, roles = plan["parameters"], plan["roles"]
        phase = parameters.get("window_phase", "split")
        # The validation prefix contains all earlier rows needed by validation origins.
        entries = _descriptors(
            _groups(raw, roles),
            set(plan["split"]["rows"][role]),
            "forecasting",
            parameters["window_size"],
            parameters["horizon"],
            False,
            parameters.get("window_stride", 1),
            phase,
            clock_offsets(phase, raw, roles),
        )
        registry = WindowRegistry(
            entries=[
                WindowEntry(
                    index,
                    entry["sample_id"],
                    entry["start"],
                    entry["end"],
                    row_indices=entry["rows"],
                    target_row_indices=entry["targets"],
                    forecast_origin=entry["origin"],
                )
                for index, entry in enumerate(entries)
            ],
            column_roles=roles,
            target_features=parameters["targets"],
            n_pred_steps=parameters["horizon"],
            split_info={"role": role},
            task_type="forecasting",
        )
    if (
        registry.split_info.get("role") != role
        or registry.target_features != plan["parameters"]["targets"]
        or any(registry.column_roles[key] != plan["roles"][key] for key in ("sample_id_col", "timestamp_col"))
        or [registry.n_windows, registry.n_pred_steps, len(registry.target_features)]
        != plan["preview"][role]["X_pred_shape"]
        or registry_mapping_sha256(registry) != plan["preview"][role]["mapping_sha256"]
    ):
        raise refusal(
            ValueError(f"{role}_registry.json does not match the plan's forecast window mapping."),
            "EVALUATION_POSITIONS_MISMATCH",
            variant="bound",
            details={"check": "forecast_registry"},
        )
    return registry


def positions_from_registry(raw, plan, role, registry=None):
    """Build positions from loaded source rows and check alignment against the plan."""
    if role not in ("val", "test") or plan["request"]["task"] != "forecasting":
        raise ValueError("Forecast evaluation requires a forecasting plan and role 'val' or 'test'.")
    registry = _forecast_registry(raw, plan, role, registry)
    return build_registry_positions(raw, registry)


def forecast_bootstrap_grid(source, plan, *, raw=None, registry=None):
    """Return the common test-origin indices and span using ordering metadata."""
    from .bootstrap import read_time_metadata, time_grid

    if raw is None:
        raw = read_time_metadata(source, plan)
        raw = raw.loc[raw.index.isin(_known_rows(plan, "test"))]
    registry = _forecast_registry(raw, plan, "test", registry)
    stride = plan["parameters"].get("window_stride", 1)
    if time_column := plan["roles"]["timestamp_col"]:
        step = None
        if plan["time_basis"] == "regular_timestamp":
            cadence = {entry["regular_step_seconds"] for entry in plan["sampling"]}
            if len(cadence) == 1 and None not in cadence:
                step = cadence.pop() * stride
        return time_grid(raw.loc[[entry.row_indices[-1] for entry in registry.entries], time_column], step)
    if len(registry.original_sample_ids) != 1:
        # Without a clock, row k of one entity is not the same moment as row k of another.
        raise refusal(
            ValueError("Shared forecast blocks require timestamps for multiple entities."),
            "DEPENDENCE_GRID_INVALID",
            variant="choice",
            details={"field": "timestamp"},
        )
    indices = np.array([entry.forecast_origin for entry in registry.entries])
    indices = (indices - indices.min()) // stride
    return indices, int(indices.max()) + 1


def build_registry_positions(raw, registry):
    """Build forecast truth and scoring positions from complete registry windows."""
    targets = registry.target_features
    time_col = registry.column_roles["timestamp_col"]
    shape = (registry.n_windows, registry.n_pred_steps, len(targets))
    if any(
        entry.window_id != index or len(entry.target_row_indices) != registry.n_pred_steps
        for index, entry in enumerate(registry.entries)
    ):
        raise refusal(
            ValueError("The forecast registry contains unknown future rows. Use complete held-out windows."),
            "FORECAST_WINDOWS_MISSING",
            variant="choice",
            details={"horizon": registry.n_pred_steps},
            message="The forecast registry lacks complete held-out windows.",
        )
    truth = np.empty(shape)
    metadata = []
    for entry in registry.entries:
        origin_row = entry.row_indices[-1]
        target_rows = entry.target_row_indices
        truth[entry.window_id] = raw.loc[target_rows, targets].to_numpy()
        origin_time = raw.at[origin_row, time_col] if time_col else None
        for h, target_row in enumerate(target_rows, 1):
            target_time = raw.at[target_row, time_col] if time_col else None
            for target in targets:
                metadata.append(
                    (
                        entry.original_sample_id,
                        origin_row,
                        target_row,
                        origin_time,
                        target_time,
                        h,
                        target,
                    )
                )

    mask = np.isfinite(truth)
    if not mask.any():
        raise refusal(
            ValueError("No scorable forecast targets. Generate a plan with observed held-out truth."),
            "FORECAST_WINDOWS_MISSING",
            variant="choice",
            details={"horizon": registry.n_pred_steps},
            message="No forecast targets have observed held-out truth.",
        )
    frame = pd.DataFrame.from_records(metadata, columns=POSITION_COLUMNS)
    if frame.duplicated(POSITION_KEYS).any():
        raise refusal(
            ValueError("Duplicate forecast evaluation positions."),
            "EVALUATION_POSITIONS_MISMATCH",
            variant="bound",
            details={"check": "duplicate_positions"},
        )
    if time_col:
        origin = formats.instants(frame["origin_time"])
        target = formats.instants(frame["target_time"])
        frame["horizon_seconds"] = (target - origin).dt.total_seconds()
    frame["truth"] = np.where(mask, truth, np.nan).ravel()
    digest = sha256(frame.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    return ForecastPositions(registry, frame, truth, mask, digest)


def __getattr__(name):
    if name == "_positions":
        warn_deprecated_import(f"{__name__}.{name}", "ai4ts.evaluation.positions.build_registry_positions")
        return build_registry_positions
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
