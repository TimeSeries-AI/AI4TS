"""Bounded, provider-free CSV ingestion plans; no fitting or tensor preparation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import errno
from pathlib import Path

import numpy as np
import pandas as pd

from ai4ts.refusals import refusal

from ...refusals import stated
from ..contracts import entries
from ..contracts.csv_records import csv_header as csv_header
from ..contracts.csv_records import csv_records as csv_records
from ..contracts.entries import PlanNotReady, blocked, pending, require
from ..contracts.fingerprints import content_sha256 as content_sha256
from ..contracts.limits import (
    MAX_CSV_BYTES,
    MAX_SOURCE_CELLS,
    REDUCE_SOURCE,
    REDUCE_TIME_INPUT,
    enforce_limit,
    temporal_limit_remedy,
)
from ..profiling.column_account import COMPOSE_TIME_COMMAND as COMPOSE_TIME_COMMAND
from ..profiling.column_account import account_columns
from ..temporal import formats
from . import values as value_readings
from .forecast_windows import (
    clock_offsets,
    series_without_windows,
    validate_window_phase,
    validate_window_stride,
)
from .ingestion_preview import (
    INDEPENDENT as INDEPENDENT,
)
from .ingestion_preview import (
    _descriptors as _descriptors,
)
from .ingestion_preview import (
    _groups as _groups,
)
from .ingestion_preview import (
    _mapping_digest as _mapping_digest,
)
from .ingestion_preview import (
    _preview as _preview,
)
from .ingestion_preview import (
    registry_mapping_sha256 as registry_mapping_sha256,
)
from .ingestion_preview import (
    render_ingestion_preview as render_ingestion_preview,
)
from .ingestion_preview import (
    verify_prepared_plan as verify_prepared_plan,
)
from .registry import file_sha256
from .sampling import _sampling as _sampling
from .sampling import _steps as _steps
from .source_data import read_source
from .source_splits import (
    UNTRAINED,
    is_shared_split,
    kept_rows,
    settle_untrained,
    split_source_rows,
    validate_source_split,
)
from .window_preparation import _determine_strategy

TASKS = ("imputation", "classification", "forecasting", "clustering", "anomaly_detection", "representation")


DATE_PARTS = ("year", "month", "day", "hour", "minute", "second")
CALENDAR_DAYS = "dates without a time of day, read as calendar days"


def inspect_csv(
    csv_path,
    *,
    date_parts=True,
    max_bytes=None,
    _cell_remedy=REDUCE_SOURCE,
    _legacy=False,
    _roles=None,
    _composition=None,
    _task=None,
    _run="compose",
    _readings=None,
    _result=False,
    _duplicate_policy=None,
):
    """Inspect a UTF-8 wide CSV and return bounded role evidence without confirming it.

    Parameters
    ----------
    csv_path : str or Path
        Unmodified source CSV.
    date_parts : bool
        Include date-part evidence. Saved ingestion plans retain their original candidate vocabulary.
    max_bytes : int or None
        Optional stricter bound for consumers with a separate snapshot budget.

    Returns
    -------
    dict
        Source identity, candidate roles, and evidence. Candidates are not consent.
    """
    facts, _ = _inspect_csv(
        csv_path,
        date_parts=date_parts,
        max_bytes=max_bytes,
        cell_remedy=_cell_remedy,
        legacy=_legacy,
        roles=_roles,
        composition=_composition,
        task=_task,
        run=_run,
        readings=_readings,
        result=_result,
        duplicate_policy=_duplicate_policy,
    )
    return facts


def _inspect_csv(
    csv_path,
    *,
    date_parts=True,
    max_bytes=None,
    cell_remedy=REDUCE_SOURCE,
    legacy=False,
    roles=None,
    composition=None,
    task=None,
    run="compose",
    readings=None,
    result=False,
    duplicate_policy=None,
):
    path = Path(csv_path)
    try:
        size = path.stat().st_size
        byte_limit = MAX_CSV_BYTES if max_bytes is None else min(MAX_CSV_BYTES, max_bytes)
        enforce_limit(size, byte_limit, "CSV input", "bytes", REDUCE_SOURCE, budget="csv_bytes")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            columns = csv_header(reader)
            n = 0
            for n, _ in enumerate(csv_records(reader, len(columns)), 1):
                enforce_limit(
                    n * len(columns), MAX_SOURCE_CELLS, "CSV source", "cells", cell_remedy, budget="source_cells"
                )
        if not n:
            raise refusal(
                ValueError("CSV must contain data"),
                "CSV_ROWS_MISSING",
                variant="rerun",
                details={"row_count": 0},
                message="The source has no observations.",
            )
        frame = pd.read_csv(path)
        facts = {"sha256": file_sha256(path), "bytes": size, "rows": n, "columns": columns}
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise refusal(
            error,
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
            message="The supplied CSV cannot be parsed.",
        )
    except OSError as error:
        if isinstance(error, (FileNotFoundError, IsADirectoryError)):
            raise
        if not isinstance(error, PermissionError) and not path.is_file():
            raise
        details = {"path": path.name}
        if name := errno.errorcode.get(error.errno):
            details["error"] = name
        raise refusal(
            error,
            "FILE_INACCESSIBLE",
            variant="restore_access",
            details=details,
            message="The existing file cannot be opened or read.",
        )
    if legacy:
        facts["candidates"] = _legacy_candidates(frame, columns, date_parts)
    else:
        account = account_columns(
            path,
            frame,
            roles=roles,
            composition=composition,
            task=task,
            run=run,
            readings=readings,
            result=result,
            duplicate_policy=duplicate_policy,
        )
        facts["column_account"] = account
        facts["candidates"] = {
            name: {"role": item["role"], "reason": item["reason"]} for name, item in account["columns"].items()
        }
    return facts, frame


def _legacy_candidates(frame, columns, date_parts):
    """Reproduce the candidate snapshot in saved plans from earlier releases."""
    candidates = {}
    for column in columns:
        name = column.casefold()
        numeric = pd.api.types.is_numeric_dtype(frame[column])
        if name in ("sample_id", "device_id", "sensor_id", "id", "sensor_number", "sensor_no"):
            role, reason = "sample_id_col", "identifier name; confirm independent sample versus continuous entity"
        elif name in ("timestamp", "time", "datetime", "date"):
            role, reason = "timestamp_col", "time name; confirm format and sampling meaning"
        elif date_parts and name in DATE_PARTS and pd.api.types.is_integer_dtype(frame[column]):
            role, reason = (
                "date_part",
                f"integer date part; compose a timestamp with {COMPOSE_TIME_COMMAND}",
            )
        elif "claf_target" in name or name in ("label", "class", "target", "status", "anomaly"):
            role, reason = "label_or_target", "possible task truth; confirm meaning before selecting features"
        elif numeric and (frame[column].nunique() == len(frame) and frame[column].is_monotonic_increasing):
            role, reason = "feature_or_index", "unique increasing numbers may be a row index"
        elif numeric and set(frame[column].dropna().unique()).issubset({0, 1}):
            role, reason = "feature_or_label", "binary values may be a label"
        elif numeric:
            role, reason = "feature_cols", "numeric observation candidate; explicit feature selection required"
        else:
            role, reason = "passthrough", "not a numeric feature; preserve without encoding"
        candidates[column] = {"role": role, "reason": reason}
    return candidates


SPLIT_LABELS = {
    "entity": "hold whole entities out: how well does it work for new entities",
    "chronological": "the same cutoff times for every series: training never sees a period that is tested",
    "row_order": "rows of one series in their order, without a clock",
    "entity_chronological": "cut each series over its own time: one may train on a period in which another is tested",
}


def _options_invalid(message, check, **details):
    """A plan option that cannot apply to this request, whatever the data hold (PLAN_OPTIONS_INVALID)."""
    return refusal(ValueError(message), "PLAN_OPTIONS_INVALID", variant=check, details={"check": check, **details})


def _refuse_text_features(account, frame, roles, task, targets, categorical):
    """Refuse a declared feature that holds text no reading turns into numbers, naming the column and the fix.

    A forecasting input with repeated text is asked about instead (CATEGORICAL_INPUT_UNDECLARED); a target, an input
    of another task, or free text cannot be a numeric feature. A column with a candidate reading is asked about too.
    """
    columns = account["columns"]
    for name in (roles or {}).get("feature_cols") or ():
        if name not in frame or pd.api.types.is_numeric_dtype(frame[name]) or name in categorical:
            continue
        if name in account["value_rules"] or frame[name].isna().all():
            continue
        target = task == "forecasting" and name in (targets or ())
        asked = task == "forecasting" and not target and "categorical" in columns.get(name, {}).get("evidence", {})
        if asked:
            continue
        value_readings.refuse_words(name, frame[name])
        raise refusal(
            ValueError(
                f"Feature {name!r} holds text, and "
                + (
                    "a forecast target is numeric."
                    if target
                    else f"{task} reads numeric features."
                    if task != "forecasting"
                    else "only repeated text values can be a declared categorical covariate."
                )
            ),
            "ARRAY_VALUES_INVALID",
            variant="text_target" if target else "text_feature",
            details={"check": "numeric", "column": name, "dtype": str(frame[name].dtype)},
            message="A declared numeric feature holds text.",
        )


def create_ingestion_plan(
    csv_path,
    task,
    roles=None,
    split_policy=None,
    window_size=None,
    horizon=None,
    targets=None,
    n_clusters=None,
    clustering_model="VaDER",
    anomaly_rate=None,
    allow_irregular=False,
    seed=2024,
    missing_rate=0.1,
    confirmed_by=None,
    temporal_result=None,
    reshape_result=None,
    time_selection=None,
    merge_result=None,
    covariates=None,
    window_stride=None,
    window_phase=None,
    timezone=None,
    untrained_series=None,
    *,
    rows_are_time=False,
    _description=None,
):
    """Create a content-bound CSV plan without fitting, masking or preparing tensors.

    Parameters
    ----------
    csv_path : str or Path
        Source wide CSV; never modified.
    task : str
        Explicit task from ``TASKS``.
    roles : dict or None
        Confirmed sample/time/label roles and ordered feature columns.
    split_policy : str or None
        Explicit evaluation intent: entity, chronological, row_order or entity_chronological. chronological cuts
        several series at the same times; entity_chronological cuts each at its own. For a source
        without a clock, only row_order also declares that rows stand in for time; the others need ``rows_are_time``.
    window_size, horizon : int, str or None
        Positive observation counts or exact durations (e.g. ``24h``).
    targets : list of str or None
        Ordered forecast feature subset.
    n_clusters : int or None
        Confirmed cluster count.
    clustering_model : str
        VaDER or CRLI.
    anomaly_rate : float or None
        Confirmed validation calibration rate.
    allow_irregular : bool
        Explicit observation-index interpretation.
    seed : int
        Reproducible split and missingness seed.
    missing_rate : float
        Input artificial missingness rate; actual mask counts are not previewed.
    confirmed_by : dict or None
        Field-level references to supplied declarations, not authentication.
    temporal_result : str, dict or None
        Explicit verified derived-source reference; inherits exact split rows.
    reshape_result : str, dict or None
        Verified long-to-wide source/roles/units; a new split intent is required.
    time_selection : dict or None
        Opt-in source-bound time representation; only this path creates version 2.
    merge_result : str, dict or None
        Unique verified merge parent; requires a new explicit evaluation intent.
    covariates : dict or None
        Forecast declarations used to bind and budget model input columns.
    window_stride : int or None
        Forecast start interval in observations within each entity and role. Full
        also keeps the final unknown-future origin. Defaults to 1.
    window_phase : {"split", "aligned"} or None
        Start each role at its first row ("split", the default), or align starts
        across roles and, by their clock, across series ("aligned").
    timezone : {"UTC"} or None
        Declares a naive clock UTC, as every later reader of the plan reads it. A naive clock in another zone is
        composed in that zone first.
    untrained_series : {"test-only", "leave-out"} or None
        Use of the series without a training window in a chronological split of several series. Asked when needed.
    rows_are_time : bool
        Declares that rows are in time order at a regular interval, without a clock: positions stand in for time in
        the split, the windows and the bootstrap. Recorded only when declared. A composition that declared it passes
        it on.

    Returns
    -------
    dict
        Ready, needs_clarification or blocked plan with a finite JSON digest.
    """
    request = {
        "task": task,
        "roles": roles,
        "split_policy": split_policy,
        "window_size": window_size,
        "horizon": horizon,
        "targets": targets,
        "n_clusters": n_clusters,
        "clustering_model": clustering_model,
        "anomaly_rate": anomaly_rate,
        "allow_irregular": allow_irregular,
        "seed": seed,
        "missing_rate": missing_rate,
        "confirmed_by": confirmed_by,
    }
    if covariates is not None:
        request["covariates"] = covariates
    if timezone is not None:
        request["timezone"] = timezone
    if rows_are_time:
        request["rows_are_time"] = rows_are_time
    stride = 1 if window_stride is None else window_stride
    if window_stride is not None and (task != "forecasting" or type(stride) is not int or stride != 1):
        request["window_stride"] = window_stride
    phase = "split" if window_phase is None else window_phase
    if window_phase is not None and (task != "forecasting" or phase != "split"):
        request["window_phase"] = window_phase
    if untrained_series is not None:
        request["untrained_series"] = untrained_series
    if time_selection is not None:
        from ..temporal.selection import create_time_selection_plan

        return create_time_selection_plan(
            csv_path,
            time_selection,
            dict(
                request,
                temporal_result=temporal_result,
                reshape_result=reshape_result,
                **({"merge_result": merge_result} if merge_result is not None else {}),
            ),
            _description=_description,
        )
    plan = {"version": 1, "status": "needs_clarification", "request": request, "unresolved": [], "errors": []}
    try:
        if rows_are_time is not True and rows_are_time is not False:
            raise ValueError("rows_are_time is a declaration, true or false")
        if rows_are_time and (roles or {}).get("timestamp_col"):
            raise _options_invalid(
                "Rows stand in for time only without a clock: omit --rows-are-time or --timestamp", "rows_are_time"
            )
        if window_stride is not None and task != "forecasting":
            raise ValueError("window_stride is only supported for forecasting")
        validate_window_stride(task, stride)
        if window_phase is not None and task != "forecasting":
            raise ValueError("window_phase is only supported for forecasting")
        validate_window_phase(task, phase)
        if untrained_series not in (None, *UNTRAINED):
            raise _options_invalid("Use --untrained-series test-only or leave-out", "untrained_series")
        plan["source"], frame = _inspect_csv(
            csv_path,
            date_parts=False,
            legacy=True,
            cell_remedy=temporal_limit_remedy(REDUCE_TIME_INPUT, temporal_result),
        )
        derived = None
        if sum(ref is not None for ref in (temporal_result, reshape_result, merge_result)) > 1:
            raise ValueError("Choose one top-level derived reference")
        if any(ref is not None for ref in (temporal_result, reshape_result, merge_result)):
            from ..temporal.time_basis import _derived

            key = (
                "merge_result"
                if merge_result is not None
                else "temporal_result"
                if temporal_result is not None
                else "reshape_result"
            )
            derived = _derived(csv_path, roles, temporal_result, reshape_result, merge_result)
            roles = derived["roles"]
            if (
                _description is not None
                and roles
                and not roles.get("sample_id_col")
                and (entity := derived.get("role_hints", {}).get("sample_id_col"))
            ):
                roles = dict(roles, sample_id_col=entity)
                request["roles"] = roles
            request[key] = derived["reference"]
            plan[key] = derived["reference"]
            if derived["feature_semantics"]:
                plan["feature_semantics"] = derived["feature_semantics"]
            if derived["split"]:
                if split_policy is not None and split_policy != derived["split"]["policy"]:
                    raise refusal(
                        ValueError("Inherited split policy override conflict"),
                        "PLAN_OVERRIDE_MISMATCH",
                        variant="inherit",
                        message="The current split_policy differs from the verified declaration.",
                        details={"check": "split", "field": "split_policy"},
                    )
                split_policy = derived["split"]["policy"]
        # A composition that declared rows to stand in for time passes it on; naming a clock against it was refused.
        composition = (derived or {}).get("composition") or {}
        rows_are_time = rows_are_time or bool(composition.get("rows_are_time"))
        calendar_days = bool(composition.get("calendar_days"))
        categorical = []
        if covariates is not None:
            from .forecast_inputs import categorical_columns

            categorical = categorical_columns(covariates)
        # A plan never reads a column it uses by a rule nobody was asked about, whoever calls it and on replay.
        account = account_columns(
            csv_path,
            frame,
            roles=roles,
            composition=(derived or {}).get("composition"),
            task=task,
            # Only a row_order split declares that rows stand in for time, and only for a source without a clock.
            row_order=split_policy == "row_order",
            planning=True,
            result=derived is not None,
            rows_are_time=rows_are_time,
            categorical_inputs=categorical,
        )
        if _description is not None:
            _description["column_account"] = account
        # A declared feature no reading or declaration can make numeric is refused before anything is asked about it.
        _refuse_text_features(account, frame, roles, task, targets, categorical)
        pending(plan, account["questions"], account["decisions"])
        if task not in TASKS:
            raise ValueError("Unsupported task")
        if covariates is not None and task != "forecasting":
            raise _options_invalid("Covariate declarations require forecasting", "covariates")
        if type(seed) is not int or type(allow_irregular) is not bool or not 0 <= missing_rate < 1:
            raise ValueError("Invalid seed, time interpretation or missing rate")
        if roles is None or not roles.get("feature_cols"):
            require(
                plan,
                "ROLES_UNDECLARED",
                "Confirm sample/entity, time, ordered feature and label/target roles; see column candidates",
                "Roles decide which columns are measurements, which identify series and which are the label.",
                target="--features",
                answer={"supply": "features", "value_type": "string"},
            )
        if split_policy is None:
            require(
                plan,
                "SPLIT_POLICY_UNDECLARED",
                "Confirm independent/new-entity evaluation versus the same entities' future",
                "The split decides whether evaluation measures new entities or the future of the same entities.",
                target="--split-policy",
                choices=[
                    entries.option(policy, label=label, set={"split_policy": policy})
                    for policy, label in SPLIT_LABELS.items()
                ],
            )
        if task in ("forecasting", "anomaly_detection") and window_size is None:
            require(
                plan,
                "WINDOW_UNDECLARED",
                "Confirm history/window length",
                "The window length decides how much history each sample sees.",
                target="--window-size",
                answer={"supply": "window_size", "value_type": "integer"},
            )
        if task == "forecasting" and (horizon is None or not targets):
            # One recorded text for both declarations, as before; each open declaration is its own question.
            plan["unresolved"].append("Confirm horizon and ordered forecast targets")
            asked = plan.setdefault("questions", [])
            if horizon is None:
                asked.append(
                    entries.ask(
                        "HORIZON_UNDECLARED",
                        "Confirm the forecast horizon",
                        "The horizon decides how far ahead every forecast is scored.",
                        target="--n-pred-steps",
                        answer={"supply": "n_pred_steps", "value_type": "integer"},
                    )
                )
            if not targets:
                asked.append(
                    entries.ask(
                        "TARGETS_UNDECLARED",
                        "Confirm the ordered forecast targets",
                        "The targets decide which features are forecast and scored, in order.",
                        target="--target-features",
                        answer={"supply": "target_features", "value_type": "string"},
                    )
                )
        if task == "clustering" and (type(n_clusters) is not int or n_clusters < 2):
            require(
                plan,
                "CLUSTER_COUNT_UNDECLARED",
                "Confirm cluster count >=2",
                "The cluster count decides how the series are partitioned.",
                target="--n-clusters",
                answer={"supply": "n_clusters", "value_type": "integer"},
            )
        if task == "anomaly_detection" and anomaly_rate is None:
            require(
                plan,
                "ANOMALY_RATE_UNDECLARED",
                "Confirm validation calibration anomaly_rate",
                "The anomaly rate calibrates the detection threshold on validation data.",
                target="--anomaly-rate",
                answer={"supply": "anomaly_rate", "value_type": "number"},
            )
        if plan["unresolved"]:
            plan["sha256"] = content_sha256(plan)
            return plan
        if roles.get("timestamp_col") in frame:
            # Every later reader of this plan's clock reads it as UTC: a naive clock must be declared so.
            formats.utc_clock(frame[roles["timestamp_col"]], roles["timestamp_col"], timezone, command="data plan")
            calendar_days |= timezone is None and formats.calendar_days(frame[roles["timestamp_col"]])
        source, profile = read_source(csv_path, task, roles, allow_irregular, categorical)
        roles = {
            k: getattr(profile.schema_mapping, k)
            for k in ("sample_id_col", "timestamp_col", "label_col", "feature_cols")
        }
        if task in INDEPENDENT and not roles["sample_id_col"]:
            raise refusal(
                ValueError("Independent samples require confirmed sample identifiers, not continuous stream windows"),
                "SAMPLE_DEPENDENCE_MISSING",
                variant="choice",
                details={"field": "sample_id"},
            )
        if task == "classification" and not roles["label_col"]:
            require(
                plan,
                "ROLES_UNDECLARED",
                "Classification requires a confirmed sample label",
                "Each independent sample must have its actual target separate from measurement features.",
                target="--label",
                answer={"supply": "label", "value_type": "string"},
            )
            plan["sha256"] = content_sha256(plan)
            return plan
        if task == "forecasting" and (
            roles["label_col"]
            or not targets
            or len(set(targets)) != len(targets)
            or not set(targets).issubset(roles["feature_cols"])
        ):
            raise stated(
                ValueError("Forecast targets must be an ordered numeric feature subset, not a label"),
                "Use --target-features with unique numeric columns from --features and omit --label.",
                requires_approval=False,
            )
        if clustering_model not in ("VaDER", "CRLI"):
            raise ValueError("Unsupported clustering model")
        if task == "anomaly_detection" and (not np.isfinite(anomaly_rate) or not 0 < anomaly_rate < 1):
            raise stated(
                ValueError("anomaly_rate must be in (0,1)"),
                "Use --anomaly-rate with a confirmed rate strictly between 0 and 1.",
                requires_approval=False,
            )
        sampling = _sampling(source, roles)
        split = (
            derived["split"]
            if derived and derived["split"]
            else split_source_rows(
                csv_path, roles, seed, allow_irregular, policy=split_policy, categorical_columns=categorical
            )
        )
        validate_source_split(source, roles, split, task, split["rows"]["train"], strict=True)
        training = source.loc[source.index.isin(split["rows"]["train"])]
        if not roles["timestamp_col"]:
            for option, value in (
                ("window_size", window_size),
                ("horizon", horizon if task == "forecasting" else None),
            ):
                if isinstance(value, str) and not value.isdecimal():
                    # Without a clock, steps count rows: no duration can be converted into them.
                    raise _options_invalid(
                        f"{option} {value!r} is a duration, and the plan has no clock: declare it in observations",
                        "duration",
                    )
        lengths = [len(g) for _, g in _groups(training, roles)]
        length = (
            _steps(window_size, sampling, allow_irregular, _description=_description)
            if window_size is not None
            else (max(lengths) if task in INDEPENDENT else _determine_strategy(lengths, False, None)[1])
        )
        steps = _steps(horizon, sampling, allow_irregular, _description=_description) if task == "forecasting" else None
        if task in INDEPENDENT and roles["label_col"]:
            from .task_state import _labels

            labels = _labels(source, roles["sample_id_col"], roles["label_col"])
            if task in ("classification", "representation"):
                train_ids = {sid for sid, _ in _groups(training, roles)}
                known = {labels[sid] for sid in train_ids}
                if set(labels.values()) - known:
                    raise refusal(
                        ValueError("Unknown training class in validation/test"),
                        "TRAINING_CLASS_MISSING",
                        variant="choice",
                        details={
                            "role": "val/test",
                            "classes": [
                                r for r in sorted(map(str, set(labels.values()) - known))[:20] if len(str(r)) <= 128
                            ],
                            "classes_total": len(set(labels.values()) - known),
                        },
                    )
        if task == "anomaly_detection" and roles["label_col"]:
            truth = pd.to_numeric(source[roles["label_col"]].replace("", np.nan), errors="raise")
            if not truth.dropna().isin([0, 1]).all():
                raise ValueError("Anomaly truth must be point labels 0/1 or unavailable")
        parameters = {
            "window_size": length,
            "horizon": steps,
            "targets": targets,
            "n_clusters": n_clusters,
            "clustering_model": clustering_model,
            "anomaly_rate": anomaly_rate,
            "seed": seed,
            "missing_rate": missing_rate,
            "allow_irregular": allow_irregular,
        }
        if stride != 1:
            parameters["window_stride"] = stride
        if phase != "split":
            parameters["window_phase"] = phase
        if covariates is not None:
            from ..metadata.feature_semantics import resolve_covariates
            from .forecast_inputs import input_layout

            resolved = resolve_covariates(covariates, roles["feature_cols"], targets)
            layout = input_layout(roles["feature_cols"], targets, resolved)
            if length < steps and any(name != source_col and target is None for name, source_col, target in layout):
                raise ValueError("A lead window must be at least as long as the forecast horizon")
            parameters["input_features"] = [name for name, _, _ in layout]
        if task == "forecasting" and is_shared_split(split):
            untrained = series_without_windows(
                _groups(source, roles),
                set(split["rows"]["train"]),
                length,
                steps,
                stride,
                phase,
                clock_offsets(phase, source, roles),
            )
            split = settle_untrained(source, roles["sample_id_col"], split, untrained, untrained_series)
            if "left_out" in split:
                validate_source_split(source, roles, split, task, split["rows"]["train"], strict=True)
                source = kept_rows(source, split)
        elif untrained_series is not None:
            raise _options_invalid(
                "--untrained-series applies to a chronological forecasting plan of several series", "untrained_series"
            )
        fitted = source.loc[source.index.isin(split["rows"]["train"])]
        numeric = fitted[[name for name in roles["feature_cols"] if name not in categorical]]
        if empty := [name for name in numeric if numeric[name].isna().all()]:
            listed = [name for name in empty[:20] if len(name) <= 256]
            shown = [*map(repr, listed)]
            advice = ""
            if more := len(empty) - len(listed):
                shown.append(f"{more} more columns")
                advice = " Check every numeric column against the training rows."
            raise refusal(
                ValueError(f"No value in the training rows: {', '.join(shown)}.{advice}"),
                "SPLIT_SUPPORT_TOO_SHORT",
                variant="empty_column",
                details={
                    "role": "train",
                    "measured": 0,
                    "minimum": 1,
                    "unit": "values",
                    "columns": listed,
                    "columns_total": len(empty),
                },
            )
        plan.update(
            roles=roles,
            parameters=parameters,
            split=split,
            sampling=sampling,
            time_basis="regular_timestamp" if roles["timestamp_col"] and not allow_irregular else "observation_index",
            window_policy=(
                "whole_sample_padding"
                if task in INDEPENDENT
                else f"forecast_stride_{stride}"
                if task == "forecasting"
                else "non_overlapping_padding"
            ),
            confirmation=dict(
                confirmed_by or {"roles": "explicit declaration", "split_policy": "explicit evaluation intent"},
                # Written only when declared, so a plan made without it keeps its bytes.
                **({"time": "rows declared to stand in for time"} if rows_are_time else {}),
                **({"time": CALENDAR_DAYS} if calendar_days else {}),
            ),
            preview=_preview(source, roles, task, parameters, split, plan.get("temporal_result")),
            status="ready",
        )
    except entries.Clarification as error:
        pending(plan, [str(error)], error.questions)
    except (ValueError, TypeError, KeyError, UnicodeError, pd.errors.ParserError) as error:
        blocked(plan, error)
    plan["sha256"] = content_sha256(plan)
    return plan


def reads_calendar_days(plan):
    """Whether PLAN reads the source's clock as calendar days, which are written without a time of day."""
    return plan.get("confirmation", {}).get("time") == CALENDAR_DAYS


def plan_clock(csv_path, plan):
    """Each source row's entity and clock under a ready PLAN, as every reader of the plan reads them.

    Returns ``(frame, offsets)``: the frame holds the plan's entity column as text, never pandas' guess of a type,
    and its clock column as UTC instants, in source order. A naive clock is read as UTC only as the plan declared
    it. ``offsets`` is the UTC offset each timestamp was written with, for display, or None without a clock.
    """
    roles = plan["roles"]
    entity, clock = roles.get("sample_id_col"), roles.get("timestamp_col")
    columns = [column for column in (entity, clock) if column]
    if not columns:
        return pd.DataFrame(index=range(plan["source"]["rows"])), None
    frame = pd.read_csv(csv_path, usecols=columns, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not clock:
        return frame, None
    text = frame[clock]
    formats.utc_clock(text, clock, (plan.get("request") or {}).get("timezone"), command="data plan")
    frame[clock] = formats.instants(text)
    return frame, formats.written_offsets(text)


def validate_ingestion_plan(plan, csv_path):
    """Recompute a ready plan from the actual source; a hash alone is insufficient."""
    if (
        not isinstance(plan, dict)
        or "schema" in plan
        or type(plan.get("version")) is not int
        or plan["version"] not in (1, 2)
    ):
        raise refusal(
            ValueError("Plan must be a supported ready plan with no unresolved semantics"),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            message="The supplied plan does not describe the requested operation or a supported plan kind.",
            details={"expected_kind": "ingestion"},
        )
    if plan.get("status") != "ready":
        raise PlanNotReady(plan, "preparation")
    data = {k: v for k, v in plan.items() if k not in ("sha256", "execution_identity")}
    if plan.get("sha256") != content_sha256(data):
        raise refusal(
            ValueError("Plan content fingerprint mismatch"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The ingestion plan differs from its recorded content or replay.",
            details={"plan_kind": "ingestion", "path": "plan.json", "check": "digest"},
        )
    actual = create_ingestion_plan(csv_path, **plan["request"])
    if actual != {k: v for k, v in plan.items() if k != "execution_identity"}:
        # The seal excludes execution_identity, which a confirmed run may add; it was checked above.
        sealed = dict(data, sha256=plan["sha256"])
        entries.refuse_replay(actual, "ingestion", sealed, [((plan.get("source") or {}).get("sha256"), csv_path)])
        raise refusal(
            ValueError("Plan/source/roles/split/window preview mismatch; generate a new plan"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The ingestion plan differs from its recorded content or replay.",
            details={"plan_kind": "ingestion", "path": "plan.json", "check": "replay"},
        )
    return plan
