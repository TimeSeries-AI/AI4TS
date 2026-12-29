"""Source-bound two-dimensional analysis plans; no statistical backend imports."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy

import numpy as np

from ...refusals import refusal, require_record, require_typed, stated
from ..contracts import entries
from ..contracts.entries import Clarification, PlanNotReady, blocked, refuse_replay, require
from ..contracts.fingerprints import content_sha256
from ..contracts.limits import MAX_ANALYSIS_CSV_BYTES
from ..metadata.feature_semantics import prepare_feature_semantics
from ..preparation import values as value_readings
from ..preparation.ingestion_plans import SPLIT_LABELS, inspect_csv, validate_ingestion_plan
from ..preparation.registry import file_sha256
from ..preparation.source_splits import split_source_rows
from ..temporal import formats
from .analysis_source import (
    _applicability as _applicability,
)
from .analysis_source import (
    analysis_groups as analysis_groups,
)
from .analysis_source import (
    read_analysis_source as read_analysis_source,
)
from .analysis_source import (
    require_readable_clock,
)
from .analysis_source import (
    time_profile as time_profile,
)

SCHEMA = "timeseries-analysis-plan-v1"


METHODS = ("acf", "pacf", "adf", "kpss", "stl", "lombscargle")


def create_analysis_plan(
    csv_path,
    kind="diagnostics",
    roles=None,
    methods=None,
    period=None,
    period_range=None,
    scope="descriptive_all",
    scope_plan=None,
    rows=None,
    expected_frequency=None,
    time_basis=None,
    targets=None,
    split_policy=None,
    seasonal_period=None,
    candidates=None,
    feature_units=None,
    confirmation=None,
    execution_identity=None,
    temporal_result=None,
    reshape_result=None,
    merge_result=None,
    diagnostic_compute_seconds=None,
    timezone=None,
    snapshot=True,
):
    """Create a source-bound analysis preview without fitting or backend calls.

    Parameters
    ----------
    csv_path : str or Path
        Original wide CSV.
    kind : str
        ``diagnostics`` or ``forecast-baselines``.
    roles : dict or None
        Explicit source roles; None returns clarification.
    methods : list of str or None
        Requested diagnostic methods; empty means profile only.
    period : int or None
        Declared STL observation period.
    period_range : list of float or None
        Physical search period bounds, in seconds.
    scope : str
        ``descriptive_all``, train, val, or test.
    scope_plan : dict or None
        Source-bound existing ingestion plan for a selected split.
    rows : list of int or None
        Explicit original row subset, never implicit sampling.
    expected_frequency : str or None
        Declared fixed cadence for gap counting within observed span.
    time_basis : str or None
        Explicit ``observation_index`` when no time column is supplied.
    targets : list of str or None
        Ordered forecast targets.
    split_policy : str or None
        Chronological evaluation intent.
    seasonal_period : int or None
        Declared seasonal baseline period, in observations.
    candidates : list of str or None
        Fixed last-value and optional seasonal-naive names.
    feature_units : dict or None
        Explicit units or source-bound unit declaration.
    confirmation : dict or None
        Field-level declaration provenance, not authentication.
    execution_identity : dict or None
        Calling analysis implementation identity.
    temporal_result : str, dict or None
        Verified derived-source reference for units and exact inherited splits.
    reshape_result : str, dict or None
        Verified unsplit long-to-wide source reference for confirmed roles/units.
    merge_result : str, dict or None
        Unique independently verified unsplit multi-source parent.
    diagnostic_compute_seconds : int or None
        Explicit diagnostic worker budget: 60 or 120 seconds. The default
        None retains the original 60-second plan and its source-bound hash.
        Forecast-baseline budgets are not overridable.
    timezone : {"UTC"} or None
        Declares a naive clock UTC, as the analysis reads it. A naive clock in another zone is composed in that zone
        first.
    snapshot : bool
        Whether the analysis copies the source into its evidence, as ``diagnose`` and ``compare_baselines`` do; the
        copy bounds the source at the analysis snapshot size. A consumer that reads the rows in place with
        ``analysis_rows`` and keeps no copy plans with False, which is recorded, under the general CSV bound.

    Returns
    -------
    dict
        Ready, needs_clarification or blocked finite JSON plan.
    """
    request = copy.deepcopy(
        {
            "kind": kind,
            "roles": roles,
            "methods": methods,
            "period": period,
            "period_range": period_range,
            "scope": scope,
            "scope_plan": scope_plan,
            "rows": rows,
            "expected_frequency": expected_frequency,
            "time_basis": time_basis,
            "targets": targets,
            "split_policy": split_policy,
            "seasonal_period": seasonal_period,
            "candidates": candidates,
            "feature_units": feature_units,
            "confirmation": confirmation,
            "execution_identity": execution_identity,
        }
    )
    plan = {"schema": SCHEMA, "status": "needs_clarification", "request": request, "unresolved": [], "errors": []}
    try:
        # Preserve old source-bound hashes unless a bounded diagnostic budget is
        # explicitly selected. Unknown, invalid and other-kind tiers fail closed.
        if diagnostic_compute_seconds is not None:
            if kind != "diagnostics":
                raise refusal(
                    ValueError("Diagnostic compute budget applies only to diagnostics"),
                    "RESOURCE_DECLARATION_INVALID",
                    variant="correct_request",
                    details={"parameter": "diagnostic_compute_seconds", "check": "kind"},
                )
            if type(diagnostic_compute_seconds) is not int or diagnostic_compute_seconds not in (60, 120):
                raise refusal(
                    ValueError("Diagnostic compute budget must be 60 or 120 seconds"),
                    "RESOURCE_DECLARATION_INVALID",
                    variant="correct_request",
                    details={"parameter": "diagnostic_compute_seconds", "check": "tier"},
                )
            request["diagnostic_compute_seconds"] = diagnostic_compute_seconds
        if timezone is not None:
            request["timezone"] = timezone
        if snapshot is False:
            request["snapshot"] = False  # recorded only when set, so earlier plans keep their hashes
        bound = None if snapshot is False else MAX_ANALYSIS_CSV_BYTES
        plan["source"] = inspect_csv(csv_path, max_bytes=bound, _legacy=True)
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
            request[key] = derived["reference"]
            plan[key] = derived["reference"]
            if derived["split"]:
                if split_policy is not None and split_policy != derived["split"]["policy"]:
                    raise refusal(
                        ValueError("Inherited analysis split policy override conflict"),
                        "PLAN_OVERRIDE_MISMATCH",
                        variant="inherit",
                        message="The current split_policy differs from the verified declaration.",
                        details={"check": "split", "field": "split_policy"},
                    )
                split_policy = derived["split"]["policy"]
        if kind not in ("diagnostics", "forecast-baselines"):
            raise ValueError("Unsupported analysis kind")
        if roles is None:
            require(
                plan,
                "ROLES_UNDECLARED",
                "Confirm entity, time and selected feature roles; candidates are not consent",
                "Roles decide which columns are analysed, which identify series and which is the clock.",
                target="--features",
                answer={"supply": "features", "value_type": "string"},
            )
            return _seal(plan)
        features = roles.get("feature_cols")
        readings = value_readings.result_readings(features, derived.get("composition")) if derived else None
        source, roles, facts = read_analysis_source(csv_path, roles, readings=readings, max_bytes=bound)
        require_readable_clock(source, roles)
        if roles["timestamp_col"]:
            # The analysis reads its clock as UTC: a naive clock must be declared so.
            column = roles["timestamp_col"]
            formats.utc_clock(source[column], column, timezone, command="analyze plan")
        plan["roles"] = roles
        if not roles["timestamp_col"] and time_basis != "observation_index":
            require(
                plan,
                "TIME_BASIS_UNDECLARED",
                "Declare a timestamp, or declare with --rows-are-time that rows are in time order at a regular interval",
                "Without a clock, positions stand in for time and physical periods cannot be estimated.",
                target="--timestamp",
                choices=[
                    entries.option(
                        "timestamp", label="A column is the clock", supply="timestamp", value_type="string"
                    ),
                    entries.option(
                        "rows_are_time", label="Rows are in time order at a regular interval",
                        set={"rows_are_time": True},
                    ),
                ],
            )  # fmt: skip
        selected = source.index.tolist() if rows is None else rows
        if (
            not isinstance(selected, list)
            or not selected
            or any(type(i) is not int for i in selected)
            or selected != sorted(set(selected))
            or not set(selected).issubset(source.index)
        ):
            raise stated(
                ValueError("Selected source rows must be unique, ordered and in bounds"),
                "Use bounds within the source row count for --rows START:STOP.",
                requires_approval=False,
            )
        if scope != "descriptive_all":
            if scope not in ("train", "val", "test"):
                raise stated(
                    ValueError("A source-bound existing split plan is required"),
                    "Supply original source-matching ingestion --scope-plan for requested --scope.",
                    requires_approval=False,
                )
            inherited = derived["split"] if derived else None
            if scope_plan is not None:
                validate_ingestion_plan(scope_plan, csv_path)
                if roles != scope_plan["roles"]:
                    raise refusal(
                        ValueError("Analysis roles differ from the existing split plan"),
                        "PLAN_OVERRIDE_MISMATCH",
                        variant="inherit",
                        message="The current roles differs from the verified declaration.",
                        details={"check": "roles", "field": "roles"},
                    )
                if inherited and scope_plan["split"] != inherited:
                    raise stated(
                        ValueError("Explicit analysis scope conflicts with inherited partitions"),
                        "Preserve inherited partitions and pick the intended --scope.",
                        requires_approval=False,
                    )
                inherited = scope_plan["split"]
            if inherited is None:
                raise stated(
                    ValueError("A source-bound existing split plan is required"),
                    "Supply original source-matching ingestion --scope-plan for requested --scope.",
                    requires_approval=False,
                )
            allowed = set(inherited["rows"][scope])
            selected = [i for i in selected if i in allowed]
        if not selected:
            raise stated(
                ValueError("Selected analysis scope is empty"),
                "User decides whether to supply actual nonempty authorized scope or report no evidence; no expansion into held-out rows.",
                requires_approval=True,
            )
        if period is not None and (type(period) is not int or period < 2):
            raise stated(
                ValueError("Period must be an integer >= 2"),
                "Set --period to a confirmed integer of at least 2 observations.",
                requires_approval=False,
            )
        if period_range is not None and (
            len(period_range) != 2
            or any(type(v) not in (int, float) for v in period_range)
            or not np.isfinite(period_range).all()
            or not 0 < period_range[0] < period_range[1]
        ):
            raise stated(
                ValueError("Period range must be two increasing positive seconds"),
                "Pass --period-range with two increasing positive durations, for example 30min,2h if supported by the data.",
                requires_approval=False,
            )
        units = prepare_feature_semantics(
            feature_units,
            roles["feature_cols"],
            facts["sha256"],
            unit_state=derived["feature_semantics"] if derived else None,
        )
        subset = source.loc[selected]
        groups = analysis_groups(subset, roles)
        series_count = len(groups) * len(roles["feature_cols"])
        # The series and row budgets bound executed methods; a plan read in place executes none.
        if snapshot is not False:
            if series_count > 8:
                raise refusal(
                    ValueError("Analysis exceeds 8 series or 4096 rows per entity; explicitly reduce scope"),
                    "RESOURCE_LIMIT_EXCEEDED",
                    variant="scope_limit",
                    details={"limit": "analysis_series", "measured": series_count, "maximum": 8, "unit": "series"},
                )
            for _, group in groups:
                if len(group) > 4096:
                    raise refusal(
                        ValueError("Analysis exceeds 8 series or 4096 rows per entity; explicitly reduce scope"),
                        "RESOURCE_LIMIT_EXCEEDED",
                        variant="scope_limit",
                        details={
                            "limit": "analysis_rows_per_entity",
                            "measured": len(group),
                            "maximum": 4096,
                            "unit": "rows",
                        },
                    )
        plan.update(
            selected_rows=selected,
            feature_semantics=units,
            confirmation=confirmation or {"roles": "explicit declaration"},
            scope=scope,
            groups=[],
            applicability=[],
        )
        for sid, group in groups:
            temporal = time_profile(group, roles, expected_frequency)
            plan["groups"].append({"entity": str(sid), "time": temporal})
        if kind == "diagnostics":
            requested = methods or []
            if (
                not isinstance(requested, list)
                or len(set(requested)) != len(requested)
                or not set(requested).issubset(METHODS)
            ):
                raise stated(
                    ValueError("Unknown or duplicate diagnostic method"),
                    "Inspect ai4ts-cli analyze capabilities --json and pass distinct supported --methods to the same draft.",
                    requires_approval=False,
                )
            if "stl" in requested and period is None:
                require(
                    plan,
                    "STL_PERIOD_UNDECLARED",
                    "Declare the STL period in observations",
                    "The period decides which seasonal component the decomposition separates.",
                    target="--period",
                    answer={"supply": "period", "value_type": "integer"},
                )
            if "lombscargle" in requested and period_range is None:
                require(
                    plan,
                    "PERIOD_RANGE_UNDECLARED",
                    "Declare physical period search bounds in seconds",
                    "The bounds decide which periods the periodogram can report.",
                    target="--period-range",
                    answer={"supply": "period_range", "value_type": "string"},
                )
            for entity, (_, group) in zip(plan["groups"], groups):
                for feature in roles["feature_cols"]:
                    for method in requested:
                        status, reason = _applicability(
                            method, group[feature].to_numpy(), entity["time"], period, period_range
                        )
                        plan["applicability"].append(
                            {
                                "entity": entity["entity"],
                                "feature": feature,
                                "method": method,
                                "status": status,
                                "reason": reason,
                            }
                        )
            plan["budget"] = {
                "compute_seconds": 60 if diagnostic_compute_seconds is None else diagnostic_compute_seconds,
                "max_frequency_points": 256,
                "neural_fit": 0,
                "neural_predict": 0,
                "baseline_prepare": 0,
                "baseline_predict": 0,
                "provider": 0,
                "replay": 0,
            }
        else:
            if scope != "descriptive_all" or rows is not None:
                raise stated(
                    ValueError("Baseline comparison requires the full explicitly supplied source"),
                    "Omit --rows and use the source-bound evaluation partitions.",
                    requires_approval=False,
                )
            if split_policy not in ("chronological", "entity_chronological"):
                require(
                    plan,
                    "SPLIT_POLICY_UNDECLARED",
                    "Confirm chronological or entity_chronological evaluation intent",
                    "The split decides whether evaluation measures one shared future or each entity's own future.",
                    target="--split-policy",
                    choices=[
                        entries.option(policy, label=SPLIT_LABELS[policy], set={"split_policy": policy})
                        for policy in ("chronological", "entity_chronological")
                    ],
                )
            if not targets:
                require(
                    plan,
                    "TARGETS_UNDECLARED",
                    "Confirm ordered forecast target features",
                    "The targets decide which features are forecast and scored, in order.",
                    target="--targets",
                    answer={"supply": "targets", "value_type": "string"},
                )
            elif (
                not isinstance(targets, list)
                or len(set(targets)) != len(targets)
                or not set(targets).issubset(roles["feature_cols"])
            ):
                raise stated(
                    ValueError("Targets must be an ordered unique subset of selected features"),
                    "Pass --targets as a unique ordered subset of --features.",
                    requires_approval=False,
                )
            requested = candidates if candidates is not None else ["last-value", "seasonal-naive"]
            if (
                not requested
                or len(set(requested)) != len(requested)
                or not set(requested).issubset({"last-value", "seasonal-naive"})
            ):
                raise stated(
                    ValueError("Unsupported baseline candidates"),
                    "Obtain approval before changing candidate set; use --candidates last-value,seasonal-naive for the supported comparison.",
                    requires_approval=True,
                )
            if "seasonal-naive" in requested and seasonal_period is None:
                require(
                    plan,
                    "SEASONAL_PERIOD_UNDECLARED",
                    "Declare seasonal_period in observations",
                    "The seasonal period decides which past value the seasonal baseline repeats.",
                    target="--seasonal-period",
                    answer={"supply": "seasonal_period", "value_type": "integer"},
                )
            if seasonal_period is not None and (type(seasonal_period) is not int or seasonal_period < 2):
                raise stated(
                    ValueError("Seasonal period must be an integer >= 2"),
                    "Use a confirmed --seasonal-period of at least 2 observations.",
                    requires_approval=False,
                )
            if any(not g["time"]["valid"] or g["time"]["regular_step_seconds"] is None for g in plan["groups"]):
                raise stated(
                    ValueError("Baselines require valid, ordered, regular timestamps per entity"),
                    "Inspect actual cadence with data time-basis; obtain approval for a regular-grid preparation or report the baseline unsupported.",
                    requires_approval=True,
                )
            if not plan["unresolved"]:
                split = (
                    derived["split"]
                    if derived and derived["split"]
                    else split_source_rows(csv_path, roles, policy=split_policy, allow_irregular=True)
                )
                plan["split"] = split
                for entity, (_, group) in zip(plan["groups"], groups):
                    partitions = {
                        name: [i for i in group.index if i in set(indices)] for name, indices in split["rows"].items()
                    }
                    if not all(partitions.values()):
                        raise refusal(
                            ValueError("Nonempty splits and at most 128 post-training forecast steps required"),
                            "SPLIT_SUPPORT_TOO_SHORT",
                            variant="choice",
                            message="The forecast comparison has an empty evaluation partition.",
                            details={
                                "role": next(role for role, indices in partitions.items() if not indices),
                                "measured": 0,
                                "minimum": 1,
                                "unit": "rows",
                            },
                        )
                    if len(partitions["val"]) + len(partitions["test"]) > 128:
                        raise refusal(
                            ValueError("Nonempty splits and at most 128 post-training forecast steps required"),
                            "RESOURCE_LIMIT_EXCEEDED",
                            variant="forecast_steps",
                            message="The forecast comparison exceeds the 128-step post-training limit.",
                            details={
                                "limit": "post_training_forecast_steps",
                                "measured": len(partitions["val"]) + len(partitions["test"]),
                                "maximum": 128,
                                "unit": "steps",
                            },
                        )
                    entity["partitions"] = partitions
                    entity["origin_row"] = partitions["train"][-1]
                    entity["validation_fh"] = list(range(1, len(partitions["val"]) + 1))
                    entity["test_fh"] = list(
                        range(len(partitions["val"]) + 1, len(partitions["val"]) + len(partitions["test"]) + 1)
                    )
                    for feature in targets:
                        train = source.loc[partitions["train"], feature].to_numpy()
                        for method in requested:
                            sp = 1 if method == "last-value" else seasonal_period
                            good = len(train) >= 2 * sp and np.isfinite(train[-sp:]).all()
                            plan["applicability"].append(
                                {
                                    "entity": entity["entity"],
                                    "feature": feature,
                                    "method": method,
                                    "status": "ready" if good else "unsupported",
                                    "reason": None
                                    if good
                                    else "Required final training context is missing or too short",
                                }
                            )
                pairs = len(groups) * len(targets)
                plan["budget"] = {
                    "compute_seconds": 120,
                    "baseline_prepare": pairs * len(requested),
                    "baseline_predict": pairs * (len(requested) + 1),
                    "neural_fit": 0,
                    "neural_predict": 0,
                    "provider": 0,
                    "replay": 0,
                }
        if file_sha256(csv_path) != facts["sha256"]:
            raise ValueError("Source changed while planning")
        plan["status"] = "needs_clarification" if plan["unresolved"] else "ready"
    except Clarification as error:
        entries.pending(plan, [str(error)], error.questions)
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        blocked(plan, error)
    return _seal(plan)


def _seal(plan):
    plan["sha256"] = content_sha256(plan)
    return plan


def analysis_rows(csv_path, plan):
    """The rows a ready analysis PLAN selected from CSV_PATH, as it reads them, after verifying the plan by replay.

    Only the plan's selected rows are returned, in source order with their source labels: a scoped plan never yields
    rows outside its scope. Features are numbers, read as the plan read them; the entity is its text; the clock, when
    there is one, is UTC instants, a naive clock being UTC as the plan declared it.
    """
    from .analysis_source import plan_readings

    validate_analysis_plan(plan, csv_path)
    bound = None if plan["request"].get("snapshot") is False else MAX_ANALYSIS_CSV_BYTES
    frame, roles, _ = read_analysis_source(csv_path, plan["roles"], readings=plan_readings(plan), max_bytes=bound)
    frame = frame.loc[plan["selected_rows"]]
    if clock := roles["timestamp_col"]:
        frame[clock] = formats.instants(frame[clock].str.strip())
    return frame


def validate_analysis_plan(plan, csv_path):
    """Rebuild and check all analysis semantics before execution.

    Parameters
    ----------
    plan : dict
        Ready source-bound analysis plan.
    csv_path : str or Path
        Current source; the path may change but content cannot.

    Returns
    -------
    dict
        Original validated plan.
    """
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise refusal(
            ValueError("A ready supported analysis plan is required"),
            "PLAN_KIND_MISMATCH",
            variant="matching",
            message="The supplied plan does not describe the requested operation or a supported plan kind.",
            details={"expected_kind": "analysis"},
        )
    # A state no plan has is a malformed plan, not a plan that is not ready yet.
    require_record(plan, {"status": lambda value: value in ("ready", "needs_clarification", "blocked")}, "plan.json")
    if plan.get("status") != "ready":
        raise PlanNotReady(plan, "analysis")
    require_record(plan, {"request": lambda value: isinstance(value, dict)}, "plan.json")
    rebuilt = create_analysis_plan(csv_path, **plan["request"])
    if rebuilt != plan:
        refuse_replay(rebuilt, "analysis", plan, [((plan.get("source") or {}).get("sha256"), csv_path)])
        raise refusal(
            ValueError("Analysis source, roles, scope, parameters or identity changed; generate a new plan"),
            "PLAN_CHANGED",
            variant="bound_or_unknown",
            message="The analysis plan differs from its recorded content or replay.",
            details={"plan_kind": "analysis", "path": "plan.json", "check": "replay"},
        )
    require_typed(plan, rebuilt, "plan", "plan.json")
    return plan
