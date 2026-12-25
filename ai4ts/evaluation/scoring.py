"""Raw-unit forecasting scores and paired moving-block bootstrap."""

# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pandas as pd

from ai4ts.data_protocols.preparation.scaling import transform_targets
from ai4ts.refusals import refusal

from .tables import FALLBACK_ENTITY_MEAN, FALLBACK_GLOBAL_MEAN, _check_table

FORECAST_SELECTION_METRICS = ("macro_mae", "micro_mae", "macro_rmse", "micro_rmse")


def forecast_selection_winner(rows, metric, tie_margin=0):
    """Resolve the recorded forecast criterion using raw-unit validation scores."""
    if metric not in FORECAST_SELECTION_METRICS or not np.isfinite(tie_margin) or tie_margin < 0:
        raise ValueError("Invalid forecast selection metric or tie margin.")
    best = min(row["validation"][metric] for row in rows)
    return min(
        (row for row in rows if row["validation"][metric] - best <= tie_margin),
        key=lambda row: (row["n_parameters"], row["validation"][metric]),
    )


def summarize_errors(values, *, rmse=False):
    """Summarize absolute errors, with empty groups represented by null metrics."""
    result = {
        "mae": float(values.mean()) if values.size else None,
        "scored_positions": int(values.size),
    }
    if rmse:
        result["rmse"] = float(np.sqrt(np.square(values).mean())) if values.size else None
    return result


def _metrics(prediction, truth, mask, registry, *, rmse=False):
    """Score raw-unit errors over valid targets, equally weighting entities."""
    if prediction.shape != truth.shape or not np.isfinite(prediction[mask]).all():
        raise ValueError("Forecasts must match validation target shape and be finite at every scorable position.")
    errors = np.abs(prediction - truth)
    groups = {}
    for entry in registry.entries:
        groups.setdefault(str(entry.original_sample_id), []).append(entry.window_id)

    entities = {
        entity: summarize_errors(errors[indices][mask[indices]], rmse=rmse) for entity, indices in groups.items()
    }
    macro = [row["mae"] for row in entities.values() if row["scored_positions"]]
    result = {
        "macro_mae": float(np.mean(macro)),
        "micro_mae": float(errors[mask].mean()),
        "per_entity": entities,
        "per_horizon": {
            str(h + 1): summarize_errors(errors[:, h, :][mask[:, h, :]], rmse=rmse)
            for h in range(registry.n_pred_steps)
        },
    }
    if rmse:
        result.update(
            macro_rmse=float(np.mean([row["rmse"] for row in entities.values() if row["scored_positions"]])),
            micro_rmse=float(np.sqrt(np.square(errors[mask]).mean())),
        )
    return result


def raw_forecasts(predictions, prepared):
    """Apply the same inverse target transform as forecast evaluation."""
    return transform_targets(
        predictions,
        prepared["scaler_state"],
        prepared["registry"].target_features,
        inverse=True,
    )


def block_steps(plan, value):
    """Convert a duration into a number of consecutive registry origins."""
    if value.isdecimal() and int(value) > 0:
        return int(value)
    cadence = {item["regular_step_seconds"] for item in plan["sampling"]}
    step = next(iter(cadence)) if len(cadence) == 1 else None
    if plan["time_basis"] != "regular_timestamp" or not step:
        raise refusal(
            ValueError("Use --block with a positive number of origins for an observation-index plan."),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "unit", "unit": "origins"},
        )
    try:
        origins = pd.Timedelta(value).total_seconds() / (step * plan["parameters"].get("window_stride", 1))
    except (ValueError, OverflowError) as error:
        raise refusal(
            ValueError("Use --block with a positive duration such as 7d, or a number of origins."),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "unit", "unit": "origins"},
        ) from error
    if not math.isfinite(origins) or origins <= 0:
        raise refusal(
            ValueError("Use --block with a positive duration or number of origins."),
            "BOOTSTRAP_BLOCK_INVALID",
            variant="declare_block",
            details={"check": "unit", "unit": "origins"},
        )
    return math.ceil(origins)


def forecast_block(plan, block, span, season=None):
    """The block in origins: a declared BLOCK converted, or the default rule's length and inputs when it is None.

    SPAN is the test span in origins on the shared grid; SEASON the recorded seasonal period in steps.
    """
    from .bootstrap import default_block, rows_in_time_order

    if block is not None:
        return block_steps(plan, str(block)), None
    if not plan["roles"].get("timestamp_col") and not rows_in_time_order(plan):
        raise refusal(
            ValueError(
                "Without a clock, a default block needs rows confirmed in time order by a chronological split. "
                "Declare --block in origins, or plan with such a split."
            ),
            "BOOTSTRAP_BLOCK_REQUIRED",
            variant="choice",
            details={"method": "forecast_bootstrap"},
        )
    parameters = plan["parameters"]
    # Forecasts from origins less than a horizon apart share target positions, so their errors are dependent.
    return default_block(span, parameters["horizon"], season, parameters.get("window_stride", 1))


def bootstrap_comparisons(predictions, selected, baselines, truth, mask, registry, count, block, seed, *, grid=None):
    """Pair forecasts on shared origin blocks, or reproduce a legacy entity-specific draw."""
    from .bootstrap import MIN_BLOCKS, block_wins, bootstrap_settings, paired_means

    errors = {name: np.abs(predictions[name] - truth) for name in {*baselines, selected}}
    groups = {}
    for entry in registry.entries:
        groups.setdefault(entry.original_sample_id, []).append(entry.window_id)

    if grid is not None:
        if not baselines:
            return {}
        indices, span = grid
        settings = bootstrap_settings(span, block, count, seed)
        sums = np.zeros((span, len(groups), len(baselines)))
        counts = np.zeros(sums.shape[:2], dtype=int)
        for group, windows in enumerate(groups.values()):
            times = indices[windows]
            valid = mask[windows]
            np.add.at(counts[:, group], times, valid.sum(axis=(1, 2)))
            for method, name in enumerate(baselines):
                delta = np.where(valid, errors[selected][windows] - errors[name][windows], 0)
                np.add.at(sums[:, group, method], times, delta.sum(axis=(1, 2)))
        _, results = block_wins(np.concatenate((counts[..., None], sums), axis=-1), block)
        # Blocks without observed truth tell nothing, however long the test span is.
        if settings["scheme"] and results[0]["blocks"] >= MIN_BLOCKS:
            results = paired_means(sums, counts, settings)
        return dict(zip(baselines, results, strict=True))

    rng = np.random.default_rng(seed)
    total = {name: np.zeros(count) for name in baselines}
    valid_entities = np.zeros(count, dtype=int)
    for indices in groups.values():
        valid = mask[indices]
        positions = valid.sum(axis=(1, 2))
        if not positions.any():
            continue
        length = len(indices)
        width = min(block, length)
        starts = rng.integers(0, length - width + 1, size=(count, math.ceil(length / width)))
        sample = (starts[..., None] + np.arange(width)).reshape(count, -1)[:, :length]
        sampled_count = positions[sample].sum(axis=1)
        valid_entities += sampled_count > 0
        for name in baselines:
            difference = np.where(valid, errors[selected][indices] - errors[name][indices], 0).sum(axis=(1, 2))
            sampled_sum = difference[sample].sum(axis=1)
            total[name] += np.divide(sampled_sum, sampled_count, out=np.zeros(count), where=sampled_count > 0)

    result = {}
    for name in baselines:
        valid = valid_entities > 0
        differences = total[name][valid] / valid_entities[valid]
        interval = np.percentile(differences, [2.5, 97.5]).tolist() if differences.size else None
        result[name] = {
            "interval_95": interval,
            "valid_replicates": int(differences.size),
        }
    return result


def fallback_counts(table, positions, *, training_means=False):
    """Return total and scorable fallback counts, including optional mean categories."""
    codes = table.fallback
    if codes is None:
        return {}
    mask = positions.mask
    used = codes != 0
    result = {
        "fallback_count": int(used.sum()),
        "scored_fallback_count": int((used & mask).sum()),
    }
    if training_means:
        cold, entity = codes == FALLBACK_GLOBAL_MEAN, codes == FALLBACK_ENTITY_MEAN
        result.update(
            cold_start_count=int(cold.sum()),
            scored_cold_start_count=int((cold & mask).sum()),
            entity_mean_count=int(entity.sum()),
            scored_entity_mean_count=int((entity & mask).sum()),
        )
    return result


def skill(metrics, reference):
    """Return relative skill for the aggregate errors present in both score records."""
    return {
        key: 1 - metrics[key] / reference[key] if reference[key] else None
        for key in ("macro_mae", "micro_mae", "macro_rmse", "micro_rmse")
        if key in metrics and key in reference
    }


def score(table, positions, *, rmse=False, persistence=None, training_means=False):
    """Score against raw truth with equal entity weight and optional persistence skill."""
    _check_table(positions, table)
    metrics = _metrics(table.values, positions.truth, positions.mask, positions.registry, rmse=rmse)
    if persistence is not None:
        reference = score(persistence, positions, rmse=rmse)["metrics"]
        metrics_with_skill = {"skill": skill(metrics, reference)}
    else:
        metrics_with_skill = {}
    return {
        "metrics": metrics,
        **fallback_counts(table, positions, training_means=training_means),
        **metrics_with_skill,
    }


def test_report(
    tables,
    selected,
    baselines,
    raw,
    train_rows,
    positions,
    bootstrap,
    failures,
    selected_candidate=None,
    *,
    grid=None,
):
    """Score the frozen forecasts and report paired comparisons to the registered baselines."""
    targets = positions.registry.target_features
    training = raw.loc[raw.index.isin(train_rows), targets]
    nonnegative = (training.notna().any() & ~training.lt(0).any()).to_numpy()
    reports = {}
    for method, table in tables.items():
        sign_values = table.values[..., nonnegative]
        finite = np.isfinite(sign_values)
        reports[method] = {
            **score(table, positions, rmse=True, training_means=method == "persistence"),
            "negative_forecast_share": float((sign_values[finite] < 0).mean()) if finite.any() else None,
        }
    if selected_candidate is not None:
        reports[selected].update(
            {key: selected_candidate[key] for key in ("stop_reason", "still_improving") if key in selected_candidate}
        )
    picked = reports[selected]["metrics"]
    intervals = bootstrap_comparisons(
        {name: table.values for name, table in tables.items()},
        selected,
        baselines,
        positions.truth,
        positions.mask,
        positions.registry,
        bootstrap["replicates"],
        bootstrap["block_origins"],
        bootstrap["seed"],
        grid=grid,
    )
    comparison = {}
    for name in baselines:
        reference = reports[name]["metrics"]
        comparison[name] = {
            "skill": skill(picked, reference),
            "macro_mae_difference": picked["macro_mae"] - reference["macro_mae"],
            "bootstrap": intervals[name],
        }
    return {
        "status": "completed",
        "selected_method": selected,
        "selected": reports[selected],
        "baselines": {name: reports[name] for name in baselines},
        "non_selected_candidates": {
            **{name: result for name, result in reports.items() if name != selected and name not in baselines},
            **failures,
        },
        "nonnegative_training_targets": [target for target, eligible in zip(targets, nonnegative) if eligible],
        "bootstrap": bootstrap,
        "comparison": comparison,
    }
