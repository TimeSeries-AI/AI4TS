"""Resource budgets for local CSV and window preparation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from shlex import quote

from ai4ts.refusals import refusal

MIB = 1024**2


MAX_CSV_BYTES = 256 * MIB


MAX_SOURCE_CELLS = 10_000_000

MAX_SELECTION_INTEGER = 2**64 - 1


MAX_SOURCE_SAMPLE_ROWS = 3
MAX_SOURCE_SAMPLE_CELL_BYTES = 256


MAX_WINDOW_CELLS = 10_000_000

# A window or horizon longer than NumPy can index; refusing it first keeps every later measurement reportable.
MAX_WINDOW_STEPS = 2**63 - 1

# Without a plan, windows beyond MAX_WINDOW_CELLS are refused only when they also exceed this multiple of the data:
# real data is never capped, but a window size that is almost all padding is.
MAX_WINDOW_PADDING_FACTOR = 100


MAX_FORECAST_WINDOW_CELLS = 50_000_000


MAX_TRANSFORM_ROWS = 100_000


MAX_TRANSFORM_FEATURE_CELLS = 1_000_000


MAX_CONTRIBUTION_REFERENCES = 10_000_000


MAX_MERGE_SOURCES = 4


MAX_MERGE_CONTRIBUTION_REFERENCES = 1_000_000


MAX_DERIVED_CSV_BYTES = 32 * MIB


MAX_DECLARATION_BYTES = 32 * MIB


MAX_ARTIFACT_BYTES = 512 * MIB


MAX_ANALYSIS_CSV_BYTES = 32 * MIB


REDUCE_SOURCE = "Select fewer columns in the input CSV or use smaller per-entity CSV files"


SEPARATE_ENTITIES = "Split into entity groups only if separate models per group are intended"


REDUCE_TIME_INPUT = f"Select fewer columns when preparing the input CSV. {SEPARATE_ENTITIES}"


REDUCE_TRANSFORM = f"Select fewer features or process a smaller time range. {SEPARATE_ENTITIES}"


ADD_ROWS_AT_SCALE = "To add only absent rows to a longer table, use ai4ts-cli data compose --frequency instead."


def temporal_limit_remedy(remedy, temporal_result, *, grid=False):
    """Order row and cell remedies for a time preview or an ingestion plan."""
    root = temporal_result.get("path") if isinstance(temporal_result, dict) else temporal_result
    if root is None:
        return remedy
    handoff = f"--result {quote(str(Path(root).absolute()))}"
    if grid:
        return (
            f"If the recorded timestamps already meet your needs, use {handoff} in place of --input "
            f"and omit --frequency, any other grid options, and any separate time selection flags. {remedy}"
        )
    return f"Keep {handoff} to preserve source lineage. {remedy}"


class LimitExceeded(ValueError):
    """A resource budget refused the input; `details` name the budget and the measurement."""

    category = "INPUT"
    reason = "RESOURCE_LIMIT_EXCEEDED"
    protects = "Every operation stays within budgets that keep it reproducible on ordinary machines."

    def __init__(self, message, *, fix, details):
        super().__init__(message)
        self.fix = fix
        self.details = details


def enforce_limit(measured, limit, subject, unit, remedy, *, budget, search=None, bound=False):
    """Report the same measurement and its limit wherever a budget is enforced.

    ``budget`` names the budget for machines; ``search`` adds the forecast-window stride search.
    """
    if measured > limit:
        details = {"limit": budget, "measured": int(measured), "maximum": int(limit), "unit": unit, **(search or {})}
        variant = (
            "artifact_limit" if bound else "stride_found" if details.get("stride_search") == "found" else "scope_limit"
        )
        condition = f"{subject}: {unit.rstrip('s')} limit exceeded, measured {measured} {unit}, limit {limit} {unit}."
        raise refusal(
            LimitExceeded(f"{condition} {remedy}.", fix=f"{remedy}.", details=details),
            "RESOURCE_LIMIT_EXCEEDED",
            variant=variant,
            details=details,
            message=condition,
        )
