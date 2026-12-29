"""Stationarity on an equally spaced grid with missing bins."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ai4ts.refusals import refusal

STATIONARITY_SPAN_MINIMUM = 16
SPAN_CAVEAT = "Tested on the longest complete span of bins; the result describes that span."
# Under a random walk, level ADF at the 5% level rejected about 0.15 of 16-bin spans, 0.12 at 24, 0.10 at 32 and 48 and
# 0.06 at 96 (1,000 simulated series each), so spans shorter than this get a caveat.
SHORT_SPAN_BINS = 100


def _nonconstant(values, family, start):
    if np.ptp(values) == 0:
        raise ValueError(
            f"{family} needs nonconstant values on the tested span; all {len(values)} bins from bin {start} to bin "
            f"{start + len(values)} equal {values[0]:g}."
        )


def longest_complete_span(x):
    """The start and exclusive end of the longest run of observed bins; a tie keeps the earliest run."""
    best = (0, 0)
    start = None
    for position, missing in enumerate([*np.isnan(x), True]):
        if not missing and start is None:
            start = position
        elif missing and start is not None:
            if position - start > best[1] - best[0]:
                best = (start, position)
            start = None
    return best


def stationarity_span(x):
    """The longest complete span of X, refused when it is shorter than the stationarity minimum."""
    start, stop = longest_complete_span(x)
    if stop - start < STATIONARITY_SPAN_MINIMUM:
        raise refusal(
            ValueError(
                f"stationarity needs a complete span of at least {STATIONARITY_SPAN_MINIMUM} bins; "
                f"the longest runs from bin {start} to bin {stop} ({stop - start} bins)."
            ),
            "STATISTICAL_SUPPORT_TOO_SHORT",
            variant="choice",
            details={
                "parameter": "complete_span",
                "minimum": STATIONARITY_SPAN_MINIMUM,
                "available": int(stop - start),
                "span_start": int(start),
                "span_end_exclusive": int(stop),
            },
        )
    span = x[start:stop]
    _nonconstant(span, "stationarity", start)
    return start, stop


def describe_span(records, x, start, stop):
    """Add the tested span and its caveat to each stationarity record."""
    for record in records:
        details = record["details"]
        details.update(
            span_start=int(start),
            span_end_exclusive=int(stop),
            n_bins_used=int(stop - start),
            n_bins_missing=int(np.isnan(x).sum()),
            n_bins_outside_span=int(len(x) - (stop - start)),
        )
        details["caveats"] = [*details.get("caveats", []), SPAN_CAVEAT]
        # The measured excess size is ADF's; KPSS holds its level on short spans.
        if record["test"] == "ADF" and stop - start < SHORT_SPAN_BINS:
            details["caveats"].append(
                f"The span has {stop - start} bins, fewer than {SHORT_SPAN_BINS}: on spans this short, ADF rejects a "
                "random walk more often than its stated level (at 5%, about 0.15 at 16 bins, 0.10 at 32 to 48 bins "
                "and 0.06 at 96 bins in simulation)."
            )
    return records
