"""Find series that are fitted or validated in a period in which another series is tested."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import numpy as np


def overlapping_series(judged, tested):
    """Name the series whose JUDGED period meets the TESTED period of another series.

    Both map a series to its first instant and the instant after its last one. JUDGED covers the data that a model,
    a threshold or a selection learns from, so what happened in that period is no longer unseen when another series is
    tested on it.
    """
    starts = np.sort([start for start, _ in tested.values()])
    ends = np.sort([end for _, end in tested.values()])
    names = []
    for name, (start, end) in judged.items():
        met = np.searchsorted(starts, end, side="left") - np.searchsorted(ends, start, side="right")
        own = tested.get(name)
        if met > (own is not None and own[0] < end and start < own[1]):
            names.append(name)
    return sorted(names)
