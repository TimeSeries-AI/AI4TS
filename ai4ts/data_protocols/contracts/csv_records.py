"""Read structurally valid CSV headers and records."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv

from ...refusals import stated


def csv_header(reader):
    try:
        columns = next(reader, [])
    except csv.Error as error:
        raise ValueError(f"Invalid CSV: {error}") from error
    if not columns or any(not c.strip() for c in columns) or len(set(columns)) != len(columns):
        raise stated(
            ValueError("CSV must have unique nonempty columns"),
            "Inspect the CSV header for empty or repeated column names.",
        )
    return columns


def csv_records(reader, width):
    # Python < 3.11 rejects NUL bytes with csv.Error; callers expect ValueError for invalid input.
    try:
        for row in reader:
            if len(row) != width:
                raise stated(
                    ValueError("CSV rows must have the header width"),
                    "Inspect the CSV for incorrect field counts or quoting.",
                )
            yield row
    except csv.Error as error:
        raise ValueError(f"Invalid CSV: {error}") from error
