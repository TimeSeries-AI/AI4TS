"""Read structurally valid CSV headers and records."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv

from ...refusals import refusal


def csv_header(reader):
    try:
        columns = next(reader, [])
    except csv.Error as error:
        raise refusal(
            ValueError(f"Invalid CSV: {error}"),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
            message="The CSV header cannot be parsed.",
        ) from error
    if columns and not columns[0]:
        columns[0] = "Unnamed: 0"  # the index a table was saved with, under the name pandas and every other reader use
    if not columns or any(not c.strip() for c in columns) or len(set(columns)) != len(columns):
        raise refusal(
            ValueError("CSV must have unique nonempty columns"),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "header"},
            message="The CSV header has missing or repeated column names.",
        )
    return columns


def csv_records(reader, width):
    # Python < 3.11 rejects NUL bytes with csv.Error; callers expect ValueError for invalid input.
    try:
        for row in reader:
            if len(row) != width:
                raise refusal(
                    ValueError("CSV rows must have the header width"),
                    "CSV_UNREADABLE",
                    variant="repair_csv",
                    details={"check": "row_width", "expected": width, "actual": len(row)},
                    message="A CSV row differs from the header width.",
                )
            yield row
    except csv.Error as error:
        raise refusal(
            ValueError(f"Invalid CSV: {error}"),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
            message="A CSV record cannot be parsed.",
        ) from error
