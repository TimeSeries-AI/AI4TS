"""Read structurally valid CSV headers and records."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv

from ...refusals import refusal

_WORKBOOK = (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")  # .xlsx and .ods, and .xls
_SEPARATORS = {";": "semicolons", "\t": "tabs", "|": "vertical bars"}


def workbook_refusal():
    return refusal(
        ValueError("This is a spreadsheet file, not a CSV"),
        "CSV_UNREADABLE",
        variant="spreadsheet",
        details={"check": "spreadsheet"},
        message="The file is a spreadsheet, not a CSV.",
    )


def absent_columns(missing, columns, check):
    """The refusal of declared columns that the file does not have, beside the names it has."""
    return refusal(
        ValueError(f"The file has no column {', '.join(map(repr, missing))}. Its columns: {', '.join(columns)}"),
        "COLUMN_ROLES_INVALID",
        variant="absent",
        details={"check": check},
        missing=missing,
        message="A declared column is not in the file.",
    )


def _not_utf8(error):
    return refusal(
        ValueError(f"The CSV is not valid UTF-8 text: {error}"),
        "CSV_UNREADABLE",
        variant="repair_csv",
        details={"check": "parse"},
        message="The CSV is not valid UTF-8 text.",
    )


def csv_header(reader):
    try:
        columns = next(reader, [])
    except UnicodeDecodeError as error:
        if bytes(error.object[:4]) in _WORKBOOK:
            raise workbook_refusal() from error
        raise _not_utf8(error) from error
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
    if len(columns) == 1 and (separator := next((mark for mark in _SEPARATORS if mark in columns[0]), None)):
        raise refusal(
            ValueError(f"The columns are separated by {_SEPARATORS[separator]}, not by commas: {columns[0][:120]}"),
            "CSV_UNREADABLE",
            variant="separator",
            details={"check": "separator"},
            message=f"The columns of the file are separated by {_SEPARATORS[separator]}, not by commas.",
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
    except UnicodeDecodeError as error:
        raise _not_utf8(error) from error
    except csv.Error as error:
        raise refusal(
            ValueError(f"Invalid CSV: {error}"),
            "CSV_UNREADABLE",
            variant="repair_csv",
            details={"check": "parse"},
            message="A CSV record cannot be parsed.",
        ) from error
