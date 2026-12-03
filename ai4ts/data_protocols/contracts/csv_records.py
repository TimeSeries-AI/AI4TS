"""Read structurally valid CSV headers and records."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


def csv_header(reader):
    columns = next(reader, [])
    if not columns or any(not c.strip() for c in columns) or len(set(columns)) != len(columns):
        raise ValueError("CSV must have unique nonempty columns")
    return columns


def csv_records(reader, width):
    for row in reader:
        if len(row) != width:
            raise ValueError("CSV rows must have the header width")
        yield row
