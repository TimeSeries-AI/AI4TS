from .refusals import refusal

"""File-format conversion dispatch with lazy numerical dependencies."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0


def _feature_table(source):
    """Read a feature-only CSV as numbers, by the shared column account and value reader; never by a default."""
    import numpy as np
    import pandas as pd

    from ai4ts.data_protocols.contracts.constants import CLAF_TARGET_SYMBOL, RESERVED_COLUMNS
    from ai4ts.data_protocols.preparation import values
    from ai4ts.data_protocols.profiling.column_account import account_columns

    raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    account = account_columns(source)
    numbers = {name: values.plain_numbers(raw[name]) for name in raw.columns}
    # A clock written as text is a role; integers in an epoch or date range are read as the numbers written.
    roles = [
        str(name)
        for name in raw.columns
        if name in RESERVED_COLUMNS
        or CLAF_TARGET_SYMBOL in name
        or (account["columns"].get(name, {}).get("role") == "timestamp_col" and numbers[name] is None)
    ]
    if roles:
        raise refusal(
            ValueError(
                f"Table mode requires feature columns only; {', '.join(map(repr, roles[:5]))} "
                f"{'is a role column' if len(roles) == 1 else 'are role columns'}. Remove role columns from the "
                "table, or plan the source with ai4ts-cli data plan and prepare it with pypots-cli data prepare."
            ),
            "TABLE_ROLE_COLUMNS_UNSUPPORTED",
            variant="layout",
            details={"columns": roles[:5], "columns_total": len(roles)},
            message="Table mode cannot preserve the source role columns.",
        )
    for decision in account["decisions"]:
        if decision["reason"] == "VALUE_READING_UNDECLARED":
            column = decision["details"]["column"]
            raise refusal(
                ValueError(
                    f"Table mode reads plain numbers only, and column {column!r} needs a declared reading: "
                    f"{', '.join(choice['label'] for choice in decision['choices'])}. Plan the source with "
                    "ai4ts-cli data plan and prepare it with pypots-cli data prepare."
                ),
                "ARRAY_VALUES_INVALID",
                variant="reading_open",
                details={"check": "reading", "column": column},
                message="A column's reading is open, and table mode cannot declare it.",
            )
    for name in raw.columns:
        if numbers[name] is None:
            raise refusal(
                ValueError(f"Table mode requires numeric CSV columns; column {name!r} holds other text."),
                "ARRAY_VALUES_INVALID",
                variant="recover",
                details={"check": "numeric", "column": str(name)},
                message="Table mode requires numeric columns.",
            )
    return np.column_stack(list(numbers.values())) if numbers else np.empty((len(raw), 0))


def convert_file(source, out_path, fmt, *, mode, key):
    import numpy as np

    ext = source.suffix.lower()
    if ext == ".csv":
        array = _feature_table(source)
    elif ext == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if key not in archive.files:
                raise refusal(
                    ValueError(f"Array key {key!r} not found in NPZ. Available keys: {', '.join(archive.files)}"),
                    "ARRAY_KEY_MISSING",
                    variant="rerun",
                    details={
                        "key": str(key),
                        "candidates": [str(n) for n in archive.files[:5]],
                        "candidates_total": len(archive.files),
                    },
                    message="The requested array key is absent from the NPZ.",
                )
            array = archive[key]
    else:
        array = np.load(source, allow_pickle=False)

    expected_rank = {"table": 2, "samples": 3}.get(mode)
    if expected_rank is not None and array.ndim != expected_rank:
        raise refusal(
            ValueError(f"{mode} mode requires {expected_rank} dimensions, got {array.ndim}."),
            "ARRAY_SHAPE_INVALID",
            variant="rerun",
            details={"shape": list(array.shape)[:20], "shape_total": array.ndim, "expected_rank": expected_rank},
            message="The array rank differs from the requested layout.",
        )

    if fmt == "npy":
        np.save(out_path, array, allow_pickle=False)
    else:
        if array.ndim == 2:
            import pandas as pd

            frame = pd.DataFrame(array, columns=[f"feat_{i}" for i in range(array.shape[1])])
        elif array.ndim == 3:
            from ai4ts.data_protocols.tabular.conversion import TimeSeriesConverter

            frame = TimeSeriesConverter().tensor_to_dataframe(
                array, strip_anchors=False, strip_padding=False, inverse_scale=False
            )
        else:
            raise refusal(
                ValueError(f"Unsupported array shape {array.shape}."),
                "SOURCE_FORMAT_UNSUPPORTED",
                variant="rerun",
                details={"ndim": array.ndim, "expected_format": "csv"},
                message="The array rank is unsupported for CSV output.",
            )
        frame.to_csv(out_path, index=False)
    return array.shape
