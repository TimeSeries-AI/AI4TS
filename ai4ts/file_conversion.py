from .refusals import refusal

"""File-format conversion dispatch with lazy numerical dependencies."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0


def convert_file(source, out_path, fmt, *, mode, key, context_len, scaler, missing_value_strategy):
    import numpy as np

    ext = source.suffix.lower()
    if ext == ".csv" and mode != "table":
        from ai4ts.data_protocols.contracts.schemas import ProcessingConfig
        from ai4ts.data_protocols.tabular.conversion import TimeSeriesConverter

        options = {"scaler_type": scaler}
        if context_len is not None:
            options["ts_context_len"] = context_len
        if missing_value_strategy is not None:
            options["missing_value_strategy"] = missing_value_strategy
        converter = TimeSeriesConverter(ProcessingConfig(**options))
        converter.from_csv(source)
        array = converter.to_tensor_samples(training_mode=False)["X"]
    elif ext == ".csv":
        import pandas as pd

        from ai4ts.data_protocols.contracts.constants import CLAF_TARGET_SYMBOL, RESERVED_COLUMNS

        table = pd.read_csv(source)
        if any(name in RESERVED_COLUMNS or CLAF_TARGET_SYMBOL in name for name in table.columns):
            raise refusal(
                ValueError("Table mode requires feature columns only. Remove role columns or use samples mode."),
                "TABLE_ROLE_COLUMNS_UNSUPPORTED",
                variant="layout",
                details={
                    "columns": [str(n)[:64] for n in table.columns if n in RESERVED_COLUMNS or CLAF_TARGET_SYMBOL in n][
                        :20
                    ],
                    "columns_total": sum(n in RESERVED_COLUMNS or CLAF_TARGET_SYMBOL in n for n in table.columns),
                },
                message="Table mode cannot preserve the source role columns.",
            )
        array = table.to_numpy()
        if array.dtype.kind not in "biuf":
            raise refusal(
                ValueError("Table mode requires numeric CSV columns."),
                "ARRAY_VALUES_INVALID",
                variant="recover",
                details={"check": "dtype", "dtype": str(array.dtype)[:128]},
                message="Table mode requires numeric columns.",
            )
    elif ext == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if key not in archive.files:
                raise refusal(
                    ValueError(f"Array key {key!r} not found in NPZ. Available keys: {', '.join(archive.files)}"),
                    "ARRAY_KEY_MISSING",
                    variant="rerun",
                    details={
                        "key": str(key)[:128],
                        "candidates": [str(n)[:48] for n in archive.files[:5]],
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
