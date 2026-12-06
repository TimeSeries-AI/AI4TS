from .refusals import stated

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
            raise stated(
                ValueError("Table mode requires feature columns only. Remove role columns or use samples mode."),
                "Use --mode samples to preserve CSV role columns.",
            )
        array = table.to_numpy()
        if array.dtype.kind not in "biuf":
            raise stated(
                ValueError("Table mode requires numeric CSV columns."),
                "Use --mode table with a numeric feature-only CSV.",
            )
    elif ext == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if key not in archive.files:
                raise stated(
                    ValueError(f"Array key {key!r} not found in NPZ. Available keys: {', '.join(archive.files)}"),
                    "Set --key to the intended array from the listed keys.",
                )
            array = archive[key]
    else:
        array = np.load(source, allow_pickle=False)

    expected_rank = {"table": 2, "samples": 3}.get(mode)
    if expected_rank is not None and array.ndim != expected_rank:
        raise stated(
            ValueError(f"{mode} mode requires {expected_rank} dimensions, got {array.ndim}."),
            "For a 3D samples array, use --mode samples, or supply a 2D table."
            if expected_rank == 2
            else "For a 2D table, use --mode table, or supply a 3D sample array.",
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
            raise stated(
                ValueError(f"Unsupported array shape {array.shape}."),
                "Use an array shaped [steps, features] or [samples, steps, features] for --format csv.",
            )
        frame.to_csv(out_path, index=False)
    return array.shape
