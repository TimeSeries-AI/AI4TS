# Forecast evaluation protocol

`ai4ts.evaluation.FORECAST_PROTOCOL_VERSION` identifies the public protocol. Version 1 scores forecasts in
the original target units. Use `evaluation.positions.build_positions(source, plan, role)` with a ready
forecast plan and role `val` or `test` to get the ordered positions, truth mask and SHA-256 digest.
Building positions does not train a model or fit a scaler.

Each position has a unique `(entity, origin_row, horizon, target)` key. Row numbers are zero-based
source CSV row numbers, with horizon starting at 1 and targets in plan order. Position metadata
also includes the target row, origin and target timestamps, and elapsed seconds when timestamped.
The canonical row order is registry window, horizon, target. Blank truth means the position is
unscored.

- `evaluation.tables.prediction_table(positions, values)` takes a raw-unit array shaped
  `(windows, horizons, targets)` in registry order. For scaled model output, use
  `evaluation.scoring.raw_forecasts(values, prepared)` first.
- `prediction_table_from_rows(positions, rows)` accepts a DataFrame with the four key columns
  and a `prediction` column. Rows may arrive in any order, including from separate entity forecasts.
  Every key is required exactly once. Predictions must be finite wherever truth is observed.
- `write_tables(path, positions, {method: table})` writes a UTF-8 CSV with position and truth columns,
  one column per method, and optional `<method>__fallback` columns. Fallback codes are 0 for direct
  prediction, 1 for a reference forecast, 2 for an entity training mean and 3 for a global training
  mean. The receipt contains the protocol version and SHA-256 digests of the positions-with-truth
  CSV and the full prediction CSV. Pass this receipt to `read_tables` to authenticate the tables.

`evaluation.scoring.score(table, positions, rmse=True, persistence=reference)` returns micro,
entity-macro, per-entity and per-horizon errors, optionally including RMSE and relative persistence
skill. Skill is undefined for a zero reference error. Fallback counts cover all and scored
positions. Set `training_means=True` to include the breakdown by mean source.
`evaluation.verification.verify_score` recomputes a saved score from its prediction table and truth.

For backtest runs, callers hold the run lock across `evaluation.receipts.begin_test`, test position
construction and `complete_test`. The ledger records intent before opening held-out targets. An
interrupted or completed attempt requires explicit authorization for another attempt.
`evaluation.verification.verify_run` checks the sealed artifacts and recomputes validation and test
scores, including the paired bootstrap, from stored tables and plan-bound truth.
