# Imputation evaluation protocol

`ai4ts.evaluation.IMPUTATION_PROTOCOL_VERSION` is 1. Call `imputation.prepare_training` with a ready AI4TS imputation plan and its source CSV to get unmasked training windows and a training-only standard-v1 scaler. `imputation.build_positions` returns protocol positions and separate raw windows with the holdout hidden. Never pass the position truth to candidate inference.

The UTF-8 prediction CSV has the composite key `entity`, `time_row`, and `feature`, followed by `truth` and one raw-unit prediction column per method. `time_row` is the zero-based row in the source CSV. `tables.prediction_table_from_rows` aligns data in any row order. Stored CSVs use canonical window order and the receipt binds the exact bytes.

Point masking matches standard-v1's role-specific seeded draws. Block masking selects non-overlapping runs of the stated length in each entity and feature before window cutting. The target rate determines the number of blocks. Natural gaps and block placement can reduce the realized rate. The receipt binds the seed, pattern, rate, plan, and original values at evaluation positions. Natural gaps and padding are counted separately.

`imputation.score` reports per-feature MAE and RMSE in original units. Pooled standardized MAE weights each holdout cell equally after division by that feature's training standard deviation. Per-entity standardized MAE and RMSE include counts and aggregate by equal entity weight (macro) or pooled cells (micro). `imputation.verify_run` regenerates the positions, training scale and scores from the bound source, plan and prediction tables. The shared access ledger seals test intent before role preparation and requires explicit authorization for a repeat.
