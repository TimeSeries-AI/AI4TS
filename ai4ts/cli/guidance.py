"""CLI remedies for diagnostics shared with Python callers and signed artifacts."""

from pathlib import Path
from shlex import join, quote, split

# The library messages remain stable so saved plans and verification digests are unchanged.
REMEDIES = {
    "has no derived CSV at": "Pass the directory containing both result.json and data.csv to the same result flag.",
    "FileExistsError:": "Choose an unused path for --output (or --record-output if that path already exists).",
    "Choose a new plan directory": "Pass an unused directory to --output.",
    "Choose a new temporal plan directory": "Pass an unused directory to --output.",
    "Choose a new reshape plan directory": "Pass an unused directory to --output.",
    "Choose a new analysis output directory": "Pass an unused directory to --output.",
    "Choose a new view directory": "Pass an unused --output directory outside the saved analysis.",
    "Output exists; choose a new directory": "Pass an unused directory to --output.",
    "must be unique feature=method pairs": "Use --reducers FEATURE=mean,OTHER_FEATURE=last with distinct column names.",
    "Grid options require an explicit regular_grid choice": "If a grid was confirmed, supply --time-basis regular_grid and --time-confirmation REASON.",
    "Choose observation_index or regular_grid": "Use --time-basis observation_index or --time-basis regular_grid with --time-confirmation REASON.",
    "Record the confirmed representation": "Use --time-confirmation REASON or set reason and impact_acknowledged in --time-selection.",
    "Time confirmation exceeds": "Shorten --time-confirmation or the reason in --time-selection.",
    "Declare the regular-grid frequency and origin": "Set --frequency to the confirmed fixed cadence and --origin to epoch or an offset-aware timestamp.",
    "allow_irregular=True conflicts with regular_grid": "Remove --allow_irregular to use the confirmed --time-basis regular_grid.",
    "Duplicate instants require": "Use ai4ts-cli data temporal plan --duplicate-policy with an explicitly confirmed policy.",
    "A grid requires regularize or aggregate": "Use --grid-mode regularize or --grid-mode aggregate according to the confirmed operation.",
    "Declare a target frequency for the candidate grid": "Set --frequency to the confirmed fixed duration before supplying grid options.",
    "Inherited split policy override conflict": "Remove --split_policy to inherit the verified policy.",
    "Confirm sample/entity, time, ordered feature and label/target roles": "Use --features and the applicable --sample_id, --timestamp, --label and --target_features flags.",
    "Confirm independent/new-entity evaluation": "Use --split_policy entity for independent entities, chronological for one timed series, or entity_chronological for separate futures within each entity.",
    "Confirm history/window length": "Use --window_size with the confirmed observation count or exact duration.",
    "Confirm horizon and ordered forecast targets": "Use --n_pred_steps and --target_features with the confirmed horizon and ordered columns.",
    "Confirm cluster count": "Pass --n_clusters with a confirmed integer of at least 2.",
    "Confirm validation calibration anomaly_rate": "Pass --anomaly_rate with the confirmed expected rate strictly between 0 and 1.",
    "Independent samples require confirmed sample identifiers": "Pass the real independent sample column to --sample_id.",
    "Classification requires a confirmed sample label": "Set --label to the source column containing one label per sample.",
    "Forecast targets must be an ordered numeric feature subset": "Use --target_features with unique numeric columns from --features and omit --label.",
    "History/window and horizon require positive": "Use a positive integer or exact duration for --window_size and --n_pred_steps.",
    "Use positive steps or a duration": "Correct --window_size or --n_pred_steps using one of those forms.",
    "Duration requires one confirmed regular frequency": "If observation counts are intended, pass integer --window_size and --n_pred_steps. For physical time, verify the cadence with ai4ts-cli data time-basis.",
    "Duration must be an exact positive multiple": "Set --window_size or --n_pred_steps to a duration divisible by the observed cadence.",
    "No aligned forecast windows": "Keep the split and alignment. Review --window_size or --window-stride if the task permits a change.",
    "Sample exceeds training window": "If the window size was explicit, increase --window_size to cover the entire longest sample without truncation.",
    "Independent samples cannot use entity_chronological": "Use --split_policy entity for independent samples.",
    "A ready supported preparation plan is required": "Resolve the saved plan's errors and unresolved fields, then pass its replacement to --plan.",
    "A ready supported temporal plan is required": "Resolve the temporal plan's errors and unresolved fields and pass the ready file to --plan.",
    "A ready supported reshape plan is required": "Resolve the reshape plan's errors and unresolved fields and pass the ready file to --plan.",
    "A ready supported analysis plan is required": "Resolve the analysis plan's errors and unresolved fields and pass the ready file to --plan.",
    "Temporal plan/source/implementation changed": "Run ai4ts-cli data temporal plan with the current source and confirmed settings before running it.",
    "Reshape plan/source/implementation changed": "Run ai4ts-cli data reshape plan with the current source and confirmed settings.",
    "Merge plan/source/parent/implementation changed": "Run ai4ts-cli data merge plan with the verified sources and confirmed settings.",
    "Analysis source, roles, scope, parameters or identity changed": "Run ai4ts-cli analyze plan with the current source and confirmed scope.",
    "Installed AI4TS lacks ingestion plans": "Run ai4ts-cli version and use the AI4TS environment that provides data plan.",
    "Expected a supported AI4TS ingestion plan": "Pass the plan.json written by ai4ts-cli data plan to --plan.",
    "Plan content fingerprint mismatch": "Restore the original plan.json or regenerate it with ai4ts-cli data plan.",
    "Confirm entity, physical timestamp and ordered measurement roles": "Declare --timestamp and --features and, for grouped data, --sample-id.",
    "Confirm a physical timestamp column": "For timestamped data, name the column with --timestamp.",
    "Declare timezone for naive timestamps": "Pass --timezone with the source's confirmed IANA zone.",
    "Declare the target fixed-duration frequency": "Pass --frequency with the confirmed cadence, for example 5min if sampled every five minutes.",
    "frequency must be a positive integer duration": "Set --frequency to a positive fixed duration such as 5min.",
    "frequency overflows supported physical time": "Correct --frequency to a fixed duration representable within the source time span.",
    "normalize does not accept frequency or reducers": "Remove --frequency and --reducers for --mode normalize.",
    "origin must be epoch": "Set --origin to epoch or an explicit offset-aware timestamp.",
    "Declare mean, sum or last": "Add --reducers with feature=mean, feature=sum or feature=last for every confirmed feature.",
    "reducers must name every selected feature": "Correct --reducers to include one mean, sum or last entry for every --features column.",
    "reducers require aggregate mode": "Remove --reducers for regularization or choose the aggregate mode only if aggregation is intended.",
    "drop_columns may only": "Use --drop-columns only for explicitly excluded non-role metadata, or remove the flag.",
    "Duplicate physical timestamps": "Inspect this entity's rows and use --duplicate-policy keep-first or keep-last only after confirming which reading to keep.",
    "off the declared grid": "Check --frequency and --origin against the original timestamp values before confirming the grid.",
    "falls inside an aggregation bucket": "Inspect --split-plan and choose --frequency and --origin so every split boundary is also a bucket boundary.",
    "Confirmed units conflict with reshape source units": "Correct --units to match the verified reshape source's units.",
    "Prior plan has no confirmed roles": "Supply a source-matching --confirmed-plan with roles or declare the confirmed roles explicitly.",
    "Confirmed plan does not match its content/source": "Supply a verified --confirmed-plan from this source or declare the confirmed roles explicitly.",
    "Budget must be in": "Set --seconds to a positive value no greater than the stated maximum.",
    "Declare distinct year,month,day": "Set --date-parts YEAR,MONTH,DAY,HOUR[,MINUTE[,SECOND]] using actual, distinct header names.",
    "Choose a nonempty output timestamp column": "Supply a nonempty name with --timestamp.",
    "Unknown IANA timezone": "Set --timezone to the CSV's actual IANA zone, for example Asia/Shanghai for local Shanghai time.",
    "Duplicate source CSV": "Remove the repeated --input for this path.",
    "Missing date-part columns": "Correct --date-parts to match the CSV headers.",
    "Composition inputs must have exactly the same ordered columns": "Align the CSV headers and their order before supplying the inputs together.",
    "Confirm entity, timestamp, variable and value columns": "Use --timestamp, --variable and --value, plus --sample-id for grouped data.",
    "Confirm timestamp, variable and value columns": "Use --timestamp, --variable and --value with actual source header names.",
    "Role names must be source columns": "Check --timestamp, --variable, --value and any other declared role against the CSV header.",
    "Confirm the selected measurement variables": "Repeat --feature once per confirmed variable in output order.",
    "Select distinct nonempty variable names": "Use one --feature for each distinct nonempty variable.",
    "Selected variables are absent from the source": "Use --feature values from the source's --variable column.",
    "drop_columns must be a list of unique source columns": "Repeat --drop-column once per unique source column to be excluded.",
    "Only non-role metadata columns can be explicitly dropped": "Remove role names from --drop-column.",
    "Duplicate measurement key": "Check the cited entity and variable. Use --duplicate-policy keep-first or keep-last only if the retained reading is confirmed.",
    "Conflicting metadata or label": "Resolve conflicting source values. Use --drop-column only if the cited column is confirmed non-role metadata.",
    "Choose left or outer join": "Pass --join left or --join outer according to the confirmed join.",
    "Primary source must be declared": "Set --primary to a source_id in the --sources declaration.",
    "Confirm the common entity identifier meaning": "Pass --entity-meaning with the confirmed shared identifier meaning.",
    "Confirm that all inputs describe one series": "Pass --single-series only after confirming that all inputs describe one series.",
    "Confirm roles for source": "Set that source's roles in the --sources JSON.",
    "Declare retained/excluded metadata": "Set retain_columns and drop_columns in that source entry in --sources, using empty lists as needed.",
    "Explicit metadata projection conflict": "Correct retain_columns and drop_columns in the named --sources entry so every metadata column has one decision.",
    "Output feature names conflict": "Select distinct source columns in roles.feature_cols in the --sources entries.",
    "source_id values must be unique": "Assign a distinct source_id to each entry in --sources.",
    "source_id must be a safe unique identifier": "Use a distinct source_id in --sources that starts with a letter and contains at most 64 letters, digits, underscores or hyphens.",
    "Declare at least two wide sources": "Supply 2 to 4 wide source entries in --sources.",
    'Sources JSON must contain only "sources"': 'Set --sources to a JSON object whose only key is "sources".',
    "Unsupported source declaration fields": "Check each --sources entry for unsupported keys against ai4ts-cli data merge plan --help and the merge source schema.",
    "Explicit supported column roles are required": "Use --features and the confirmed --timestamp and --sample-id roles where applicable.",
    "Feature and special roles must be unique source columns": "Check --features, --timestamp and --sample-id against the CSV header and use each role column once.",
    "Confirm entity, time and selected feature roles": "Use --features and --timestamp with confirmed columns, plus --sample-id for grouped data.",
    "Declare a timestamp or explicitly choose observation_index": "Name the actual --timestamp column or use --time-basis observation_index for confirmed observation-index analysis.",
    "Confirmed fields do not match this source/plan": "Provide a source-matching --confirmed-plan or declare the confirmed roles directly.",
    "Explicit row range exceeds its bounded limit": "Use --rows START:STOP with nonnegative START and a span from 1 to 32768 rows.",
    "Selected source rows must be unique": "Use bounds within the source row count for --rows START:STOP.",
    "A source-bound existing split plan is required": "Set --scope-plan to the original source-matching ingestion plan for the requested --scope.",
    "Analysis roles differ from the existing split plan": "Match --features, --timestamp and --sample-id to the original --scope-plan.",
    "Explicit analysis scope conflicts with inherited partitions": "Preserve inherited partitions and pick the intended --scope.",
    "Inherited analysis split policy override conflict": "Remove --split-policy to inherit the verified policy.",
    "Period must be an integer": "Set --period to a confirmed integer of at least 2 observations.",
    "Declare the STL period in observations": "Pass --period with the confirmed number of observations in a cycle.",
    "Period range must be two increasing": "Pass --period-range with two increasing positive durations, for example 30min,2h if supported by the data.",
    "Declare physical period search bounds": "Pass --period-range LOWER,UPPER using two confirmed physical durations.",
    "Expected frequency must be a positive fixed duration": "Pass --expected-frequency with the confirmed positive fixed duration.",
    "Analysis exceeds 8 series or 4096 rows per entity": "Use --features to select at most 8 entity-feature series. For diagnostics, use --rows START:STOP or the authorized --scope to select at most 4096 rows per entity.",
    "Unknown or duplicate diagnostic method": "Run ai4ts-cli analyze capabilities --json and pass distinct supported names to --methods.",
    "Optional backend missing for": "Run ai4ts-cli analyze capabilities --json and use an environment where the requested backend is available.",
    "Baseline comparison requires the full": "Omit --rows and use the source-bound evaluation partitions.",
    "Confirm chronological or entity_chronological": "Set --split-policy chronological for one series or entity_chronological for within-entity evaluation.",
    "Confirm ordered forecast target features": "Declare confirmed forecast columns with --targets in their intended order.",
    "Targets must be an ordered unique subset": "Pass --targets as a unique ordered subset of --features.",
    "Unsupported baseline candidates": "Use --candidates last-value,seasonal-naive for the supported comparison.",
    "Declare seasonal_period in observations": "Pass --seasonal-period with the confirmed seasonal cycle length in observations.",
    "Seasonal period must be an integer": "Use a confirmed --seasonal-period of at least 2 observations.",
    "Baselines require valid, ordered, regular timestamps": "Check the --timestamp column per entity with ai4ts-cli data time-basis and verify the result before using it.",
    "An exact view selector is required": "Pair --view feature, entity or method with the matching --feature, --entity or --method argument.",
    "A future table is required": "Supply --future with the timestamps and declared forecast-time known covariates.",
    "n_pred_steps must be a positive integer": "Pass --n-pred-steps with a positive observation count.",
    "Select a nonempty ordered target subset": "Pass --targets as a nonempty ordered subset of --features.",
    "Selected features must be unique": "Use distinct --features and exclude the --sample-id and --timestamp columns.",
    "Specify distinct entity and timestamp columns": "Set --sample-id and --timestamp to distinct CSV headers.",
    "Supply a frequency when history has no": "Pass --frequency with the confirmed sampling cadence.",
    "Frequency must be positive": "Pass --frequency with a positive offset or duration that matches the source.",
    "Invalid frequency. Supply": "Set --frequency to the confirmed cadence as an offset or duration, for example 1h for hourly data.",
    "Future cannot contain target columns": "Remove the --targets columns from the --future CSV.",
    "Future contains columns absent from history": "Supply a --future CSV containing only columns declared in the history.",
    "Missing future columns": "Include the named columns in --future using data available at forecast time.",
    "Future may contain only": "Keep only the timestamp, entity identifier if declared, and known covariates in --future.",
    "Future must cover the same entities": "Match the --sample-id values in --future to the history.",
    "Future must have exactly": "Supply --future with the stated number of rows per entity to match --n-pred-steps.",
    "Future timestamps must continue": "Set --future timestamps to the next grid points after each entity's history at the confirmed --frequency.",
    "Unsupported file extension": "Pass a .csv file.",
    "Table mode requires feature columns only": "Use --mode samples to preserve CSV role columns.",
    "Table mode requires numeric CSV columns": "Use --mode table with a numeric feature-only CSV.",
    "not found in NPZ. Available keys:": "Set --key to the intended array from the listed keys.",
    "mode requires 2 dimensions": "For a 3D samples array, use --mode samples, or supply a 2D table.",
    "mode requires 3 dimensions": "For a 2D table, use --mode table, or supply a 3D sample array.",
    "ts_context_len must be": "Set --context-len to an integer of at least 2.",
    "No numeric feature columns found": "Check the CSV values and include at least one numeric measurement column.",
    "Failed to parse CSV file": "Check the reported CSV location, delimiter, quoting and encoding.",
    "CSV rows must have the header width": "Inspect the CSV for incorrect field counts or quoting.",
    "CSV must have unique nonempty columns": "Inspect the CSV header for empty or repeated column names.",
    "Invalid or empty physical timestamp": "Inspect the declared timestamp column for missing or unparseable clock values.",
    "Numeric epoch timestamps are not supported": "Convert source values using their verified epoch unit and pass the resulting clock column with --timestamp.",
    "Invalid/ambiguous/nonexistent timezone interpretation": "Inspect --timezone and the affected timestamps for invalid zones or daylight-saving gaps and folds.",
    "Missing, linked or oversized analysis JSON": "Inspect the selected JSON path, its size and whether it is a symlink.",
    "JSONDecodeError:": "Check the supplied JSON file at the reported line and column.",
    "UnicodeDecodeError:": "Check the input's encoding and supply a UTF-8 copy.",
    "Prior split roles/policy conflict": "Match --sample-id, --timestamp and --features to the verified --split-plan.",
    "Irregular sampling requires explicit record-index analysis": "Use --time-basis observation_index with --time-confirmation only if observation steps are intended. For physical time, inspect with ai4ts-cli data time-basis.",
    "Numeric timestamps need explicit upstream": "Convert the clock using its verified epoch unit and declare the converted column with --timestamp.",
    "Timestamp role conflicts with verified date-part composition": "Omit --timestamp to inherit the verified timestamp or pass the timestamp_col from result.json.",
    "Derived roles conflict with verified temporal semantics": "Compare the declared role flags to the result.json roles; omit redundant overrides.",
    "Derived roles conflict with reshape semantics": "Compare the declared role flags to result.json and use the verified reshaped roles.",
    "Merge derived roles conflict": "Compare the declared role flags to result.json and use the verified merged roles.",
    "Time choice belongs to a different task": "Supply a --time-selection for the intended task or explicitly reconfirm with --time-basis and --time-confirmation.",
    "Time selection roles changed": "Restore the confirmed roles or reconfirm --time-selection for the new roles.",
    "Changed input requires the verified temporal transition": "Pass the verified derived directory with --result.",
    "Time selection input does not match this source": "Use the original --input for --time-selection or supply the verified --result transition.",
    "Classification window cannot truncate samples": "Choose --window_size at least as long as the longest input sample.",
    "Window size must be a positive integer": "Use a positive integer --window_size.",
    "Preserving input evaluation splits is unsupported": "Keep the original evaluation split; merge only if a separate unsplit workflow is explicitly intended.",
    "Unknown training class in validation/test": "Inspect the --label values and the original training split for the unseen class. Keep evaluation rows isolated.",
    "exactly once with three nonempty roles": "Inspect the source-bound split for missing, repeated or empty row partitions.",
    "Analysis worker failed; inspect saved compute.stderr.log": "Inspect the worker log and the recorded analysis stage before planning any new run.",
    "Chat session is not initialized": "Use the ID from ai4ts-cli service learn or ai4ts-cli service restore with --session-id.",
    "File exceeds the maximum size limit": "Check FILE's size and supply an upload under the reported limit without changing evaluation partitions.",
    "Service did not return a session ID": "Inspect the service endpoint with ai4ts-cli config show and check the service status.",
    "No saved evidence matches this selector": "Use --view summary to find available selector values in the existing --analysis directory.",
    "Confirm entity, timestamp and ordered feature roles": "Use --timestamp and --features and, for grouped data, the command's sample ID option (--sample_id for data plan, --sample-id for data time-basis).",
    "Unsupported time selection schema": "Supply the time_selection object written by ai4ts-cli data plan or redeclare with --time-basis and --time-confirmation.",
    "Time selection content changed": "Restore the exact saved --time-selection or reconfirm material changes with --time-basis and --time-confirmation.",
    "Time selection operation context changed": "Inspect --time-selection and reconfirm the operation and its consequences before using it.",
    "Time selection origin/input does not match": "Check --time-selection against the original source and select its matching verified --result.",
    "Verified transformation differs from the confirmed grid": "Compare --time-selection to the result.json grid and use the matching --result.",
    "Verified transformation uses another grid origin": "Check the grid origin in --time-selection against result.json.",
    "Verified aggregation/exclusion differs from the confirmed choice": "Check reducers and excluded columns in --time-selection against result.json.",
    "Observation-index choice does not authorize": "Use the original --input with its saved --time-selection, or explicitly confirm the new grid.",
    "Verified timezone differs from": "Use the verified --result matching the timezone in --time-selection.",
    "Grid declaration must be an object": "Correct the grid object inside --time-selection or redeclare with --time-basis and --time-confirmation.",
    "No space left on device": "Check available storage and use a writable --output on a volume with sufficient space.",
    "Unsupported array shape": "Use an array shaped [steps, features] or [samples, steps, features] for --format csv.",
    "Duplicate timestamps within a sample": "Inspect the named time role with ai4ts-cli data time-basis. Confirm which reading to keep before using ai4ts-cli data temporal plan --duplicate-policy.",
    "Two entities cannot form three independent splits": "For --split_policy entity, include enough independent source entities for train, validation and test.",
    "Cannot locate the active ai4ts package": "Run ai4ts-cli version in the environment that runs analyze plan.",
    "Plan kind does not match the selected analysis operation": "Supply the matching ready plan.json to --plan.",
    "Invalid declaration file": "Check the selected JSON declaration's path, size and file type.",
    "A JSON object declaration is required": "Supply a JSON object in the selected declaration file.",
    "Choose normalize, regularize or aggregate": "Set --mode normalize, --mode regularize, or --mode aggregate according to the confirmed operation.",
    "Unsupported duplicate policy": "Use --duplicate-policy error, keep-first or keep-last according to the confirmed duplicate policy.",
    "window_stride must be a positive integer": "Set --window-stride to an integer of at least 1.",
    "window_phase must be 'split' or 'aligned'": "Set --window-phase split or --window-phase aligned.",
    "anomaly_rate must be in (0,1)": "Use --anomaly_rate with a confirmed rate strictly between 0 and 1.",
    "CSV must contain data": "Check that the --input CSV has observations after the header.",
    "CSV file contains no data rows": "Check that the CSV has observations after the header.",
    "CSV file must have at least one column": "Check the CSV header and delimiter.",
    "timesteps exceeds ts_context_len": "Set --context-len to at least the stated sample length for --mode samples.",
    "Column roles must be distinct, present, and include numeric features": "Check the declared role names against the CSV header and use distinct numeric measurement features.",
    "Invalid confirmed reshape plan": "Pass a verified reshape plan.json from this source to --confirmed-plan.",
    "Confirmed reshape plan belongs to another source": "Use the --input bound to --confirmed-plan or declare the confirmed roles for this source anew.",
    "Role columns must be distinct strings": "Use different source columns for --timestamp, --variable, --value and any other role flags.",
    "Confirm blank-unit records": "Review the cited variable and supply confirmed unit evidence with --units or correct the source unit column.",
    "Each source must be an object": "In --sources, supply an array of JSON objects under the sources key.",
    "Choose one derived parent per source": "Keep one of temporal_result or reshape_result in the source entry in --sources.",
    "Covariates must be a mapping": "Use a --covariates JSON object keyed by covariate name.",
    "Covariates must name selected non-target features": "Match --covariates keys to confirmed --features outside --targets.",
    "Unit declaration names an unselected feature": "Match the --units declaration keys to the selected measurements.",
    "Selected analysis scope is empty": "Inspect the source and --scope-plan for rows in the requested --scope. Adjust --rows only within that same authorized scope.",
}


def present_error(message):
    for fragment, remedy in REMEDIES.items():
        if fragment in message:
            return f"{message.rstrip('. ')}. {remedy}"
    return message


def temporal_preparation(step, params):
    """Render the existing approved temporal preparation choice as a command template."""
    if not isinstance(step, dict) or step.get("operation") != "temporal":
        return step
    # The temporal planner supports raw input, reshape and merge lineage.
    # A second temporal transformation requires a new verified plan.
    if params.get("temporal_result") or not any(
        params.get(key) for key in ("reshape_result", "merge_result", "input_path")
    ):
        return step
    args = ["ai4ts-cli", "data", "temporal", "plan", "--mode", step["mode"]]
    for key in ("reshape_result", "merge_result", "input_path"):
        if params.get(key):
            args.extend(["--input" if key == "input_path" else "--" + key.replace("_", "-"), params[key]])
            break
    for key in ("sample_id", "timestamp", "label", "features"):
        if params.get(key):
            args.extend(["--" + key.replace("_", "-"), params[key]])
    if step.get("timezone"):
        args.extend(["--timezone", step["timezone"]])
    grid = step.get("grid") or {}
    for key in ("frequency", "origin", "reducers", "drop_columns"):
        value = grid.get(key)
        if value:
            if key == "reducers":
                value = ",".join(f"{name}={method}" for name, method in value.items())
            elif key == "drop_columns":
                value = ",".join(value)
            args.extend(["--" + key.replace("_", "-"), value])
    from .answers import beside

    return join([*args, "--output", beside(params, "temporal-plan"), "--json"])


def presentation(result, params, *, summary=False):
    """Add remedies to displayed diagnostics while retaining the saved records."""
    shown = dict(result)
    if result.get("error"):
        shown["error"] = present_error(result["error"])
    if result.get("missing"):
        shown["missing"] = present_error(result["missing"])
    for key in ("errors", "unresolved"):
        if result.get(key):
            shown[key] = [present_error(message) for message in result[key]]
    if result.get("partial_evidence") and result.get("error"):
        log = Path(result["partial_evidence"]) / "worker.stderr.log"
        if log.is_file():
            shown["error"] += f" Inspect worker diagnostics in {quote(str(log))}."
    if (
        result.get("error")
        and shown["error"] == result["error"]
        and (params.get("result_path") or (params.get("analysis") and not result.get("analysis")))
    ):
        path = quote(str(params.get("result_path") or params["analysis"]))
        shown["error"] += f" Inspect the manifest, source bindings and files in {path} against this check."
    if result.get("analysis") and result.get("error"):
        log = Path(result["analysis"]) / "compute.stderr.log"
        if log.is_file():
            shown["error"] += f" Inspect worker diagnostics in {quote(str(log))}."
    if summary and result.get("next_step"):
        step = temporal_preparation(result["next_step"], params)
        if isinstance(step, str):
            planned = split(step)[split(step).index("--output") + 1]
            shown["next_steps"] = [
                step,
                (
                    f"ai4ts-cli data temporal run --input SOURCE_CSV --plan {quote(planned + '/plan.json')} "
                    "--output NEW_RESULT_DIR --json"
                ),
                "ai4ts-cli data inspect --result NEW_RESULT_DIR --json",
                "After verification, pass --result NEW_RESULT_DIR and the saved --time-selection to data plan.",
            ]
    return shown
