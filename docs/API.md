# Utility API reference

Package `__init__.py` modules (`utils/paths`, `utils/parsing`, `utils/ml`, `utils/pdf`) re-export public symbols for top-level imports.

## 1. Resource policy and storage roots (`utils/limits.py`)

Storage roots: `PROJECT_ROOT`, `DATASETS_DIR` (`Datasets/`), `REPORTS_DIR` (`Reports/`), `MODELS_DIR` (`Models/`), `REPORT_TEMPLATES_DIR` (`Reports/templates/`).

Limits (`ResourcePolicy` and module constants):
- `MAX_UPLOAD_BYTES = 200 * 1024 * 1024` (200 MB), `MAX_AGGREGATE_UPLOAD_BYTES = 250 * 1024 * 1024` (250 MB), `MAX_UPLOAD_FILES = 20`
- `MAX_INGESTION_ROWS = 1_000_000`, `MAX_COMBINED_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`
- `MAX_DATAFRAME_MEMORY_BYTES = 400 * 1024 * 1024` (400 MB deep RAM), `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`
- `MAX_MODEL_FILE_SIZE = 100 * 1024 * 1024` (100 MB), `MAX_VISUALIZATION_ROWS = 25_000`, `MAX_ANALYSIS_ROWS = 50_000`

Formats and exceptions: `TABULAR_EXTENSIONS`, `TEXT_EXTENSIONS`, `DOCUMENT_EXTENSIONS`, `UnstructuredInputError(ValueError)` (carries `.raw_text` and `.filename` for unstructured local text, PDF, and HTML bytes).

## 2. Ingestion, path safety, and normalization

- `read_tabular(source, filename=None, max_rows=None, sep=None) -> pd.DataFrame` (`utils/paths/readers.py`): validates byte, row, column, cell, memory, ZIP-bomb, and XML DTD bounds. Raises `ValueError` on policy violations or `UnstructuredInputError` for unstructured input.
- `list_sqlite_tables(db_path)` and `read_sqlite_query(db_path, query) -> pd.DataFrame` (`utils/paths/readers.py`): open SQLite files in `?mode=ro` URI mode with a read-only `set_authorizer()` callback and enforce size, row, column, cell, and deep RAM caps.
- `read_dataset(dataset, max_rows=None) -> pd.DataFrame` (`utils/paths/readers.py`): resolves `dataset` inside `DATASETS_DIR` and calls `read_tabular()`.
- `resolve_dataset_path(dataset) -> Path` (`utils/paths/resolution.py`): rejects `..`, drive-relative paths, `:` (Windows ADS), and Windows reserved device stems (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`).
- `safe_stem(value, fallback="model", max_len=100) -> str` (`utils/paths/security.py`): restricts stems to `[A-Za-z0-9-_ ]` with reserved-name and length checks.
- `get_unique_filename(filename, directory=None, extra_names=None) -> str` (`utils/paths/resolution.py`): thread-locked collision-safe allocation (defaults to `DATASETS_DIR` when `directory=None`) with `O_CREAT | O_EXCL` `.reserve` markers; pair with `release_filename_reservation()` on abort.
- `atomic_write(target_path, content, mode="w", encoding="utf-8") -> None` (`utils/paths/io.py`): writes a temporary file and replaces via `os.replace`, clearing any reservation marker.
- `delete_dataset(filename, directory=None) -> bool` (`utils/paths/io.py`; defaults to `DATASETS_DIR` when `directory=None`).
- `normalize_and_deduplicate_columns(df)` and `sanitize_for_csv_export(df)` (`utils/frames.py`): normalizes headers (`unnamed`, `_2`, ...) and escapes `=`, `+`, `-`, `@`, `\t`, `\r` prefixes on CSV export.
- `merge_frames(frames) -> pd.DataFrame` (`utils/batch.py`): concatenates `(filename, df)` pairs with a collision-free provenance column.

## 3. Session identity and caching (`utils/dataset_ui.py`)

- `dataset_fingerprint(dataset, force_refresh=False) -> str`: file SHA-256 cached by `(path, mtime_ns, size)`.
- `dataframe_fingerprint(df) -> str`: SHA-256 over shape, columns, dtypes, and row values.
- `results_match_active(results, selected_file, df=None) -> bool`: verifies cached ML/PDF results match the active file and fingerprint.
- `BoundedDatasetMemoryCache(max_bytes=256 * 1024 * 1024)`: thread-safe LRU cache with deep-copy-on-read isolation.
- `load_dataset_cached(dataset, max_rows=None)` and `save_and_activate_dataset(df, filename, sanitize=True)`.

## 4. Quality, privacy, and cleaning (`utils/quality.py`, `utils/privacy.py`, `utils/preprocessing.py`)

- `quality_metrics(df) -> dict[str, Any]` and `quality_index(df) -> float` (`utils/quality.py`): return `rows`, `cols`, `missing_cells`, `duplicate_rows`, `completeness`, `uniqueness`, `index` (`(completeness + uniqueness) / 2`), and `is_empty`.
- `detect_sensitive_columns(df) -> dict[str, str]` (`utils/privacy.py`): heuristic PII and secret checks across column names and up to `SAMPLE_ROWS = 100` rows.
- `remove_duplicates(df)`, `fill_missing_values(df, numeric_strategy="mean", categorical_strategy="mode", datetime_strategy="ffill")`, `drop_missing_values(df, threshold=None)` (`utils/preprocessing.py`).

## 5. EDA and feature engineering (`utils/eda_logic.py`, `utils/feature_engineering.py`)

- `calculate_vif(df, numeric_cols) -> pd.DataFrame`: returns `["Feature", "R² with other features", "VIF", "Multicollinearity Severity"]`.
- `detect_tukey_outliers(df, column, k=1.5)` and `compute_outlier_summary(df, columns=None, k=1.5)` (`utils/eda_logic.py`).
- `calculate_anova(df, group_col, num_target) -> tuple[float, float, str, pd.DataFrame]` (`utils/eda_logic.py`).
- `scale_features`, `encode_features`, `transform_power`, `create_interaction_feature`, `compute_mutual_information` (`utils/feature_engineering.py`).

## 6. Dataset comparison and drift (`utils/compare_logic.py`)

- `schema_diff(df_a, df_b) -> tuple[list[str], list[str], list[str]]`: returns sorted `(common, only_a, only_b)`.
- `benjamini_hochberg_correction(p_values) -> list[float]`: monotonic BH-FDR $q$-values in $[0.0, 1.0]$.
- `column_drift_rows(df_a, df_b, max_rows=50_000, random_state=42) -> list[dict[str, Any]]`: computes dtype, missingness, mean/std shifts, KS with BH-FDR (`q < 0.05`), and categorical TVD (`>= 0.20`).

## 7. Machine learning and model security (`utils/ml/`, `utils/model_security.py`)

- `detect_problem_type(df, target_col)`, `is_likely_id_column(df, col)`, and `coerce_and_validate_inference_features(df, bundle, feature_cols=None)` (`utils/ml/features.py`).
- `train_and_evaluate_model(df, target_col, feature_cols, model_name, problem_type, test_size=0.2, random_state=42, time_series_cv=False) -> dict[str, Any]` (`utils/ml/training.py`): splits first, fits `ColumnTransformer` and estimator `Pipeline` alongside a `Dummy` baseline, runs CV, computes binary OOF probabilities, and extracts importances (`utils/ml/importances.py`).
- `evaluate_threshold_metrics(y_true, y_proba, classes, threshold=0.50, positive_class=None) -> dict[str, Any]` (`utils/ml/thresholds.py`): returns accuracy, weighted/macro/positive metrics, confusion matrix, and MCC.
- `predict_with_model(bundle, df, feature_cols=None, threshold_override=None) -> pd.DataFrame` (`utils/ml/inference.py`): validates schema and finiteness, applies threshold, detects unseen categories (`detect_inference_category_drift`), and appends `prediction`.
- `generate_standalone_inference_code(bundle, sample_df=None, model_rel_path="model.joblib") -> str` (`utils/ml/export.py`): generates standalone CLI scorer with HMAC verification (`CALIPER_SIGNING_KEY_PATH`).
- `save_trained_model(res, model_name, directory=None) -> Path` and `load_trained_model(path, require_signature=True, allowed_dir=None, trusted=False) -> ModelArtifactBundle` (`utils/ml/persistence.py`, backed by `sign_model_artifact` and `verify_model_artifact_signature` in `utils/model_security.py`).

## 8. Sampling, charts, PDF reporting, and theme

- `sample_for_visualization(df, max_rows=25_000, random_state=42)` and `sample_for_analysis(df, max_rows=50_000, random_state=42)` (`utils/sampling.py`).
- `create_hygiene_gauge`, `create_histogram_plot`, `create_box_violin_plot`, `create_scatter_plot`, `create_bar_count_plot`, `downsample_timeseries`, `create_line_chart`, `create_pie_treemap_plot`, `create_correlation_heatmap` (`utils/charts.py`).
- `generate_pdf_report(df, dataset_name, report_title="Executive Data Analytics Report", author_name="Caliper", include_charts=True, source_rows=None, analyzed_rows=None, excluded_columns=None) -> bytes` (`utils/pdf/builder.py`) and `validate_report_template(config)` (`utils/pdf/formatting.py`).
- `sanitize_error_message`, `page_header`, `section_card_header`, `metric_card`, `style_plotly_fig` (`utils/theme.py`).
- `get_logger(module)`, `bind_run_context(entry_point, run_id=None)`, `run_context(entry_point, run_id=None)`, `log_event(logger, level, event, **fields)`, `timed_operation(logger, event, level=INFO, **fields)` (`utils/logsys.py`): stderr JSON or text logging with run context, secret/PII redaction, `CALIPER_LOG_LEVEL` (default `WARNING`), and `CALIPER_LOG_FORMAT` (`json` default or `text`).

## 9. Release-gate SDK and CLI (`src/caliper/`, `utils/checks.py`)

- `caliper` top-level exports load lazily via PEP 562 (`caliper.__getattr__`) so lightweight submodules (`caliper.bundle.verify`, `caliper.release`, `caliper.io.limits`, `caliper verify`, `caliper release check`, `caliper keygen`) execute without importing `pandas`, `numpy`, `scipy`, `scikit-learn`, or `joblib`.
- `CheckStatus` (`PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, `ERROR`) and frozen `CheckResult(check_id, status, message, metric=None, threshold=None, check_version="1", sufficient_evidence=True, evidence=..., details=...)` (`src/caliper/results.py`, re-exported via `caliper` and `utils/checks.py`).
- `AuditPolicy`, `EvaluationPolicy`, `DriftPolicy`, `ReleasePolicy`, `load_policy(path=None)`, `load_evaluation_policy(path=None)`, `load_drift_policy(path=None)`, and `load_release_policy(path=None)` (`src/caliper/policy.py`): loads `[audit]`, `[features]`, `[evaluation]`, `[drift]`, and `[release]` thresholds from `caliper.toml` via `tomllib`.
- `caliper.audit(...)` / `run_audit(...)` (`src/caliper/audit/`): enforces duplicate overlap, conflicting labels, group leakage (cross-split and per-fold), temporal leakage (ordering, duration embargo, label windows), feature contracts, target-proxy screening, and schema novelty.
- `caliper.splitting` (`src/caliper/splitting/`): `group_holdout_split`, `group_kfold_split`, `stratified_group_kfold_split`, `time_holdout_split`, plus `build_cv_splits` and `collect_oof_predictions` returning out-of-fold predictions and exact validated indices (`CrossFitResult`).
- `caliper.evaluate(...) -> EvaluationReport` (`src/caliper/evaluation/`): runs leak-free CV, cross-fitted sigmoid/isotonic probability calibration with `"uniform"` or `"quantile"` ECE binning (`calibration_binning`) + `adaptive_ece`, OOF-frozen threshold tuning, dummy baselines, bounded worst-slice row/group-clustered bootstrap CIs (`slice_metric` across `accuracy`/`f1`/`f1_macro`/`recall`/`precision`/`balanced_accuracy`), and regression residual evaluation.
- `caliper.compare_splits(...) -> CompareSplitsReport` (`src/caliper/evaluation/optimism.py`): measures the optimism gap across paired random vs. equal-pool chronological or group splits with Student-$t$ or overlap-adjusted HAC CIs (`overlap_hac_t`) and fail-closed `INCONCLUSIVE` exit code (`1`).
- `caliper.drift(...)` / `run_drift(...) -> DriftReport` (`src/caliper/drift/`): evaluates KS + BH-FDR, IQR-normalized Wasserstein-1, categorical TVD, unseen-category rates, missingness shifts, reusable JSON reference profiles (`build_reference_profile`, `save_reference_profile`, `load_reference_profile`), and optional multivariate domain-classifier AUC.
- `caliper.bundle` & `caliper.release_check(...)` ([`src/caliper/bundle/`](../src/caliper/bundle/__init__.py), [`src/caliper/release.py`](../src/caliper/release.py)): `generate_ed25519_keypair`, `package_bundle`, `verify_bundle`, `load_model`, `build_model_card`, `canonical_json_bytes`, and `release_check` returning `APPROVED` / `REJECTED` / `INCONCLUSIVE`.
- CLI subcommands (`src/caliper/cli.py`, `[project.scripts]`): `caliper audit`, `caliper evaluate`, `caliper compare-splits`, `caliper drift`, `caliper keygen`, `caliper package`, `caliper verify`, and `caliper release check` with `--json`, `--output`, `--no-timestamp`, and exit codes `0` (pass), `1` (gate failed / inconclusive), `2` (bad input), `3` (runtime error), `4` (bundle verification / signature error).
