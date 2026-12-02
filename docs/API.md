# Caliper — Utility API Reference

Package `__init__.py` modules (`utils/paths`, `utils/parsing`, `utils/ml`, `utils/pdf`) re-export all public symbols for top-level imports.

## 1. Resource Policy & Storage Roots (`utils/limits.py`)

- **Roots:** `PROJECT_ROOT`, `DATASETS_DIR` (`Datasets/`), `REPORTS_DIR` (`Reports/`), `MODELS_DIR` (`Models/`), `REPORT_TEMPLATES_DIR` (`Reports/templates/`), `CONVERSIONS_MANIFEST` (`Datasets/.conversions.json`)
- **Ceilings (`ResourcePolicy` & module constants):**
  - `MAX_UPLOAD_BYTES = 200 * 1024 * 1024` (200 MB), `MAX_AGGREGATE_UPLOAD_BYTES = 250 * 1024 * 1024` (250 MB), `MAX_UPLOAD_FILES = 20`
  - `MAX_INGESTION_ROWS = 1_000_000`, `MAX_COMBINED_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`
  - `MAX_DATAFRAME_MEMORY_BYTES = 400 * 1024 * 1024` (400 MB deep RAM), `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`
  - `MAX_MODEL_FILE_SIZE = 100 * 1024 * 1024` (100 MB), `MAX_VISUALIZATION_ROWS = 25_000`, `MAX_ANALYSIS_ROWS = 50_000`
- **Formats & exceptions:** `TABULAR_EXTENSIONS`, `TEXT_EXTENSIONS`, `DOCUMENT_EXTENSIONS`, `AIConversionRequired(ValueError)` (carries `.raw_text`, `.filename` for unstructured local text/PDF/HTML bytes).

## 2. Ingestion, Path Safety & Normalization

- `read_tabular(source, filename=None, max_rows=None, sep=None) -> pd.DataFrame` (`utils/paths/readers.py`): Enforces byte, row, column, cell, memory, ZIP-bomb, and XML DTD bounds. Raises `ValueError` on policy violations or `AIConversionRequired` for unstructured inputs.
- `read_dataset(dataset, max_rows=None) -> pd.DataFrame` (`utils/paths/readers.py`): Resolves `dataset` inside `DATASETS_DIR` and delegates to `read_tabular()`.
- `resolve_dataset_path(dataset) -> Path` (`utils/paths/resolution.py`): Rejects `..`, drive-relative paths, `:` (Windows ADS), and Windows reserved device stems (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`).
- `safe_stem(value, fallback="model", max_len=100) -> str` (`utils/paths/security.py`): Restricts stems to `[A-Za-z0-9-_ ]` with reserved-name and length guards.
- `get_unique_filename(filename, directory=None, extra_names=None) -> str` (`utils/paths/resolution.py`): Thread-locked collision-safe allocation (defaults to `DATASETS_DIR` when `directory=None`) using `O_CREAT | O_EXCL` `.reserve` markers; pair with `release_filename_reservation()` on abort.
- `atomic_write(target_path, content, mode="w", encoding="utf-8") -> None` (`utils/paths/io.py`): Writes temp file and replaces via `os.replace`, clearing any reservation marker.
- `cleanup_storage(...) -> list[str]` & `delete_dataset(filename, directory=None) -> bool` (`utils/paths/io.py`; `delete_dataset` defaults to `DATASETS_DIR` when `directory=None`)
- `cached_load_dataframe(file_payload, file_name) -> pd.DataFrame` (`utils/parsing/cache.py`): `@st.cache_data(ttl=3600, max_entries=50)` parser dispatcher enforcing upload size, row, column, cell, and `MAX_DATAFRAME_MEMORY_BYTES` limits.
- `normalize_and_deduplicate_columns(df)` & `sanitize_for_csv_export(df)` (`utils/frames.py`): Normalizes headers (`unnamed`, `_2`, ...), and escapes `=`, `+`, `-`, `@`, `\t`, `\r` prefixes on CSV export.
- `merge_frames(frames) -> pd.DataFrame` (`utils/batch.py`): Concatenates `(filename, df)` pairs with a collision-free provenance column.

## 3. Session Identity & Caching (`utils/dataset_ui.py`)

- `dataset_fingerprint(dataset, force_refresh=False) -> str`: File SHA-256 cached by `(path, mtime_ns, size)`.
- `dataframe_fingerprint(df) -> str`: SHA-256 over shape, columns, dtypes, and row contents.
- `results_match_active(results, selected_file, df=None) -> bool`: Verifies cached ML/PDF results match active file and fingerprint.
- `BoundedDatasetMemoryCache(max_bytes=256 * 1024 * 1024)`: Thread-safe LRU cache with deep-copy-on-read isolation.
- `load_dataset_cached(dataset, max_rows=None)` & `save_and_activate_dataset(df, filename, sanitize=True)`.

## 4. Quality, Privacy & Cleaning (`utils/quality.py`, `utils/privacy.py`, `utils/preprocessing.py`)

- `quality_metrics(df) -> dict[str, Any]` & `quality_index(df) -> float` (`utils/quality.py`): Returns `rows`, `cols`, `missing_cells`, `duplicate_rows`, `completeness`, `uniqueness`, `index` (`(completeness + uniqueness) / 2`), and `is_empty`.
- `detect_sensitive_columns(df) -> dict[str, str]`, `apply_exclusions(df, excluded_columns) -> tuple[pd.DataFrame, bool]`, `detect_sensitive_text(raw_text) -> list[str]` (`utils/privacy.py`): Heuristic PII/secret screening across column names and up to `SAMPLE_ROWS = 100` rows (or 50,000 chars).
- `remove_duplicates(df)`, `fill_missing_values(df, numeric_strategy="mean", categorical_strategy="mode", datetime_strategy="ffill")`, `drop_missing_values(df, threshold=None)` (`utils/preprocessing.py`).

## 5. EDA & Feature Engineering (`utils/eda_logic.py`, `utils/feature_engineering.py`)

- `calculate_vif(df, numeric_cols) -> pd.DataFrame`: Returns `["Feature", "R² with other features", "VIF", "Multicollinearity Severity"]`.
- `detect_tukey_outliers(df, column, k=1.5)`, `compute_outlier_summary(df, columns=None, k=1.5)` (`utils/eda_logic.py`).
- `calculate_anova(df, group_col, num_target) -> tuple[float, float, str, pd.DataFrame]` (`utils/eda_logic.py`).
- `scale_features`, `encode_features`, `transform_power`, `create_interaction_feature`, `compute_mutual_information` (`utils/feature_engineering.py`).

## 6. Dataset Comparison & Drift (`utils/compare_logic.py`)

- `schema_diff(df_a, df_b) -> tuple[list[str], list[str], list[str]]`: Returns sorted `(common, only_a, only_b)`.
- `benjamini_hochberg_correction(p_values) -> list[float]`: Monotonic BH-FDR $q$-values in $[0.0, 1.0]$.
- `column_drift_rows(df_a, df_b, max_rows=50_000, random_state=42) -> list[dict[str, Any]]`: Evaluates dtype, missingness, mean/std shifts, KS + BH-FDR (`q < 0.05`), and categorical TVD (`>= 0.20`).

## 7. Machine Learning & Model Security (`utils/ml/`, `utils/model_security.py`)

- `detect_problem_type(df, target_col)` & `is_likely_id_column(df, col)` (`utils/ml/features.py`)
- `train_and_evaluate_model(df, target_col, feature_cols, model_name, problem_type, test_size=0.2, random_state=42, time_series_cv=False) -> dict[str, Any]` (`utils/ml/training.py`): Splits first, fits `ColumnTransformer` + estimator `Pipeline` with `Dummy` baseline, runs CV, computes binary OOF probabilities, and extracts importances (`utils/ml/importances.py`).
- `evaluate_threshold_metrics(y_true, y_proba, classes, threshold=0.50, positive_class=None) -> dict[str, Any]` (`utils/ml/thresholds.py`): Accuracy, weighted/macro/positive metrics, confusion matrix, and MCC.
- `predict_with_model(bundle, df, feature_cols=None, threshold_override=None) -> pd.DataFrame` (`utils/ml/inference.py`): Enforces schema/finiteness, applies threshold, detects unseen categories (`detect_inference_category_drift`), and appends `prediction`.
- `generate_standalone_inference_code(bundle, sample_df=None, model_rel_path="model.joblib") -> str` (`utils/ml/export.py`): Emits standalone CLI scorer with HMAC verification (`CALIPER_SIGNING_KEY_PATH`).
- `save_trained_model(res, model_name, directory=None) -> Path` & `load_trained_model(path, require_signature=True, allowed_dir=None, trusted=False) -> ModelArtifactBundle` (`utils/ml/persistence.py`, backed by `sign_model_artifact` / `verify_model_artifact_signature` in `utils/model_security.py`).

## 8. Sampling, Charts, PDF Reporting & Theme

- `sample_for_visualization(df, max_rows=25_000, random_state=42)` & `sample_for_analysis(df, max_rows=50_000, random_state=42)` (`utils/sampling.py`)
- `create_hygiene_gauge`, `create_histogram_plot`, `create_box_violin_plot`, `create_scatter_plot`, `create_bar_count_plot`, `downsample_timeseries`, `create_line_chart`, `create_pie_treemap_plot`, `create_correlation_heatmap` (`utils/charts.py`)
- `generate_pdf_report(df, dataset_name, report_title="Executive Data Analytics Report", author_name="Caliper", include_ai_insights=None, include_charts=True, source_rows=None, analyzed_rows=None, excluded_columns=None) -> bytes` (`utils/pdf/builder.py`) & `validate_report_template(config)` (`utils/pdf/formatting.py`)
- `safe_error_boundary`, `sanitize_error_message`, `page_header`, `section_card_header`, `metric_card`, `style_plotly_fig` (`utils/theme.py`)
- `get_logger(module)`, `bind_run_context(entry_point, run_id=None)`, `run_context(entry_point, run_id=None)`, `log_event(logger, level, event, **fields)`, `timed_operation(logger, event, level=INFO, **fields)` (`utils/logsys.py`): Structured JSON/text stderr telemetry with run context, secret/PII redaction, `CALIPER_LOG_LEVEL` (default `WARNING`), and `CALIPER_LOG_FORMAT` (`json` default or `text`).
