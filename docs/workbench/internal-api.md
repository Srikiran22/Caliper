# Internal Workbench API Reference (`utils/`)

> **Internal / Unsupported Outside Workbench:** Modules under `utils/` live at the repository root and are **not** shipped in the `caliper` wheel/sdist distribution. External Python callers and CI automation must use the supported SDK ([Python SDK API](../reference/python-api.md)) and CLI ([CLI Reference](../reference/cli.md)).

`utils/` serves two distinct roles during the incremental modularization defined in [ADR-007](../decisions/0007-sdk-and-thin-ui-boundary.md):

1. **Workbench Application Services (`33` modules + `app.py` / `pages/`):** Genuine interactive UI, caching, charting, EDA, feature engineering, workbench ML training, HMAC local artifact security, and ReportLab PDF generation modules. These implement workbench features rather than SDK wrapping and are **not** slated for deletion.
2. **SDK Compatibility Shims & Hybrid Wrappers (`utils/checks.py`, `utils/frames.py`, `utils/limits.py`, `utils/parsing/*`, `utils/compare_logic.py`, `utils/paths/*`):** Forwarding shims bridging internal workbench callers to canonical `caliper` SDK implementations (`caliper.results`, `caliper.io`, `caliper.drift`). External callers must migrate directly to `caliper.*`.

## 1. Resource Roots & Ingestion Wrappers (`utils/limits.py`, `utils/frames.py`, `utils/parsing/`, `utils/paths/`)

- Canonical byte, row, column, cell, and deep-RAM bounds live in `src/caliper/io/limits.py`.
- `utils/limits.py` re-exports those canonical limits (`ResourcePolicy`, `MAX_*`, `UnstructuredInputError`, `MissingOptionalDependencyError`) and adds workbench storage roots: `PROJECT_ROOT`, `DATASETS_DIR` (`Datasets/`), `REPORTS_DIR` (`Reports/`), `MODELS_DIR` (`Models/`), and `REPORT_TEMPLATES_DIR`.
- Pure compatibility shims (bridge only; use `caliper.*` for new code):
  - `utils/checks.py` -> re-exports `CheckResult`, `CheckStatus` from `caliper.results`.
  - `utils/frames.py` -> re-exports `normalize_and_deduplicate_columns`, `sanitize_for_csv_export`, and cell helpers from `caliper.io.frames`.
  - `utils/parsing/bounds.py`, `delimited.py`, `json_stream.py` -> forward delimited bounds, CSV/TSV sniffing, and JSON streaming to `caliper.io.*`.
  - `utils/parsing/structured.py` -> forwards JSON/JSONL/Parquet readers to `caliper.io.structured` and provides workbench `_read_pdf_from_buffer()`.
- Workbench path & SQLite safety (`utils/paths/`, `utils/markup_parsing.py`, `utils/batch.py`):
  - `read_tabular`, `read_dataset`, `list_sqlite_tables`, `read_sqlite_query` (`?mode=ro` + read-only `set_authorizer`), `resolve_dataset_path`, `safe_stem`, `get_unique_filename`, `release_filename_reservation`, `atomic_write`, `delete_dataset`, `merge_frames`.

## 2. Session State, Quality, Privacy, and Cleaning

- `utils/dataset_ui.py` (UI layer): `dataset_fingerprint`, `dataframe_fingerprint`, `results_match_active`, `BoundedDatasetMemoryCache(max_bytes=256 * 1024 * 1024)`, `load_dataset_cached`, `save_and_activate_dataset`.
- `utils/quality.py`: `quality_metrics(df)` and `quality_index(df)` (also aliased as `hygiene_metrics` / `hygiene_index`).
- `utils/privacy.py`: `detect_sensitive_columns(df)` (heuristic PII/secret scanner across names and 100 sample rows).
- `utils/preprocessing.py`: `remove_duplicates`, `fill_missing_values`, `drop_missing_values`.

## 3. EDA, Feature Engineering & UI Drift View

- `utils/eda_logic.py`: `calculate_vif`, `detect_tukey_outliers`, `compute_outlier_summary`, `calculate_anova`.
- `utils/feature_engineering.py`: `scale_features`, `encode_features`, `transform_power`, `create_interaction_feature`, `compute_mutual_information`.
- `utils/compare_logic.py`: Delegates KS, BH-FDR (`benjamini_hochberg_correction`), TVD, and `schema_diff` to `caliper.drift`, and exposes workbench table helper `column_drift_rows()`.

## 4. Workbench Machine Learning & Local HMAC Security (`utils/ml/`, `utils/model_security.py`)

- `utils/ml/features.py`: `detect_problem_type`, `is_likely_id_column`, `coerce_and_validate_inference_features`.
- `utils/ml/training.py`: `train_and_evaluate_model(...)`.
- `utils/ml/thresholds.py`: `evaluate_threshold_metrics`, `apply_binary_threshold`, `infer_default_positive_class`, `resolve_positive_class`.
- `utils/ml/inference.py`: `predict_with_model`, `detect_inference_category_drift`.
- `utils/ml/export.py`: `generate_standalone_inference_code` (HMAC-verified CLI export).
- `utils/ml/persistence.py` & `utils/model_security.py`: `save_trained_model`, `load_trained_model`, `list_saved_models`, `sign_model_artifact`, `verify_model_artifact_signature` (single-host `HMAC-SHA256` against `Models/.model_signing_key`, distinct from SDK Ed25519 bundles).

## 5. Sampling, Visualization, PDF Reporting & Observability

- `utils/sampling.py`: `sample_for_visualization(max_rows=25_000)`, `sample_for_analysis(max_rows=50_000)`.
- `utils/charts.py`: `create_hygiene_gauge`, `create_histogram_plot`, `create_box_violin_plot`, `create_scatter_plot`, `create_bar_count_plot`, `downsample_timeseries`, `create_line_chart`, `create_pie_treemap_plot`, `create_correlation_heatmap`.
- `utils/pdf/`: `generate_pdf_report`, `validate_report_template`.
- `utils/theme.py` (UI layer): `sanitize_error_message`, `page_header`, `section_card_header`, `metric_card`, `style_plotly_fig`.
- `utils/logsys.py`: `get_logger`, `bind_run_context`, `run_context`, `log_event`, `timed_operation`.
