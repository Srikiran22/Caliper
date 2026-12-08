# Internal Workbench API Reference (`workbench/`)

> **Internal / Unsupported Outside Workbench:** Modules under `workbench/` live at the repository root and are **not** shipped in the `caliper` wheel/sdist distribution. External Python callers and CI automation must use the supported SDK ([Python SDK API](../reference/python-api.md)) and CLI ([CLI Reference](../reference/cli.md)).

`workbench/` implements the domain-structured source-checkout application layer defined in [ADR-010](../decisions/0010-workbench-application-layer.md) across six cohesive packages forming a strict acyclic DAG (`ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config -> caliper`). Pure SDK shims (`utils/checks.py`, `utils/frames.py`, `utils/parsing/*`) have been retired; all callers import directly from public `caliper.results`, `caliper.io.*`, and `caliper.drift` APIs.

## 1. Configuration, Workspace Roots & Atomic Storage (`workbench/config/`)

- Canonical byte, row, column, cell, and deep-RAM bounds live in `src/caliper/io/limits.py` (`caliper.io.limits`).
- `workbench/config/limits.py`: re-exports canonical `ResourcePolicy`, `MAX_*`, `UnstructuredInputError`, and `MissingOptionalDependencyError` alongside `WINDOWS_RESERVED_NAMES` and workspace roots (`PROJECT_ROOT`, `DATASETS_DIR`, `REPORTS_DIR`, `MODELS_DIR`, `REPORT_TEMPLATES_DIR`).
- `workbench/config/paths.py`: `ensure_project_directories`, `resolve_dataset_path`, `get_unique_filename`, `release_filename_reservation`, `list_dataset_files`, `list_ready_datasets`.
- `workbench/config/storage.py`: `atomic_write`, `delete_dataset`.
- `workbench/config/logging.py`: `get_logger`, `bind_run_context`, `run_context`, `log_event`, `timed_operation`.

## 2. Local Artifact Security & Upload Guards (`workbench/security/`)

- `workbench/security/model_signing.py`: single-host `HMAC-SHA256` signing (`sign_model_artifact`, `verify_model_artifact_signature`) against `Models/.model_signing_key` (`0o600`), distinct from cross-host SDK Ed25519 bundles (`caliper.bundle`).
- `workbench/security/persistence.py`: `save_trained_model`, `load_trained_model`, `list_saved_models` enforcing path containment in `MODELS_DIR` and single-read in-memory HMAC verification before `joblib.load(io.BytesIO(...))`.
- `workbench/security/upload_guards.py`: `safe_stem`, `compute_upload_signature`, `enforce_size_limit`, `_check_zip_bomb`.
- `workbench/security/privacy.py`: `detect_sensitive_columns(df)` (heuristic PII/secret scanner across column names and 100 sample rows).

## 3. Data Ingestion, Hygiene, EDA & Feature Engineering (`workbench/data/`)

- `workbench/data/readers.py`: `read_tabular`, `read_dataset`, `list_sqlite_tables`, `read_sqlite_query` (`?mode=ro` + read-only `set_authorizer`), delegating delimited/JSON/Parquet parsing cleanly to `caliper.io.*`.
- `workbench/data/markup.py`: XML SAX DTD/entity rejection (`_reject_dtd`, nesting guard) and largest-table HTML extraction.
- `workbench/data/batch.py`: `merge_frames`.
- `workbench/data/quality.py`: `quality_metrics(df)` and `quality_index(df)` (`hygiene_metrics` / `hygiene_index`).
- `workbench/data/preprocessing.py`: `remove_duplicates`, `fill_missing_values`, `drop_missing_values`.
- `workbench/data/eda.py`: `calculate_vif`, `detect_tukey_outliers`, `compute_outlier_summary`, `calculate_anova`.
- `workbench/data/feature_engineering.py`: `scale_features`, `encode_features`, `transform_power`, `create_interaction_feature`, `compute_mutual_information`.
- `workbench/data/sampling.py`: `sample_for_visualization(max_rows=25_000)`, `sample_for_analysis(max_rows=50_000)`.
- `workbench/data/drift.py`: delegates KS, BH-FDR (`benjamini_hochberg_correction`), TVD, and `schema_diff` to `caliper.drift`, exposing workbench comparison rows via `column_drift_rows()`.

## 4. Workbench Machine Learning (`workbench/ml/`)

- `workbench/ml/contracts.py`: `ModelEvaluationMetrics`, `ModelArtifactBundle`, `MODEL_BUNDLE_VERSION`, `ML_MAX_TRAIN_CELLS`, `MAX_MODEL_FILE_SIZE`.
- `workbench/ml/features.py`: `detect_problem_type`, `is_likely_id_column`, `coerce_and_validate_inference_features`.
- `workbench/ml/training.py`: `train_and_evaluate_model(...)`.
- `workbench/ml/evaluation.py`: `evaluate_classification`, `evaluate_regression`, `_run_cv_metrics`, `_collect_expanding_oof_proba`.
- `workbench/ml/thresholds.py`: `evaluate_threshold_metrics`, `apply_binary_threshold`, `infer_default_positive_class`, `resolve_positive_class`.
- `workbench/ml/importances.py`: permutation and model feature-importance helpers.
- `workbench/ml/inference.py`: `predict_with_model`, `detect_inference_category_drift`.
- `workbench/ml/export.py`: `generate_standalone_inference_code` (HMAC-verified CLI script generator).

## 5. PDF Reporting (`workbench/pdf/`)

- `workbench/pdf/builder.py`, `sections.py`, `tables.py`, `charts.py`, `fonts.py`, `formatting.py`: `generate_pdf_report`, `validate_report_template` using ReportLab and Matplotlib with PII column redaction.

## 6. Interactive UI Layer (`workbench/ui/`)

- `workbench/ui/session.py`: `dataset_fingerprint`, `dataframe_fingerprint`, `results_match_active`, `BoundedDatasetMemoryCache(max_bytes=256 * 1024 * 1024)`, `load_dataset_cached`, `save_and_activate_dataset`.
- `workbench/ui/charts.py`: `create_hygiene_gauge`, `create_histogram_plot`, `create_box_violin_plot`, `create_scatter_plot`, `create_bar_count_plot`, `downsample_timeseries`, `create_line_chart`, `create_pie_treemap_plot`, `create_correlation_heatmap`.
- `workbench/ui/ml_helpers.py`: Streamlit ML training controls, confusion matrices, and threshold-curve plots for `pages/ml.py`.
- `workbench/ui/theme.py`: `SEMANTIC_TOKENS`, `CHART_PALETTE`, `get_semantic_tokens`, `sanitize_error_message`, `page_header`, `section_card_header`, `metric_card`, `style_plotly_fig`.
