# Caliper — System Architecture

Presentation views in `app.py` and `pages/` delegate parsing, statistics, modeling, signing, and PDF rendering to decoupled modules in `utils/`.

## 1. Architectural Principles

1. **Local Execution:** Ingestion, EDA, drift auditing, training, inference, and PDF generation run locally with zero external API dependencies ([ADR-001](decisions/0001-local-first-tabular-workbench.md)).
2. **Bounded Resource Policy:** Untrusted uploads pass centralized byte, row, column, deep-memory, string-cardinality, ZIP-ratio, and DTD guards ([ADR-005](decisions/0005-bounded-ingestion-and-memory-ceilings.md)).
3. **Cryptographic Deserialization Gate:** Serialized `.joblib` bundles require HMAC-SHA256 verification against `Models/.model_signing_key` in memory before `joblib.load()` ([ADR-004](decisions/0004-hmac-signed-model-artifacts.md)).
4. **Pipeline-Encapsulated ML:** Imputation, scaling, and encoding execute inside scikit-learn `Pipeline` + `ColumnTransformer` fitted on training splits ([ADR-002](decisions/0002-leak-free-pipelines-and-threshold-tuning.md)).
5. **Multiple-Testing Control:** Continuous column drift uses two-sample KS tests adjusted via Benjamini-Hochberg FDR ($Q = 0.05$), paired with categorical TVD ([ADR-003](decisions/0003-statistical-drift-ks-fdr-and-tvd.md)).

## 2. System Diagram

```mermaid
flowchart TD
    User["User Browser\n(127.0.0.1:8501)"]

    subgraph Runtime ["Local Workstation or Non-Root Docker Container"]
        subgraph UI ["Streamlit Layer (app.py, pages/*.py)"]
            Nav["st.navigation (5 groups, 11 views)"]
            Theme["Tokens, Error Boundary & Plotly Styling\n(utils/theme.py, utils/ui_ml_helpers.py)"]
            State["Session State, Fingerprints & 256 MB LRU Cache\n(utils/dataset_ui.py)"]
        end

        subgraph Engine ["Domain & Security Utilities (utils/)"]
            Ingest["Bounded Parsing & Path Safety\n(limits.py, parsing/*, paths/*, markup_parsing.py, frames.py, batch.py)"]
            Privacy["PII & Identifier Screening\n(privacy.py)"]
            Cleaning["Deduplication & Imputation\n(preprocessing.py, quality.py)"]
            Analytics["EDA, Feature Transforms & Drift\n(eda_logic.py, feature_engineering.py, compare_logic.py, sampling.py, charts.py)"]
            ML["Model Studio, Thresholds & Signing\n(ml/*, model_security.py)"]
            PDF["PDF Compiler\n(pdf/*)"]
            Log["Structured JSON Telemetry\n(logsys.py)"]
        end

        subgraph Storage ["Local Storage Roots (utils/limits.py)"]
            DatasetsDir[("Datasets/\n(.csv, .tsv, .parquet, .xlsx, .json, .xml)")]
            ModelsDir[("Models/\n(.joblib, .joblib.sig, .model_signing_key)")]
            ReportsDir[("Reports/\n(.pdf, templates/*.json)")]
        end
    end

    User -->|"HTTP / WebSocket"| Nav
    Nav --> Theme
    Nav --> State
    Nav --> Ingest
    Nav --> Privacy
    Nav --> Cleaning
    Nav --> Analytics
    Nav --> ML
    Nav --> PDF
    Nav --> Log

    Ingest <-->|"resolve_dataset_path() + read/atomic_write()"| DatasetsDir
    ML <-->|"HMAC-SHA256 sign/verify"| ModelsDir
    PDF -->|"atomic_write()"| ReportsDir
```

## 3. Component Breakdown

### 3.1 Presentation Layer (`app.py`, `pages/`)
`app.py` resolves package version metadata (`caliper`), configures Streamlit, generates deterministic synthetic benchmarks on request, and mounts `st.navigation` across five workflow groups:
- **Overview:** Workspace Home (`app.py`), Data Health & Profiler (`pages/dashboard.py`).
- **Data Management:** Data Hub & Ingest (`pages/upload.py`), Data Cleaning & Imputation (`pages/cleaning.py`), Feature Engineering Studio (`pages/feature_engineering.py`).
- **Exploratory Analysis:** Statistical Diagnostics (`pages/eda.py`), Interactive Visual Analytics (`pages/visualization.py`), Dataset Drift & Compare (`pages/compare.py`).
- **Machine Learning:** Model Studio & Training (`pages/ml.py`, backed by `utils/ui_ml_helpers.py`), Batch Scoring & Simulation (`pages/predict.py`).
- **Audit & Reports:** Audit Report (`pages/report.py`).

### 3.2 Ingestion, Parsing & Storage (`utils/limits.py`, `utils/parsing/`, `utils/paths/`, `utils/markup_parsing.py`, `utils/frames.py`, `utils/batch.py`)
- **Resource policy (`utils/limits.py`):** Defines ceilings (`MAX_UPLOAD_BYTES = 200 MB`, `MAX_AGGREGATE_UPLOAD_BYTES = 250 MB`, `MAX_UPLOAD_FILES = 20`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`, `MAX_DATAFRAME_MEMORY_BYTES = 400 MB`, `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`) and storage roots.
- **Parsers (`utils/parsing/`, `utils/markup_parsing.py`):**
  - `CSV`/`TSV` (`parsing/delimited.py`, `parsing/bounds.py`): Header-width pre-check, delimiter sniffing, chunked streaming (`chunksize=25_000`), and string-cardinality amplification guards.
  - `XLSX`/`XLS` (`paths/security.py`, `paths/readers.py`): `_check_zip_bomb()` enforces 100 MB uncompressed cap and `>100:1` ratio checks prior to `pd.read_excel()`.
  - `JSON`/`JSONL`/`NDJSON` (`parsing/json_stream.py`, `parsing/structured.py`): Incremental row-bounded streaming, 2 MB unstreamable object cap, and column count checks.
  - `Parquet` (`parsing/structured.py`): PyArrow metadata inspection and `iter_batches()` row-bounded reads.
  - `XML`/`HTML` (`utils/markup_parsing.py`): SAX DTD/entity rejection (`_reject_dtd`), bounded depth (`MAX_XML_DEPTH = 50`), and largest-table HTML extraction.
  - `SQLite` (`pages/upload.py`): Writes uploaded `.db`/`.sqlite`/`.sqlite3` to a temporary file, lists user tables via `sqlite3`, executes `pd.read_sql_query`, and saves sanitized CSV output into `Datasets/`.
  - `TXT`/`PDF` (`parsing/delimited.py`, `parsing/structured.py`): Delimited sniffing via `csv.Sniffer`; unstructured PDF/TXT/HTML bytes (PDF text capped at 30 pages / 50,000 chars) raise `AIConversionRequired` locally with zero external API calls.
- **Path containment & atomicity (`utils/paths/resolution.py`, `utils/paths/security.py`, `utils/paths/io.py`, `utils/frames.py`, `utils/batch.py`):** `resolve_dataset_path()` and `safe_stem()` block traversal, Windows ADS, and reserved device names; `get_unique_filename()` uses `O_CREAT | O_EXCL` `.reserve` markers; `atomic_write()` replaces via `os.replace`; `sanitize_for_csv_export()` neutralizes spreadsheet formula prefixes; `merge_frames()` prepends provenance columns.

### 3.3 Session Identity, Quality, Privacy & Cleaning (`utils/dataset_ui.py`, `utils/quality.py`, `utils/privacy.py`, `utils/preprocessing.py`)
- **Identity & cache (`utils/dataset_ui.py`):** SHA-256 file (`dataset_fingerprint`) and DataFrame (`dataframe_fingerprint`) hashing detect stale results (`results_match_active`). `BoundedDatasetMemoryCache` enforces a 256 MB LRU budget with deep-copy isolation.
- **Hygiene (`utils/quality.py`):** Shared `quality_metrics()` / `quality_index()` keeps `pages/dashboard.py` and `utils/pdf/` aligned.
- **Privacy (`utils/privacy.py`) & cleaning (`utils/preprocessing.py`):** Heuristic PII/ID checks on 100-row samples; deduplication, imputation, and complete-case row drops.

### 3.4 EDA, Feature Engineering, Visualization & Drift
- **Statistics (`utils/eda_logic.py`):** `calculate_vif`, `detect_tukey_outliers`, `audit_outliers`, `compute_outlier_summary`, `calculate_anova`.
- **Feature engineering (`utils/feature_engineering.py`):** Scaling, encoding, power transforms, pairwise interactions, and Mutual Information on the active DataFrame.
- **Visualization & sampling (`utils/sampling.py`, `utils/charts.py`):** Caps plots at 25,000 rows (`downsample_timeseries` preserves bucket min/max/endpoints) and analysis at 50,000 rows.
- **Drift (`utils/compare_logic.py`):** `schema_diff()`, `benjamini_hochberg_correction()`, and `column_drift_rows()`.

### 3.5 Modeling, Security & Reporting (`utils/ml/`, `utils/model_security.py`, `utils/pdf/`, `utils/theme.py`, `utils/logsys.py`)
- **ML & inference (`utils/ml/`):** `features.py` (problem-type & ID detection, feature coercion), `training.py` (`ColumnTransformer` + `Pipeline`, CV, dummy baselines), `evaluation.py`, `thresholds.py` (`evaluate_threshold_metrics`), `importances.py`, `inference.py` (`predict_with_model`, `detect_inference_category_drift`), `persistence.py`, and `export.py` (`generate_standalone_inference_code`).
- **Model signing (`utils/model_security.py`):** `0o600` key initialization (`O_CREAT | O_EXCL`), `.joblib.sig` signing, and `hmac.compare_digest` verification before `joblib.load(io.BytesIO(content))`.
- **PDF reports (`utils/pdf/`):** ReportLab builder (`builder.py`, `sections.py`, `tables.py`), font resolution (`fonts.py`), Matplotlib charts (`charts.py`), and column redaction.
- **UI & logging (`utils/theme.py`, `utils/logsys.py`):** Error redaction (`sanitize_error_message()`, `safe_error_boundary()`) and structured JSON/text stderr telemetry via `CALIPER_LOG_LEVEL`, `CALIPER_LOG_FORMAT`, `bind_run_context()`, `log_event()`, and `timed_operation()`.
