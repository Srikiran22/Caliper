# System architecture

Caliper separates two distribution and runtime layers ([ADR-007](decisions/0007-sdk-and-thin-ui-boundary.md)):

1. **Standalone SDK and CLI (`src/caliper/`):** shipped in the `caliper` wheel/sdist with zero Streamlit, Plotly, or ReportLab runtime dependencies. Provides bounded I/O (`caliper.io`), split audits (`caliper.audit`), cross-fitted evaluation and `compare-splits` (`caliper.evaluation`), drift analysis (`caliper.drift`), Ed25519 release bundles (`caliper.bundle`), and policy-backed release decisions (`caliper.release`).
2. **Optional Streamlit Workbench (repository root: `app.py`, `pages/`, `utils/`):** local interactive browser UI launched from a source checkout (or via `CALIPER_APP_PATH`) for EDA, cleaning, training, and PDF export. Installing `caliper[ui]` installs the UI runtime packages, not the root `app.py` / `pages/` / `utils/` application files.

## 1. Design constraints

1. Ingestion, auditing, evaluation, drift checks, signing, and PDF generation execute locally without external API calls ([ADR-001](decisions/0001-local-first-tabular-workbench.md)).
2. Untrusted uploads pass centralized byte, row, column, deep-memory, string-cardinality, ZIP-ratio, and DTD limits ([ADR-005](decisions/0005-bounded-ingestion-and-memory-ceilings.md), enforced in `caliper.io` and mirrored by `utils/` shims).
3. Release bundles under `src/caliper/bundle/` enforce offline **Ed25519** signature verification against a pinned keyring (`trusted-keys.json`) and SHA-256 digests on exact in-memory bytes before `joblib.load()` ([ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md)).
4. Standalone local saves inside the Streamlit workbench (`Models/`) use single-host **HMAC-SHA256** verification against `Models/.model_signing_key` ([ADR-004](decisions/0004-hmac-signed-model-artifacts.md)).
5. Imputation, scaling, and encoding run inside scikit-learn `Pipeline` and `ColumnTransformer` objects fitted on training splits ([ADR-002](decisions/0002-leak-free-pipelines-and-threshold-tuning.md)).
6. Continuous drift checks use two-sample KS tests adjusted via Benjamini-Hochberg FDR ($Q = 0.05$), IQR-normalized Wasserstein-1, categorical TVD, and unseen-category rates ([ADR-003](decisions/0003-statistical-drift-ks-fdr-and-tvd.md)).

## 2. System diagram

```mermaid
flowchart TD
    User["User Browser\n(127.0.0.1:8501)"]

    subgraph Runtime ["Local Workstation or Non-Root Docker Container"]
        subgraph UI ["Streamlit Layer (app.py, pages/*.py)"]
            Nav["st.navigation (5 groups, 13 views)"]
            Theme["Tokens, error boundary, and Plotly styling\n(utils/theme.py, utils/ui_ml_helpers.py)"]
            State["Session state, fingerprints, and 256 MB LRU cache\n(utils/dataset_ui.py)"]
        end

        subgraph Engine ["Domain and Security Modules (utils/)"]
            Ingest["Bounded parsing and path safety\n(limits.py, parsing/*, paths/*, markup_parsing.py, frames.py, batch.py)"]
            Privacy["PII and ID screening\n(privacy.py)"]
            Cleaning["Deduplication and imputation\n(preprocessing.py, quality.py)"]
            Analytics["EDA, feature transforms, and drift\n(eda_logic.py, feature_engineering.py, compare_logic.py, sampling.py, charts.py)"]
            ML["Training, thresholds, and signing\n(ml/*, model_security.py)"]
            PDF["PDF builder\n(pdf/*)"]
            Log["JSON and text logging\n(logsys.py)"]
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

## 3. Component breakdown

### 3.1 Presentation layer (`app.py`, `pages/`)
`app.py` resolves package version metadata (`caliper`), configures Streamlit, generates synthetic demo datasets on request, and mounts `st.navigation` across five groups:
- Overview: Home (`app.py`), Data Overview (`pages/dashboard.py`).
- Data Management: Data Upload (`pages/upload.py`), Data Cleaning (`pages/cleaning.py`), Feature Engineering (`pages/feature_engineering.py`).
- Exploratory Analysis: Statistical Diagnostics (`pages/eda.py`), Visualizations (`pages/visualization.py`), Dataset Comparison (`pages/compare.py`).
- Machine Learning: Model Training (`pages/ml.py`, backed by `utils/ui_ml_helpers.py`), Batch Prediction (`pages/predict.py`).
- Audit & Reports: Audit & Optimism Gap (`pages/audit.py`), Release Gate (`pages/release.py`), PDF Report (`pages/report.py`).

### 3.2 Ingestion, parsing, and storage (`utils/limits.py`, `utils/parsing/`, `utils/paths/`, `utils/markup_parsing.py`, `utils/frames.py`, `utils/batch.py`)
`utils/limits.py` sets upload and memory limits (`MAX_UPLOAD_BYTES = 200 MB`, `MAX_AGGREGATE_UPLOAD_BYTES = 250 MB`, `MAX_UPLOAD_FILES = 20`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`, `MAX_DATAFRAME_MEMORY_BYTES = 400 MB`, `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`) and storage roots.

Format handlers under `utils/parsing/`, `utils/markup_parsing.py`, and `utils/paths/`:
- CSV and TSV (`parsing/delimited.py`, `parsing/bounds.py`): header width check, delimiter detection, chunked reads (`chunksize=25_000`), and string-cardinality checks.
- XLSX and XLS (`paths/security.py`, `paths/readers.py`): `_check_zip_bomb()` inspects both headers and streaming decompressed bytes against the 100 MB ceiling and `>100:1` compression ratios above 50 MB before calling `pd.read_excel()` or `openpyxl.load_workbook()`.
- JSON, JSONL, and NDJSON (`parsing/json_stream.py`, `parsing/structured.py`): row-bounded streaming, 2 MB unstreamable object ceiling, and column count validation.
- Parquet (`parsing/structured.py`): PyArrow metadata inspection and row-bounded `iter_batches()` reads.
- XML and HTML (`utils/markup_parsing.py`): SAX DTD and entity rejection (`_reject_dtd`), nesting depth limit (`MAX_XML_DEPTH = 50`), and largest-table HTML extraction.
- SQLite (`pages/upload.py`, `utils/paths/readers.py`): enforces `enforce_size_limit()`, writes uploaded `.db`, `.sqlite`, and `.sqlite3` files to a temporary file, lists user tables and executes queries via `read_sqlite_query()` in `?mode=ro` URI mode under a read-only SQLite authorizer and bounded chunked DataFrame limits, and cleans up the temporary file in `finally`.
- TXT and PDF (`parsing/delimited.py`, `parsing/structured.py`): delimited sniffing via `csv.Sniffer`; unstructured PDF, TXT, or HTML text (capped at 30 pages / 50,000 chars) raises `UnstructuredInputError` locally.

Path safety and atomic file I/O (`utils/paths/resolution.py`, `utils/paths/security.py`, `utils/paths/io.py`, `utils/frames.py`, `utils/batch.py`): `resolve_dataset_path()` and `safe_stem()` block path traversal, Windows ADS, and reserved device names. `get_unique_filename()` allocates collision-free names with `O_CREAT | O_EXCL` `.reserve` files, `atomic_write()` replaces targets via `os.replace`, `sanitize_for_csv_export()` escapes spreadsheet formula prefixes, and `merge_frames()` prepends provenance columns.

### 3.3 Session state, quality, privacy, and cleaning (`utils/dataset_ui.py`, `utils/quality.py`, `utils/privacy.py`, `utils/preprocessing.py`)
- `utils/dataset_ui.py` hashes files (`dataset_fingerprint`) and DataFrames (`dataframe_fingerprint`) with SHA-256 to invalidate stale cached results (`results_match_active`), backed by a 256 MB LRU `BoundedDatasetMemoryCache` with deep-copy isolation.
- `utils/quality.py` exposes `quality_metrics()` and `quality_index()` so `pages/dashboard.py` and `utils/pdf/` report identical values.
- `utils/privacy.py` and `utils/preprocessing.py` screen 100-row samples for PII/IDs and handle deduplication, imputation, and row drops.

### 3.4 EDA, feature engineering, visualization, and drift
- `utils/eda_logic.py`: `calculate_vif`, `detect_tukey_outliers`, `compute_outlier_summary`, and `calculate_anova`.
- `utils/feature_engineering.py`: scaling, encoding, power transforms, interaction features, and Mutual Information on the active DataFrame.
- `utils/sampling.py` and `utils/charts.py`: cap plots at 25,000 rows (`downsample_timeseries` keeps bucket min/max/endpoints) and statistical audits at 50,000 rows.
- `utils/compare_logic.py`: `schema_diff()`, `benjamini_hochberg_correction()`, and `column_drift_rows()`.

### 3.5 Modeling, security, and reporting (`utils/ml/`, `utils/model_security.py`, `utils/pdf/`, `utils/theme.py`, `utils/logsys.py`)
- `utils/ml/`: `features.py`, `training.py`, `evaluation.py`, `thresholds.py`, `importances.py`, `inference.py`, `persistence.py`, and `export.py`.
- `utils/model_security.py`: `0o600` key initialization (`O_CREAT | O_EXCL`), `.joblib.sig` creation, and `hmac.compare_digest` verification prior to `joblib.load(io.BytesIO(content))`.
- `utils/pdf/`: ReportLab builder (`builder.py`, `sections.py`, `tables.py`), font lookup (`fonts.py`), Matplotlib charts (`charts.py`), and PII column redaction.
- `utils/theme.py` and `utils/logsys.py`: error path redaction (`sanitize_error_message()`) and structured stderr logging (`CALIPER_LOG_LEVEL`, `CALIPER_LOG_FORMAT`, `bind_run_context()`, `log_event()`, `timed_operation()`).
