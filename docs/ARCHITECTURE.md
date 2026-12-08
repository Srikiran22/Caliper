# System architecture

Caliper separates two distribution and runtime layers ([ADR-007](decisions/0007-sdk-and-thin-ui-boundary.md)):

1. **Standalone SDK and CLI (`src/caliper/`):** shipped in the `caliper` wheel/sdist with zero Streamlit, Plotly, or ReportLab runtime dependencies. Provides bounded I/O (`caliper.io`), split audits (`caliper.audit`), cross-fitted evaluation and `compare-splits` (`caliper.evaluation`), drift analysis (`caliper.drift`), Ed25519 release bundles (`caliper.bundle`), and policy-backed release decisions (`caliper.release`).
2. **Optional Streamlit Workbench (repository root: `app.py`, `pages/`, `workbench/`):** local interactive browser UI launched from a source checkout (or via `CALIPER_APP_PATH`) for EDA, cleaning, training, and PDF export. Installing `caliper[ui]` installs the UI runtime packages, not the root `app.py` / `pages/` / `workbench/` application files.

## 1. Design constraints

1. Ingestion, auditing, evaluation, drift checks, signing, and PDF generation execute locally without external API calls ([ADR-001](decisions/0001-local-first-tabular-workbench.md)).
2. Untrusted uploads pass centralized byte, row, column, deep-memory, string-cardinality, ZIP-ratio, and DTD limits ([ADR-005](decisions/0005-bounded-ingestion-and-memory-ceilings.md), enforced in `caliper.io` and re-exported with local storage roots in `workbench/config/limits.py`).
3. Release bundles under `src/caliper/bundle/` enforce offline **Ed25519** signature verification against a pinned keyring (`trusted-keys.json`) and SHA-256 digests on exact in-memory bytes before `joblib.load()` ([ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md)).
4. Standalone local saves inside the Streamlit workbench (`Models/`) use single-host **HMAC-SHA256** verification against `Models/.model_signing_key` ([ADR-004](decisions/0004-hmac-signed-model-artifacts.md)).
5. Imputation, scaling, and encoding run inside scikit-learn `Pipeline` and `ColumnTransformer` objects fitted on training splits ([ADR-002](decisions/0002-leak-free-pipelines-and-threshold-tuning.md)).
6. Continuous drift checks use two-sample KS tests adjusted via Benjamini-Hochberg FDR ($Q = 0.05$), IQR-normalized Wasserstein-1, categorical TVD, and unseen-category rates ([ADR-003](decisions/0003-statistical-drift-ks-fdr-and-tvd.md)).

## 2. System diagram

One unified view covering both the wheel-distributed headless SDK/CLI (`src/caliper/`) and the optional source-checkout Streamlit workbench (`app.py`, `pages/`, `workbench/`), showing allowed dependency direction (**Workbench -> SDK only**; SDK never imports Workbench or UI packages; `workbench` enforces an acyclic DAG where `ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, and `ml -> config -> caliper`) and cryptographic/I/O trust boundaries:

```mermaid
flowchart LR
    Inputs["Untrusted Inputs\n(CSV, TSV, JSON/L, Parquet, XLSX, XML, SQLite)"]
    subgraph SDK ["Standalone Headless SDK & CLI (src/caliper/, shipped in wheel/sdist)"]
        IO["caliper.io\n(canonical limits.py: 200 MB / 1M rows / 400 MB RAM)"]
        Audit["caliper.audit & splitting\n(duplicates, groups, time, proxies, schema)"]
        Eval["caliper.evaluation\n(OOF, calibration, slices, compare-splits)"]
        Drift["caliper.drift\n(KS + BH-FDR, W1/IQR, TVD, profiles)"]
        Bundle["caliper.bundle & release\n(RFC 8785 manifest + Ed25519 verify before joblib.load)"]
    end

    subgraph Workbench ["Optional Source-Checkout Workbench (app.py, pages/*.py, workbench/)"]
        UI["workbench/ui/ & Pages\n(st.navigation, theme, session, Plotly charts)"]
        Services["Workbench Domain Packages\n(workbench.ml, data, security, pdf, config)"]
        Storage[("Local Storage Roots\n(Datasets/, Models/ HMAC-SHA256, Reports/ PDF)")]
    end

    Keyring[("External Pinned Keyring\n(trusted-keys.json + off-bundle .pem)")]

    Inputs -->|"Bounded read_tabular()"| IO
    IO --> Audit
    IO --> Eval
    IO --> Drift
    Audit --> Bundle
    Eval --> Bundle
    Drift --> Bundle
    Keyring -.->|"Verify signature + SHA-256 digests"| Bundle

    UI --> Services
    Services -->|"Allowed: Workbench -> SDK"| IO
    Services -->|"Allowed: Workbench -> SDK"| Audit
    Services -->|"Allowed: Workbench -> SDK"| Drift
    UI -->|"Optional thin views"| Audit
    UI -->|"Optional thin views"| Bundle
    Services <-->|"resolve_dataset_path / HMAC / atomic_write"| Storage
```

## 3. Component breakdown

### 3.1 Presentation layer (`app.py`, `pages/`)
`app.py` resolves package version metadata (`caliper`), configures Streamlit, generates synthetic demo datasets on request, and mounts `st.navigation` across five groups:
- Overview: Home (`app.py`), Data Overview (`pages/dashboard.py`).
- Data Management: Data Upload (`pages/upload.py`), Data Cleaning (`pages/cleaning.py`), Feature Engineering (`pages/feature_engineering.py`).
- Exploratory Analysis: Statistical Diagnostics (`pages/eda.py`), Visualizations (`pages/visualization.py`), Dataset Comparison (`pages/compare.py`).
- Machine Learning: Model Training (`pages/ml.py`, backed by `workbench/ui/ml_helpers.py`), Batch Prediction (`pages/predict.py`).
- Audit & Reports: Audit & Optimism Gap (`pages/audit.py`), Release Gate (`pages/release.py`), PDF Report (`pages/report.py`).

### 3.2 Canonical limits, ingestion, parsing, and storage (`src/caliper/io/`, `workbench/config/`, `workbench/security/`, `workbench/data/`)
`src/caliper/io/limits.py` is the canonical owner of ingestion and memory limits (`MAX_UPLOAD_BYTES = 200 MB`, `MAX_AGGREGATE_UPLOAD_BYTES = 250 MB`, `MAX_UPLOAD_FILES = 20`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`, `ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES = 400 MB`, `ResourcePolicy.MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`, `ResourcePolicy.MAX_MODEL_FILE_SIZE = 100 MB`). `workbench/config/limits.py` re-exports those canonical limits for workbench callers and defines the local workbench storage directories (`Datasets/`, `Models/`, `Reports/`).

Format handlers under `src/caliper/io/`, `workbench/data/`, and `workbench/security/`:
- CSV and TSV (`src/caliper/io/delimited.py`, `src/caliper/io/bounds.py`): header width check, delimiter detection, chunked reads (`chunksize=25_000`), and string-cardinality checks.
- XLSX and XLS (`workbench/security/upload_guards.py`, `workbench/data/readers.py`): `check_zip_bomb()` inspects member count (`MAX_ZIP_MEMBERS = 10,000`), headers, and streaming decompressed bytes against the 100 MB ceiling and `>100:1` compression ratios above 50 MB before calling `pd.read_excel()` or `openpyxl.load_workbook()`.
- JSON, JSONL, and NDJSON (`src/caliper/io/json_stream.py`, `src/caliper/io/structured.py`): JSON-aware BOM-capable streaming decoder, 2 MB unstreamable object ceiling, `MAX_JSONL_LINE_BYTES = 10 MB` per-line cap, and multi-line column count validation.
- Parquet (`src/caliper/io/structured.py`): PyArrow metadata inspection and row-bounded `iter_batches()` reads.
- XML and HTML (`workbench/data/markup.py`): SAX DTD and entity rejection (`_reject_dtd`), nesting depth limit (`MAX_XML_DEPTH = 50`), and largest-table HTML extraction.
- SQLite (`pages/upload.py`, `workbench/data/readers.py`): enforces `enforce_size_limit()`, writes uploaded `.db`, `.sqlite`, and `.sqlite3` files to a temporary file, lists user tables and executes queries via `read_sqlite_query()` in `?mode=ro` URI mode under a read-only SQLite authorizer and bounded chunked DataFrame limits, and cleans up the temporary file in `finally`.
- TXT and PDF (`src/caliper/io/delimited.py`, `src/caliper/io/structured.py`, `workbench/data/readers.py`): delimited sniffing via `csv.Sniffer`; unstructured PDF, TXT, or HTML text (capped at 30 pages / 50,000 chars) raises `UnstructuredInputError` locally.

Path safety and atomic file I/O (`workbench/config/paths.py`, `workbench/config/storage.py`, `workbench/security/upload_guards.py`, `src/caliper/io/frames.py`, `workbench/data/batch.py`): `resolve_dataset_path()` and `safe_stem()` block path traversal, Windows ADS, and reserved device names. `get_unique_filename()` allocates collision-free names with `O_CREAT | O_EXCL` `.reserve` files, `atomic_write()` replaces targets via `os.replace`, `sanitize_for_csv_export()` escapes spreadsheet formula prefixes, and `merge_frames()` prepends provenance columns.

### 3.3 Session state, quality, privacy, and cleaning (`workbench/ui/session.py`, `workbench/data/quality.py`, `workbench/security/privacy.py`, `workbench/data/preprocessing.py`)
- `workbench/ui/session.py` hashes files (`dataset_fingerprint`) and DataFrames (`dataframe_fingerprint`) with SHA-256 to invalidate stale cached results (`results_match_active`), backed by a 256 MB LRU `BoundedDatasetMemoryCache` with deep-copy isolation.
- `workbench/data/quality.py` exposes `quality_metrics()` and `quality_index()` so `pages/dashboard.py` and `workbench/pdf/` report identical values.
- `workbench/security/privacy.py` and `workbench/data/preprocessing.py` screen 100-row samples for PII/IDs and handle deduplication, imputation, and row drops.

### 3.4 EDA, feature engineering, visualization, and drift
- `workbench/data/eda.py`: `calculate_vif`, `detect_tukey_outliers`, `compute_outlier_summary`, and `calculate_anova`.
- `workbench/data/feature_engineering.py`: scaling, encoding, power transforms, interaction features, and Mutual Information on the active DataFrame.
- `workbench/data/sampling.py` and `workbench/ui/charts.py`: cap plots at 25,000 rows (`downsample_timeseries` keeps bucket min/max/endpoints) and statistical audits at 50,000 rows.
- `workbench/data/drift.py`: `schema_diff()`, `benjamini_hochberg_correction()`, and `column_drift_rows()`.

### 3.5 Modeling, security, and reporting (`workbench/ml/`, `workbench/security/`, `workbench/pdf/`, `workbench/ui/`, `workbench/config/`)
- `workbench/ml/`: `contracts.py`, `features.py`, `training.py`, `evaluation.py`, `thresholds.py`, `importances.py`, `inference.py`, and `export.py`.
- `workbench/security/model_signing.py` & `workbench/security/persistence.py`: `0o600` key initialization (`O_CREAT | O_EXCL`), `.joblib.sig` creation, and `hmac.compare_digest` verification prior to `joblib.load(io.BytesIO(content))`.
- `workbench/pdf/`: ReportLab builder (`builder.py`, `sections.py`, `tables.py`), font lookup (`fonts.py`), Matplotlib charts (`charts.py`), and PII column redaction.
- `workbench/ui/theme.py` and `workbench/config/logging.py`: error path redaction (`sanitize_error_message()`) and structured stderr logging (`CALIPER_LOG_LEVEL`, `CALIPER_LOG_FORMAT`, `bind_run_context()`, `log_event()`, `timed_operation()`).
