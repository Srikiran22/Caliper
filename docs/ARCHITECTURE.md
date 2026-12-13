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

## 3. Layer & Trust Boundaries

For module-level symbols and extension points, see [Python SDK API](reference/python-api.md) and [Internal Workbench API](workbench/internal-api.md).

- **Presentation layer (`app.py`, `pages/`):** Configures `st.navigation` across Overview, Data Management, Exploratory Analysis, Machine Learning, and Audit & Reports without importing `sklearn` or `scipy` directly.
- **Ingestion & resource ceilings (`src/caliper/io/limits.py`):** Canonical owner of upload, row, column, cell, ZIP-ratio, DTD, read-only SQLite, and deep-RAM bounds (`MAX_UPLOAD_BYTES = 200 MB`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`, `ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES = 400 MB`), re-exported with local storage roots (`Datasets/`, `Models/`, `Reports/`) by `workbench/config/limits.py`.
- **Cryptographic artifact boundaries:** Release bundles (`caliper.bundle`, `caliper.release`) verify RFC 8785 canonical `manifest.json` bytes with Ed25519 against an external pinned keyring and SHA-256 digests on exact in-memory bytes before `joblib.load()`. Local workbench models (`Models/`) use single-host `HMAC-SHA256` against a `0o600` `.model_signing_key`.
- **State, modeling & reporting:** Workbench caches results in a 256 MB LRU `BoundedDatasetMemoryCache` keyed by SHA-256 fingerprints, trains leak-free scikit-learn `Pipeline` objects, and generates ReportLab PDFs with PII column redaction.
