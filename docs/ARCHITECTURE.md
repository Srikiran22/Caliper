# System architecture

Caliper splits its runtime and packaging into two isolated layers ([ADR-007](decisions/0007-sdk-and-thin-ui-boundary.md)):

1. **Standalone Headless SDK & CLI (`src/caliper/`):** Shipped in the wheel/sdist with zero UI dependencies (`streamlit`, `plotly`, `reportlab`, `matplotlib`). Owns `caliper.io`, `caliper.audit`, `caliper.splitting`, `caliper.evaluation`, `caliper.drift`, `caliper.bundle`, and `caliper.release`.
2. **Optional Source-Checkout Workbench (`app.py`, `pages/`, `workbench/`):** Local interactive browser UI (EDA, cleaning, training, PDF export) invoked from a source checkout or `CALIPER_APP_PATH`. Installing `caliper[ui]` provides runtime UI libraries only.

## Architecture & dependency direction

Dependencies flow strictly **Workbench -> SDK** (`src/caliper/` never imports `workbench/`, `pages/`, or UI libraries). Within `workbench/`, `tests/test_architecture_boundaries.py` enforces an acyclic DAG (`ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config -> caliper`):

```mermaid
flowchart LR
    Inputs["Untrusted Inputs\n(CSV, TSV, JSON/L, Parquet, XLSX, XML, SQLite)"]
    subgraph SDK ["Standalone Headless SDK & CLI (src/caliper/)"]
        IO["caliper.io (limits.py: 200 MB / 1M rows / 400 MB RAM)"]
        Audit["caliper.audit & splitting"]
        Eval["caliper.evaluation"]
        Drift["caliper.drift"]
        Bundle["caliper.bundle & release\n(RFC 8785 + Ed25519 before joblib.load)"]
    end
    subgraph Workbench ["Optional Source-Checkout Workbench (app.py, pages/, workbench/)"]
        UI["workbench/ui/ & pages/"]
        Services["workbench.{ml,data,security,pdf,config}"]
        Storage[("Datasets/, Models/ (HMAC-SHA256), Reports/")]
    end
    Keyring[("External trusted-keys.json + .pem")]

    Inputs -->|"bounded read"| IO --> Audit & Eval & Drift --> Bundle
    Keyring -.->|"verify"| Bundle
    UI --> Services -->|"Workbench -> SDK"| IO & Audit & Drift
    UI -->|"thin views"| Audit & Bundle
    Services <--> Storage
```

## Module & security boundaries

* **Limits & storage:** `src/caliper/io/limits.py` owns ingestion bounds (`MAX_UPLOAD_BYTES = 200 MB`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`, `ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES = 400 MB`); `workbench/config/limits.py` re-exports them alongside `Datasets/`, `Models/`, and `Reports/`.
* **Artifact trust:** `caliper.bundle` verifies RFC 8785 manifests against a pinned Ed25519 keyring and reads bytes atomically into memory before `joblib.load()`. Workbench saves under `Models/` use single-host `HMAC-SHA256` (`Models/.model_signing_key`, `0o600`).
* **State & execution:** All processing runs locally with zero external API calls (`ADR-001`). UI session caches use a `256 MB` LRU keyed by SHA-256 dataset fingerprints; PDF exports redact PII columns (`workbench/pdf/`). See [Python SDK API](reference/python-api.md) and [Internal Workbench API](workbench/internal-api.md).
