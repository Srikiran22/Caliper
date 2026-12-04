# Caliper

Local tabular ML app with leak-free scikit-learn pipelines, KS/BH-FDR and TVD drift checks, bounded ingestion, and HMAC-signed model artifacts.

[![CI](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Parsing, statistical diagnostics, training across 4 classifiers (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`) and 4 regressors (`Linear Regression`, `Ridge Regression`, `Random Forest`, `Gradient Boosting`), HMAC artifact signing, and PDF reporting all run locally without external API keys or network calls.

![Caliper overview](assets/workbench-overview.png)

| Drift checks (KS, BH-FDR, and TVD) | Signed model and CLI export |
|---|---|
| ![Dataset comparison](assets/ml-drift.png) | ![Signed model export](assets/signed-export.png) |

---

## System architecture

```mermaid
flowchart LR
    Ingest["Ingestion\n(utils/paths/, utils/parsing/,\nutils/markup_parsing.py)"]
    Limits["Validation limits\n(200 MB / 1M rows / 400 MB RAM,\nZIP-bomb and XXE/DTD checks)"]
    Drift["Dataset drift checks\n(KS + BH-FDR, categorical TVD)"]
    Pipeline["Leak-free pipeline\n(Train split -> ColumnTransformer\n-> KFold / OOF thresholds)"]
    Signing["HMAC-SHA256 signing\n(Models/.model_signing_key\n.joblib + .joblib.sig)"]
    Inference["Batch and CLI scoring\n(Verified loading and\nunseen category warnings)"]

    Ingest --> Limits
    Limits --> Drift
    Limits --> Pipeline
    Pipeline --> Signing --> Inference
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the component breakdown and [docs/decisions/README.md](docs/decisions/README.md) for `ADR-001` through `ADR-005`.

---

## Security and methodology controls

| Concern | Typical tabular demo | Caliper |
|---|---|---|
| Model persistence | Raw `pickle` or `joblib.load` on untrusted files | HMAC-SHA256 `.joblib.sig` verified in memory against `0o600` local key before `joblib.load()` (guards against unsigned or altered `.joblib` files under `Models/.model_signing_key`, not host root compromise) |
| Preprocessing and leakage | Global `StandardScaler` or imputer before split | `ColumnTransformer` inside `Pipeline`, fitted on training folds, alongside `Dummy` baselines |
| Threshold evaluation | Fixed `0.50` cutoff accuracy | Out-of-fold cutoff sweep for $\theta \in [0.05, 0.95]$ with MCC and F1, keeping holdout `X_test` isolated until explicitly applied |
| Drift monitoring | Visual histograms or raw mean deltas | Two-sample KS with BH-FDR ($Q = 0.05$) and categorical TVD ($\ge 0.20$) |
| Ingestion and export safety | Unbounded `read_csv` or `read_excel` | 200 MB, 1M row, and 400 MB deep RAM limits, `.xlsx` ZIP-bomb and XML DTD checks, and CSV formula escaping |

Measured throughput, memory limits, and synthetic drift detection power are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quickstart

### Local setup

Prerequisites: Python `3.11+` and an activated virtual environment (see [docs/SETUP.md](docs/SETUP.md) for OS-specific steps).

```bash
pip install -r requirements.txt
python scripts/generate_demo_data.py
streamlit run app.py
```

Expected output: Streamlit prints `Local URL: http://127.0.0.1:8501`. Running `scripts/generate_demo_data.py` writes baseline and drifted CSVs into `Datasets/`, or you can click Load sample datasets on the home page. On Windows, `scripts/start.bat` activates `.venv` (or `venv`) and starts Streamlit.

### Docker quickstart

Prerequisites: Docker Engine and Docker Compose v2.

```bash
docker compose up --build
```

Expected output: container builds cleanly as non-root `appuser`, binds `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and passes `scripts/healthcheck.py` against `/_stcore/health`.

---

## Workflow views

| Group | View | Scope |
|---|---|---|
| Overview | `app.py`, `pages/dashboard.py` | Navigation, seeded datasets, Data Hygiene Index (0 to 100 average of completeness and row uniqueness), profiling, filtering |
| Data Management | `pages/upload.py`, `pages/cleaning.py`, `pages/feature_engineering.py` | Bounded multi-format upload and merge, SQLite extraction, imputation, transforms, Mutual Information ranking |
| Exploratory Analysis | `pages/eda.py`, `pages/visualization.py`, `pages/compare.py` | VIF, Tukey IQR and Z-score outliers, ANOVA, downsampled Plotly charts, KS with BH-FDR and TVD drift |
| Machine Learning | `pages/ml.py`, `pages/predict.py` | Fold-isolated training across 4 classifiers and 4 regressors, OOF threshold tuning, HMAC-verified scoring, standalone CLI export |
| Reports | `pages/report.py` | ReportLab PDF export with PII column redaction and JSON templates |

---

## Verification and commands

| Command | Purpose |
|---|---|
| `ruff check .` | Lint codebase per `pyproject.toml` |
| `mypy utils pages app.py scripts` | Run static typechecks across `utils/`, `pages/`, `app.py`, and `scripts/` |
| `pytest --cov=utils --cov-report=term-missing` | Run test suite with `utils/` coverage |
| `python scripts/verify_pipeline.py` | Run layout, dependency, HMAC tamper-rejection, and unit tests |
| `python scripts/benchmark.py --suite all` | Reproduce ingestion, training latency, and drift sensitivity benchmarks |

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Statistical and ML methodology](docs/METHODOLOGY.md)
- [Utility API reference](docs/API.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Architecture decision records](docs/decisions/README.md)
- [Security policy](SECURITY.md)
- [Setup and troubleshooting](docs/SETUP.md)
- [Testing strategy](docs/TESTING.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [License (MIT)](LICENSE)
