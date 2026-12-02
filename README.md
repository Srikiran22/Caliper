# Caliper

Local-first tabular ML workbench with leak-free pipelines, Kolmogorov-Smirnov (`KS`) / Benjamini-Hochberg False Discovery Rate (`BH-FDR`) / Total Variation Distance (`TVD`) drift auditing, bounded ingestion, and HMAC-signed model artifacts.

[![CI](https://github.com/Srikiran22/caliper/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikiran22/caliper/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

All parsing, statistical diagnostics, training (4 classifiers: `Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`; 4 regressors: `Linear Regression`, `Ridge Regression`, `Random Forest`, `Gradient Boosting`), HMAC artifact signing, and PDF reporting execute locally with zero external API keys or network calls.

![Caliper Workbench Overview](assets/workbench-overview.png)

| Drift Auditing (KS + BH-FDR & TVD) | Signed Model & Standalone CLI Export |
|---|---|
| ![Dataset Drift & Compare](assets/ml-drift.png) | ![HMAC Signed Model Export](assets/signed-export.png) |

---

## System Architecture

```mermaid
flowchart LR
    Ingest["Ingestion\n(utils/paths/, utils/parsing/,\nutils/markup_parsing.py)"]
    Limits["Limits & Validation\n(200 MB / 1M Rows / 400 MB RAM,\nZIP-Bomb & XXE/DTD Guards)"]
    Drift["Dataset Drift Auditing\n(KS + BH-FDR, Categorical TVD)"]
    Pipeline["Leak-Free Pipeline\n(Train Split -> ColumnTransformer\n-> KFold / OOF Thresholds)"]
    Signing["HMAC-SHA256 Signing\n(Models/.model_signing_key\n.joblib + .joblib.sig)"]
    Inference["Batch & CLI Inference\n(Verified Scoring +\nUnseen Category Warnings)"]

    Ingest --> Limits
    Limits --> Drift
    Limits --> Pipeline
    Pipeline --> Signing --> Inference
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full component breakdown and [docs/decisions/README.md](docs/decisions/README.md) for `ADR-001` through `ADR-005`.

---

## Security & Methodology Controls

| Concern | Typical Tabular Demo | Caliper |
|---|---|---|
| **Model persistence** | Raw `pickle` / `joblib.load` on untrusted files | HMAC-SHA256 `.joblib.sig` verified in memory against `0o600` local key before `joblib.load()` (guards against unsigned/tampered `.joblib` drops or corruption under `Models/.model_signing_key`, not local-host root compromise) |
| **Preprocessing & leakage** | Global `StandardScaler` / imputer before split | `ColumnTransformer` + `Pipeline` fit strictly on training folds + `Dummy` baselines |
| **Threshold evaluation** | Fixed `0.50` cutoff accuracy | Out-of-fold (`OOF`) cutoff tuning ($\theta \in [0.05, 0.95]$; benchmark sweeps maximize positive-class F1) with Matthews Correlation Coefficient (`MCC`), macro/positive F1, without touching holdout `X_test` |
| **Drift monitoring** | Visual histograms or naive mean deltas | Two-sample `KS` + `BH-FDR` ($Q = 0.05$) and categorical `TVD` ($\ge 0.20$) |
| **Ingestion & export safety** | Unbounded `read_csv` / `read_excel` | 200 MB / 1M row / 400 MB deep RAM caps, `.xlsx` ZIP-bomb & XML DTD checks, CSV formula escaping |

Measured throughput, memory ceilings, and synthetic drift detection power are published in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quickstart

### Local (3 Commands)

```bash
pip install -r requirements.txt
python scripts/generate_demo_data.py
streamlit run app.py
```

Open `http://127.0.0.1:8501`. `scripts/generate_demo_data.py` writes paired baseline and drifted CSVs into `Datasets/`, or click **Load sample datasets** on the home page. On Windows, `scripts/start.bat` activates `.venv` (or `venv`) and starts Streamlit.

### Docker Quickstart

```bash
docker compose up --build
```

Builds the two-stage `Dockerfile` (non-root `appuser`), mounts `./Datasets`, `./Models`, and `./Reports`, binds `127.0.0.1:8501:8501`, and probes `/_stcore/health` via `scripts/healthcheck.py`.

---

## Workflow Views

| Group | View | Scope |
|---|---|---|
| Overview | `app.py`, `pages/dashboard.py` | Navigation, seeded datasets, Data Hygiene Index (0–100 score averaging completeness and row uniqueness), profiling, filtering |
| Data Management | `pages/upload.py`, `pages/cleaning.py`, `pages/feature_engineering.py` | Bounded multi-format upload & merge, SQLite extraction, imputation, transforms, Mutual Information (`MI`) screening |
| Exploratory Analysis | `pages/eda.py`, `pages/visualization.py`, `pages/compare.py` | Variance Inflation Factor (`VIF`), Tukey IQR / Z-score outliers, ANOVA, decimated Plotly charts, `KS` + `BH-FDR` & `TVD` drift |
| Machine Learning | `pages/ml.py`, `pages/predict.py` | Fold-isolated training (4 classifiers, 4 regressors), `OOF` threshold tuning, HMAC-verified scoring, standalone CLI export |
| Audit & Reports | `pages/report.py` | ReportLab PDF compilation with PII column redaction and JSON templates |

---

## Verification & Commands

| Command | Purpose |
|---|---|
| `ruff check .` | Lint codebase per `pyproject.toml` |
| `mypy utils` | Static typecheck across `utils/` |
| `pytest --cov=utils --cov-report=term-missing` | Run test suite with `utils/` coverage report |
| `python scripts/verify_pipeline.py` | Run static layout, dependency, HMAC tamper-rejection, and unit tests |
| `python scripts/benchmark.py --suite all` | Reproduce ingestion, training latency, and drift sensitivity benchmarks |

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Statistical & ML Methodology](docs/METHODOLOGY.md)
- [Utility API Reference](docs/API.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Architecture Decision Records](docs/decisions/README.md)
- [Security Policy](SECURITY.md)
- [Setup & Troubleshooting](docs/SETUP.md)
- [Testing Strategy](docs/TESTING.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [License (MIT)](LICENSE)
