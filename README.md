# Caliper

Caliper catches the validation mistakes that make tabular models look better than they are, and turns the result into a pass/fail release decision you can run in CI.

[![CI](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Row-level random splits silently leak repeated entities, duplicate records, and future observations across train and test partitions. Caliper gives CI pipelines a deterministic `caliper audit` release gate (`0` pass, `1` gate failed, `2` bad input) alongside a local-first tabular ML workbench built on leak-free `Pipeline` transforms, expanding-window/OOF threshold tuning, KS/BH-FDR + TVD drift checks, and HMAC-signed model artifacts.

---

## 60-second hero demo (real dataset leakage catch)

Run [examples/hero_demo.py](examples/hero_demo.py) offline against the public UCI Oxford Parkinson's dataset ([examples/data/parkinsons.csv](examples/data/parkinsons.csv), 195 acoustic recordings across 32 repeated subjects):

```bash
pip install -e .
python examples/hero_demo.py
```

Observed output:

```text
Dataset: UCI Oxford Parkinsons (195 voice recordings, 32 subjects)

1) Naive random split  -> ROC-AUC: 0.982, Accuracy: 0.959
Caliper audit: FAIL (train=146, test=49)
[PASS] exact_duplicate_overlap: Zero disallowed duplicate overlap (0/49 matching rows).
[FAIL] group_leakage: Detected 26 shared group(s) across train and test splits in 'subject_id' affecting 49/49 test row(s) (max allowed 0).
   caliper audit exit code: 1

2) Grouped split       -> ROC-AUC: 0.804, Accuracy: 0.812
Caliper audit: PASS (train=147, test=48)
[PASS] exact_duplicate_overlap: Zero disallowed duplicate overlap (0/48 matching rows).
[PASS] group_leakage: No disallowed group leakage in 'subject_id' (0 shared groups).
   caliper audit exit code: 0
```

A row-level split makes the classifier look like `0.982` ROC-AUC by leaking 26 subjects across folds. Enforcing `GroupShuffleSplit` drops performance to realistic unseen-patient generalization (`0.804` ROC-AUC) and passes `caliper audit`.

---

## CLI release gate (`caliper`)

Run headless validation, split comparison, evaluation, drift checks, and signed release gating configured by [`caliper.toml`](caliper.toml):

```bash
caliper audit --train train.csv --test test.csv --group-col subject_id --target-col status --json
```

| Command | Purpose |
|---|---|
| `caliper audit` | Audit train/test splits for exact/type-cast duplicates, conflicting labels, group/fold leakage, temporal embargoes/windows, forbidden columns, target proxies, and schema novelty |
| `caliper evaluate` | Run leak-free CV, cross-fitted `sigmoid`/`isotonic` calibration, OOF-frozen thresholding, dummy baselines, and bounded worst-slice CIs |
| `caliper compare-splits` | Measure optimism gap (`naive - safe` + 95% Student-$t$ CI) across paired seeds/windows |
| `caliper drift` | Measure KS + BH-FDR, IQR-normalized Wasserstein-1, categorical TVD, unseen categories, and reusable JSON profiles (`WARN` by default) |
| `caliper keygen` | Generate an Ed25519 keypair outside any bundle and update a pinned keyring |
| `caliper package` | Assemble `model.joblib`, `model_card.json`, evidence JSONs, canonical RFC 8785 `manifest.json`, and Ed25519 `manifest.sig` |
| `caliper verify` | Enforce bounds, Ed25519 signature, and SHA-256 digests strictly before deserialization |
| `caliper release check` | Re-verify bundle and emit `APPROVED` / `REJECTED` / `INCONCLUSIVE` (`release_decision.json`) |

Exit codes: `0` (pass / approved), `1` (gate failed or inconclusive by default), `2` (invalid input / policy / missing optional extra), `3` (unexpected runtime error), `4` (bundle verification or signature error).

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured multi-dataset recall (`1.0000` on overlap, group, temporal, label-window, target-proxy, and drift faults; `0.0000` clean-split hard FPR) alongside explicitly documented misses (`F7` near-duplicate noise, `F8` opaque group renames, `F9` whitespace/case variants).

---

## System architecture

```mermaid
flowchart LR
    Ingest["Bounded Ingestion\n(utils/paths/, utils/parsing/,\n200 MB / 1M rows / 400 MB RAM)"]
    Gate["CLI Audit Gate\n(caliper audit + caliper.toml\nDuplicate / Group / Temporal)"]
    Drift["Dataset Drift Checks\n(KS + BH-FDR, categorical TVD)"]
    Pipeline["Leak-free Pipeline\n(Train split -> ColumnTransformer\n-> KFold / Expanding OOF)"]
    Signing["HMAC-SHA256 Signing\n(Models/.model_signing_key\n.joblib + .joblib.sig)"]

    Ingest --> Gate
    Ingest --> Drift
    Ingest --> Pipeline
    Pipeline --> Signing
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the component breakdown and [docs/decisions/README.md](docs/decisions/README.md) for `ADR-001` through `ADR-005`.

---

## Security and methodology controls

| Concern | Typical tabular demo | Caliper |
|---|---|---|
| Train/test leakage gates | Unchecked `train_test_split` | `caliper audit` CLI checking exact duplicate overlap, shared `--group-col` groups, and future `--time-col` rows with `0`/`1`/`2` CI exit codes |
| Preprocessing and thresholds | Global `StandardScaler` and fixed `0.50` cutoff | `ColumnTransformer` inside `Pipeline` + `Dummy` baselines, OOF cutoff tuning (with expanding-window collector for `TimeSeriesSplit`) isolating `X_test` |
| Model persistence | Raw `pickle` or `joblib.load` on untrusted files | HMAC-SHA256 `.joblib.sig` verified in memory against `0o600` local key before `joblib.load()` (guards against unsigned/altered `.joblib` files under `Models/.model_signing_key`, not host root compromise) |
| Drift monitoring | Visual histograms or raw mean deltas | Two-sample KS with BH-FDR ($Q = 0.05$) and categorical TVD ($\ge 0.20$) |
| Ingestion and export safety | Unbounded `read_csv` or `read_excel` | 200 MB, 1M row, and 400 MB deep RAM limits, `.xlsx` ZIP-bomb and XML DTD checks, read-only SQLite authorizer, and CSV formula escaping |

---

## Quickstart

### Local setup

Prerequisites: Python `3.11+` and an activated virtual environment (see [docs/SETUP.md](docs/SETUP.md) for OS-specific steps).

```bash
pip install -r requirements.txt
pip install -e .
python examples/hero_demo.py
streamlit run app.py
```

Expected output: `examples/hero_demo.py` demonstrates the random-split vs grouped-split leakage gate in under 5 seconds; `streamlit run app.py` launches the optional interactive UI at `Local URL: http://127.0.0.1:8501`.

### Docker quickstart

Prerequisites: Docker Engine and Docker Compose v2.

```bash
docker compose up --build
```

Expected output: container builds cleanly as non-root `appuser`, binds `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and passes `scripts/healthcheck.py` against `/_stcore/health`.

---

## Optional Streamlit workbench views

![Caliper overview](assets/workbench-overview.png)

| Drift checks (KS, BH-FDR, and TVD) | Signed model and CLI export |
|---|---|
| ![Dataset comparison](assets/ml-drift.png) | ![Signed model export](assets/signed-export.png) |

| Group | View | Scope |
|---|---|---|
| Overview | `app.py`, `pages/dashboard.py` | Navigation, seeded datasets, Data Hygiene Index (0 to 100 average of completeness and row uniqueness), profiling, filtering |
| Data Management | `pages/upload.py`, `pages/cleaning.py`, `pages/feature_engineering.py` | Bounded multi-format upload and merge, read-only SQLite extraction, imputation, transforms, Mutual Information ranking |
| Exploratory Analysis | `pages/eda.py`, `pages/visualization.py`, `pages/compare.py` | VIF, Tukey IQR and Z-score outliers, ANOVA, downsampled Plotly charts, KS with BH-FDR and TVD drift |
| Machine Learning | `pages/ml.py`, `pages/predict.py` | Fold-isolated training across 4 classifiers and 4 regressors, OOF/expanding-window threshold tuning, HMAC-verified scoring, standalone CLI export |
| Audit & Reports | `pages/audit.py`, `pages/release.py`, `pages/report.py` | Thin SDK audit and `compare-splits` view, offline Ed25519 bundle verifier / `release check` verdict view, ReportLab PDF export with PII redaction |

---

## Verification and commands

| Command | Purpose |
|---|---|
| `caliper audit --train a.csv --test b.csv --group-col id --json` | Enforce release gates on train/test splits |
| `python scripts/evaluate_fault_injection.py --trials 20` | Reproduce leakage detection recall and false-alarm rates |
| `ruff check .` | Lint codebase per `pyproject.toml` |
| `mypy utils pages app.py scripts src/caliper` | Run static typechecks across core SDK, UI, and scripts |
| `pytest --cov=utils --cov-report=term-missing` | Run full test suite with `utils/` coverage |
| `python scripts/verify_pipeline.py` | Run layout, dependency, HMAC tamper-rejection, and unit tests |

---

## Documentation

- [5-Minute Quickstart](docs/QUICKSTART.md)
- [Policy Reference (`caliper.toml`)](docs/POLICY.md)
- [Checks & Failure Modes](docs/CHECKS.md)
- [CI/CD Integration Guide](docs/CI.md)
- [Security Model Summary](docs/SECURITY_MODEL.md)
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
