# Caliper

Caliper catches the validation mistakes that make tabular models look better than they are, and turns the evidence into an `APPROVED`, `REJECTED`, or `INCONCLUSIVE` release decision you can enforce in CI.

[![CI](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Row-level random splits leak repeated entities, duplicate records, and future observations across train and test partitions. Caliper gives CI pipelines a lightweight, offline-first tabular validation toolkit and CLI (`src/caliper/`) combining split auditing, cross-fitted calibration and worst-slice evaluation, evidence-first drift checks, and Ed25519-signed release bundles, alongside an optional local Streamlit workbench at the repository root (`app.py`, `pages/`, `workbench/`).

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
| `caliper compare-splits` | Measure optimism gap (`naive - safe`) across paired seeds or equal-pool chronological windows (`student_t` CI for group splits; Bartlett-adjusted `overlap_hac_t` CI approximation for overlapping time windows, though noisy with very few windows) |
| `caliper drift` | Measure KS + BH-FDR, IQR-normalized Wasserstein-1, categorical TVD, unseen categories, and reusable JSON profiles (`WARN` by default) |
| `caliper keygen` | Generate an Ed25519 keypair outside any bundle and update a pinned keyring |
| `caliper package` | Assemble `model.joblib`, `model_card.json`, evidence JSONs, canonical RFC 8785 `manifest.json`, and Ed25519 `manifest.sig` |
| `caliper verify` | Enforce bounds, Ed25519 signature, and SHA-256 digests strictly before deserialization |
| `caliper release check` | Re-verify bundle and emit `APPROVED` / `REJECTED` / `INCONCLUSIVE` (`release_decision.json`) |

Exit codes: `0` (pass / approved), `1` (gate failed or inconclusive by default), `2` (invalid input / policy / missing optional extra), `3` (unexpected runtime error), `4` (bundle verification or signature error).

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured multi-dataset fault recall (`1.0000` across overlap, group, temporal, label-window, target-proxy, and `1.0 SD` drift faults) and clean-split audit hard FPR (`0/96 = 0.0000` on both IID `N1` and grouped/temporal `N2` controls), reported strictly separately from drift warning rates (`6/96 = 0.0625` statistical false alarms on IID `N1`; `35/96 = 0.3646` cohort/window variance warnings on clean grouped/temporal `N2` splits) and documented misses (`F7` near-duplicate noise, `F8` opaque group renames, `F9` whitespace/case variants).

---

## System architecture

Caliper has two clearly separated layers ([ADR-007](docs/decisions/0007-sdk-and-thin-ui-boundary.md)):

1. **Standalone SDK & CLI (`src/caliper/`, shipped in the `caliper` wheel/sdist):** zero Streamlit/Plotly runtime dependencies. Handles bounded tabular I/O (`caliper.io`), split audits (`caliper audit`), evaluation (`caliper evaluate`, `caliper compare-splits`), drift checks (`caliper drift`), Ed25519 release bundling (`caliper package`, `caliper verify`), and release gating (`caliper release check`).
2. **Optional Streamlit Workbench (repository root: `app.py`, `pages/`, `workbench/`):** local interactive exploration, training, and PDF reporting backed by `caliper.io`, `caliper.drift`, and single-host `HMAC-SHA256` convenience signing in `Models/`.

```mermaid
flowchart LR
    Ingest["Bounded I/O\n(caliper.io: 200 MB / 1M rows)"]
    Audit["Split & Contract Audit\n(caliper audit)"]
    Eval["CV, Calibration & Slices\n(caliper evaluate / compare-splits)"]
    Drift["Distribution Shift\n(caliper drift: WARN default)"]
    Bundle["Signed Release Bundle\n(caliper package + Ed25519)"]
    Gate["Release Gate\n(caliper verify + release check)"]

    Ingest --> Audit
    Ingest --> Eval
    Ingest --> Drift
    Audit --> Bundle
    Eval --> Bundle
    Drift --> Bundle
    Bundle --> Gate
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries and [docs/decisions/README.md](docs/decisions/README.md) for `ADR-001` through `ADR-010`.

---

## Security and methodology controls

| Concern | Typical tabular demo | Caliper |
|---|---|---|
| Train/test leakage gates | Unchecked `train_test_split` | `caliper audit` CLI checking canonical BLAKE2b duplicate overlap, shared `--group-col` / `--folds` entities, and `--time-col` / window lookahead (`0`/`1`/`2` CI exit codes) |
| Preprocessing and thresholds | Global `StandardScaler` and fixed `0.50` cutoff | `ColumnTransformer` inside `Pipeline` + `Dummy` baselines, OOF cutoff tuning (expanding-window collector for `TimeSeriesSplit`), cross-fitted calibration, and bounded worst-slice bootstrap CIs |
| Release bundle provenance | Raw `pickle` or `joblib.load` on untrusted files | `caliper package` writes canonical RFC 8785 `manifest.json` + detached Ed25519 `manifest.sig`; `caliper.load_model()` atomically verifies bounds, pinned keyring, and SHA-256 digests on the exact in-memory buffer before `joblib.load()`. Note: Ed25519 proves integrity and signer provenance, not sandboxed execution of arbitrary pickle types. |
| Local UI model signing | Unsigned local saves | Symmetric `HMAC-SHA256` `.joblib.sig` verified in memory against `0o600` `Models/.model_signing_key` (single-host convenience only) |
| Drift monitoring | Visual histograms or raw mean deltas | Two-sample KS with BH-FDR ($Q = 0.05$), IQR-normalized Wasserstein-1, categorical TVD ($\ge 0.20$), and unseen-category rates (`WARN` by default unless `fail_on_drift` or `critical_features`) |
| Ingestion and export safety | Unbounded `read_csv` or `read_excel` | 200 MB, 1M row, and 400 MB deep RAM limits, `.xlsx` ZIP-bomb and XML DTD checks, read-only SQLite authorizer, and CSV formula escaping |

---

## Quickstart

### SDK & CLI install (`src/caliper` only)

```bash
pip install .                  # core headless CLI (numpy, pandas, scipy, scikit-learn, joblib, rfc8785)
pip install ".[security]"      # adds cryptography for Ed25519 keygen, package, verify, release check
```

> **Distribution boundary:** Installing `caliper` (even `pip install "caliper[ui]"`) ships only the headless `src/caliper/` SDK and CLI; `[ui]` installs runtime UI packages only (`streamlit`, `plotly`, `statsmodels`) and does **not** bundle `app.py`, `pages/`, or `workbench/` into the wheel. To run `caliper-ui` or `streamlit run app.py`, run from a Caliper source checkout or set `CALIPER_APP_PATH=/path/to/app.py` (run `caliper-ui --help` for launcher details).

### Full end-to-end CI release gate (source checkout)

Prerequisites: Python `3.11+` and an activated virtual environment (see [Setup Guide](docs/developer/setup.md) for OS-specific steps and lockfiles).

```bash
pip install -e ".[all,dev]"
python examples/hero_demo.py
python examples/ci_release_gate/run_release_gate.py
```

`examples/ci_release_gate/run_release_gate.py` runs the full group-aware workflow (`caliper audit -> evaluate -> drift -> keygen -> package -> release check`) and outputs `APPROVED` (exit `0`). See [examples/ci_release_gate/README.md](examples/ci_release_gate/README.md) and [examples/ci_release_gate/workflow.yml](examples/ci_release_gate/workflow.yml) for copy-paste GitHub Actions setup.

### Optional Streamlit workbench launch

```bash
streamlit run app.py
```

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
| `python examples/ci_release_gate/run_release_gate.py` | Run complete `audit -> evaluate -> drift -> package -> release check` CI example |
| `python benchmarks/run.py --tier pr` | Reproduce fast multi-dataset fault-injection & negative-control benchmark |
| `ruff check .` | Lint codebase per `pyproject.toml` |
| `mypy workbench pages app.py scripts src/caliper benchmarks` | Run static typechecks across core SDK, UI, scripts, and benchmarks |
| `pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80` | Run full test suite with 80% coverage gate |
| `mkdocs build --strict` | Build canonical Diátaxis & auto-generated API docs (requires `.[docs]`) |
| `python scripts/verify_pipeline.py` | Run layout, dependency, HMAC tamper-rejection, and unit tests |

---

## Documentation

Browse the Diátaxis site locally (`mkdocs serve`) or start at the [Documentation Hub](docs/index.md):

- **Getting Started:** [Installation](docs/getting-started/installation.md) · [SDK vs. Workbench](docs/getting-started/sdk-vs-workbench.md) · [Quickstart & First Gate](docs/getting-started/quickstart.md)
- **Tutorials & Examples:** [Leakage Detection](docs/tutorials/leakage-detection.md) · [CI Release Gate](docs/tutorials/ci-release-gate.md) · [Curated Examples](examples/README.md)
- **How-To Guides:** [Configure Policy](docs/how-to/configure-policy.md) · [Split Strategies](docs/how-to/group-and-temporal-splits.md) · [Key Rotation](docs/how-to/signing-and-key-rotation.md) · [Troubleshooting](docs/how-to/troubleshooting.md)
- **Reference:** [Python SDK API](docs/reference/python-api.md) · [CLI Reference](docs/reference/cli.md) · [Configuration (`caliper.toml`)](docs/reference/configuration.md) · [Checks Catalog](docs/reference/checks.md) · [JSON Schemas](docs/reference/schemas.md) · [Exit Codes](docs/reference/exit-codes.md) · [Exceptions & Warnings](docs/reference/exceptions-and-warnings.md) · [Environments](docs/reference/environments.md)
- **Explanation:** [System Architecture](docs/ARCHITECTURE.md) · [Statistical & ML Methodology](docs/METHODOLOGY.md) · [Statistical Validation](docs/explanation/statistical-validation.md) · [Security Model](docs/SECURITY_MODEL.md) · [Measured Benchmarks](docs/BENCHMARKS.md) · [External Comparison](docs/benchmarks/external-comparison.md) · [ADRs (001-010)](docs/decisions/README.md)
- **Developer:** [Setup](docs/developer/setup.md) · [Testing](docs/developer/testing.md) · [Releasing](docs/developer/releasing.md) · [Contributing](CONTRIBUTING.md) · [Internal Workbench API](docs/workbench/internal-api.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)
- [License (MIT)](LICENSE)
