# Caliper

Caliper catches validation leakage and distribution issues in tabular ML workflows and outputs an `APPROVED`, `REJECTED`, or `INCONCLUSIVE` release decision you can enforce in CI.

[![CI](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml/badge.svg)](https://github.com/Srikiran22/Caliper/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs_Material-blue.svg)](https://srikiran22.github.io/Caliper/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

It combines a headless Python SDK and CLI (`src/caliper/`) with an optional local Streamlit workbench (`app.py`, `pages/`, `workbench/`).

---

## 60-second demo

Run [`examples/hero_demo.py`](examples/hero_demo.py) offline against the UCI Oxford Parkinsons dataset ([`examples/data/parkinsons.csv`](examples/data/parkinsons.csv), 195 recordings across 32 subjects):

```bash
pip install -e .
python examples/hero_demo.py
```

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

Row-level splitting leaks 26 subjects across train and test (`0.982` ROC-AUC); `GroupShuffleSplit` restores unseen-patient evaluation (`0.804` ROC-AUC).

---

## CLI commands (`caliper`)

Configured via [`caliper.toml`](caliper.toml). Exit codes: `0` pass, `1` gate failed/inconclusive, `2` bad input/policy/extra, `3` runtime error, `4` bundle verification failure.

| Command | Role |
|---|---|
| `caliper audit` | Check duplicates (BLAKE2b), conflicting labels, group/fold overlap, temporal embargoes/windows, forbidden columns, target proxies, and schema shifts |
| `caliper evaluate` | Run leak-free CV, cross-fitted `sigmoid`/`isotonic` calibration, OOF-frozen thresholding, dummy baselines, and bounded worst-slice CIs |
| `caliper compare-splits` | Quantify optimism (`naive - safe`) via paired `student_t` (group) or Bartlett-adjusted `overlap_hac_t` (sliding time windows) CIs |
| `caliper drift` | Run KS + BH-FDR, IQR-normalized Wasserstein-1, categorical TVD, unseen-category tests, and reusable JSON profiles (`WARN` default) |
| `caliper keygen` | Generate an external Ed25519 keypair and update a pinned keyring |
| `caliper package` | Build signed bundle (`model.joblib`, evidence JSONs, RFC 8785 `manifest.json`, Ed25519 `manifest.sig`) |
| `caliper verify` | Verify bundle bounds, Ed25519 signature, and SHA-256 digests in memory before deserialization |
| `caliper release check` | Re-verify bundle against `[release]` policy and emit `release_decision.json` |

Benchmark summary ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)): `1.0000` recall on in-scope injected faults, `0/96` hard audit false positives on both IID (`N1`) and clean grouped/temporal (`N2`) controls; non-blocking drift warnings occur at `6/96` on IID `N1` and `35/96` on clean `N2` (cohort variance). Out-of-scope: `F7` near-duplicate noise, `F8` opaque group renames, `F9` whitespace/case variants.

---

## System architecture

Two strictly separated layers ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [ADRs](docs/decisions/README.md)):

1. **Headless SDK & CLI (`src/caliper/`, shipped in wheel/sdist):** Zero UI dependencies; owns bounded I/O (`caliper.io`), audits, evaluation, drift, and Ed25519 release bundles.
2. **Optional Streamlit Workbench (`app.py`, `pages/`, `workbench/`):** Local exploration, training, and PDF export launched from a source checkout (or `CALIPER_APP_PATH`).

```mermaid
flowchart LR
    Ingest["caliper.io (200 MB / 1M rows)"] --> Audit["caliper audit"]
    Ingest --> Eval["caliper evaluate / compare-splits"]
    Ingest --> Drift["caliper drift"]
    Audit --> Bundle["caliper package (Ed25519)"]
    Eval --> Bundle
    Drift --> Bundle
    Bundle --> Gate["caliper verify + release check"]
```

---

## Security and methodology controls

| Area | Control |
|---|---|
| Ingestion bounds | 200 MB upload, 1M rows, 200 cols, 20M cells, 400 MB RAM caps; `.xlsx` ZIP-bomb & XML DTD checks; read-only SQLite; CSV formula escaping |
| Leak-free ML | `ColumnTransformer` inside `Pipeline` + `Dummy` baselines; expanding-window OOF thresholds; cross-fitted calibration; max-T slice CIs |
| Bundle & model trust | External Ed25519 + RFC 8785 manifest verified atomically in memory before `joblib.load()` (proves integrity/provenance, not arbitrary-pickle safety); local UI uses single-host HMAC-SHA256 |
| Drift & audit checks | Pooled BH-FDR ($Q = 0.05$), Wasserstein-1/IQR, TVD ($\ge 0.20$), non-blocking `WARN` defaults unless promoted in policy |

Details: [SECURITY.md](SECURITY.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## Quickstart

### Headless SDK & CLI

```bash
pip install .                  # core headless CLI (from source checkout or built wheel)
pip install ".[security]"      # adds cryptography for Ed25519 signing/verification
```

> **Note:** Install from a source checkout or built wheel (the `caliper` distribution name on PyPI is tracked in [Release Guide](docs/developer/releasing.md)). Installing `caliper[ui]` installs UI runtime libraries only—run `streamlit run app.py` or `caliper-ui` from a source checkout (or set `CALIPER_APP_PATH=/path/to/app.py`).

### Source checkout & examples

```bash
pip install -e ".[all,dev]"
python examples/hero_demo.py
python examples/ci_release_gate/run_release_gate.py
streamlit run app.py           # optional interactive UI
```

See [examples/README.md](examples/README.md) for all offline walkthroughs and [examples/ci_release_gate/workflow.yml](examples/ci_release_gate/workflow.yml) for GitHub Actions.

### Docker quickstart

```bash
docker compose up --build
```

Runs as non-root `appuser` on `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and passes `scripts/healthcheck.py`.

<details>
<summary>Workbench UI screenshots & page map</summary>

![Caliper overview](assets/workbench-overview.png)
![Dataset comparison](assets/ml-drift.png)
![Signed model export](assets/signed-export.png)

- **Overview & Data:** `app.py`, `pages/dashboard.py`, `pages/upload.py`, `pages/cleaning.py`, `pages/feature_engineering.py`
- **EDA & Drift:** `pages/eda.py`, `pages/visualization.py`, `pages/compare.py`
- **ML & Releases:** `pages/ml.py`, `pages/predict.py`, `pages/audit.py`, `pages/release.py`, `pages/report.py`

</details>

---

## Verification & Documentation

```bash
make gate                              # ruff, mypy, verify_pipeline, mkdocs --strict, pytest --cov
python benchmarks/run.py --tier pr     # fast fault-injection & negative-control benchmark
```

- **Reference:** [Documentation Hub](docs/index.md) · [Python SDK API](docs/reference/python-api.md) · [CLI Reference](docs/reference/cli.md) · [Configuration](docs/reference/configuration.md) · [Internal Workbench API](docs/workbench/internal-api.md)
- **Design & Governance:** [System Architecture](docs/ARCHITECTURE.md) · [Methodology](docs/METHODOLOGY.md) · [Benchmarks](docs/BENCHMARKS.md) · [ADRs](docs/decisions/README.md) · [Setup](docs/developer/setup.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)
