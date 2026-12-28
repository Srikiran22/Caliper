# Caliper Documentation

Caliper is a local-first tabular ML validation engine, leakage auditor, drift monitor, and cryptographically verifiable release gate. It ships a headless Python SDK and CLI (`src/caliper/`) alongside an optional source-checkout Streamlit workbench (`app.py`, `pages/`, `workbench/`).

## Choose Your Path

| Role | Goal | Start Here |
|---|---|---|
| **ML Engineer / Data Scientist** | Catch duplicate, group, and temporal leakage and measure optimism gaps | [Quickstart](getting-started/quickstart.md) · [Leakage Detection](tutorials/leakage-detection.md) |
| **CI / Platform Engineer** | Enforce `APPROVED` / `REJECTED` / `INCONCLUSIVE` release gates in GitHub Actions | [CI Release Gate](tutorials/ci-release-gate.md) · [CLI Reference](reference/cli.md) |
| **Security & Governance** | Verify RFC 8785 manifests, Ed25519 signatures, and ingestion bounds | [Security Model](SECURITY_MODEL.md) · [Ed25519 Bundles](explanation/ed25519-bundles.md) |
| **Contributor** | Run checks, add ADRs, or understand the Workbench DAG | [Development Setup](developer/setup.md) · [Testing & QA](developer/testing.md) |

## Documentation Map

| Section | Focus | Start |
|---|---|---|
| **Getting Started** | Installation, packaging boundary, first gate | [Installation](getting-started/installation.md) · [Quickstart](getting-started/quickstart.md) |
| **Tutorials** | Hands-on CLI & Python walkthroughs | [Leakage Detection](tutorials/leakage-detection.md) · [Bundle Signing](tutorials/bundle-signing-and-verification.md) |
| **How-To Guides** | Policy, splits, ingestion bounds, keys, debugging | [Configure Policy](how-to/configure-policy.md) · [Troubleshooting](how-to/troubleshooting.md) |
| **Reference** | Python API, CLI flags, TOML keys, schemas, exit codes | [Python SDK API](reference/python-api.md) · [Configuration](reference/configuration.md) |
| **Explanation** | Architecture, math, security boundaries, benchmarks | [Architecture](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md) |
| **Developer** | Environment setup, QA suite, release flow, ADRs | [Release Guide](developer/releasing.md) · [ADRs](decisions/README.md) |

## Release-Gate Pipeline

```text
Dataset / Splits
  ├─ caliper audit         -> duplicates, groups, temporal lookahead, proxy & schema checks
  ├─ caliper evaluate      -> cross-fitted CV, calibration ECE, OOF thresholds, worst-slice CIs
  ├─ caliper drift         -> KS + BH-FDR, W1/IQR, categorical TVD, unseen categories
  └─ caliper package       -> RFC 8785 manifest + detached Ed25519 signature (external key)
        └─ caliper release check -> APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```

> **Note:** Installing `pip install .` (or a release wheel) installs only the headless SDK and CLI (`caliper`). The interactive Streamlit workbench runs from a source checkout or via `CALIPER_APP_PATH`. See [SDK vs. Workbench](getting-started/sdk-vs-workbench.md) for details.
