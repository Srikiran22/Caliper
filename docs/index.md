# Caliper Documentation

Local-first tabular ML validation SDK/CLI (`src/caliper/`) paired with an optional source-checkout Streamlit workbench (`app.py`, `pages/`, `workbench/`).

## Documentation Map

| Section | Focus | Start |
|---|---|---|
| **Getting Started** | Installation, packaging boundary, first gate | [Installation](getting-started/installation.md) · [Quickstart](getting-started/quickstart.md) |
| **Tutorials** | Hands-on CLI & Python walkthroughs | [Leakage Detection](tutorials/leakage-detection.md) · [CI Release Gate](tutorials/ci-release-gate.md) |
| **How-To Guides** | Policy, splits, ingestion bounds, keys, debugging | [Configure Policy](how-to/configure-policy.md) · [Troubleshooting](how-to/troubleshooting.md) |
| **Reference** | Python API, CLI flags, TOML keys, schemas, exit codes | [Python SDK API](reference/python-api.md) · [CLI Reference](reference/cli.md) |
| **Explanation** | Architecture, math, security boundaries, benchmarks | [Architecture](ARCHITECTURE.md) · [Methodology](METHODOLOGY.md) |
| **Developer** | Environment setup, QA suite, release flow, ADRs | [Development Setup](developer/setup.md) · [ADRs](decisions/README.md) |

## End-to-End Flow

```text
Dataset / Splits
  ├─ caliper audit         -> duplicates, groups, temporal lookahead, proxy & schema checks
  ├─ caliper evaluate      -> cross-fitted CV, calibration ECE, OOF thresholds, worst-slice CIs
  ├─ caliper drift         -> KS + BH-FDR, W1/IQR, categorical TVD, unseen categories
  └─ caliper package       -> RFC 8785 manifest + detached Ed25519 signature (external key)
        └─ caliper release check -> APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```
