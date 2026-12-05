# Caliper Documentation

Caliper is a local-first **tabular ML validation and release-gate SDK/CLI** (`src/caliper/`) paired with an optional source-checkout **Streamlit Workbench** (`app.py`, `pages/`, `workbench/`).

## Choose your path (Diátaxis)

| Section | Purpose | Start with |
|---|---|---|
| **Getting Started** | Install Caliper, understand the SDK vs. Workbench boundary, and run your first validation gate. | [Installation](getting-started/installation.md), [Quickstart](getting-started/quickstart.md) |
| **Tutorials** | Step-by-step hands-on walkthroughs using real and deterministic tabular datasets. | [Leakage Detection](tutorials/leakage-detection.md), [CI Release Gate](tutorials/ci-release-gate.md) |
| **How-To Guides** | Task-focused recipes for policy configuration, split design, key rotation, and automation. | [Configure Policy](how-to/configure-policy.md), [Troubleshooting](how-to/troubleshooting.md) |
| **Reference** | Auto-generated Python API docs, CLI options, JSON schemas, TOML keys, and exit codes. | [Python SDK API](reference/python-api.md), [CLI Reference](reference/cli.md) |
| **Explanation** | Design architecture, statistical formulas, trust boundaries, and benchmark limitations. | [Architecture](ARCHITECTURE.md), [Methodology](METHODOLOGY.md) |
| **Developer** | Source setup, test strategy, release checklist, internal Workbench modules, and ADRs. | [Development Setup](developer/setup.md), [ADR Index](decisions/README.md) |

## Core workflow at a glance

```text
Train/Test or Full Dataset
   │
   ├──► caliper audit          ──► canonical overlap, groups, temporal lookahead, proxy checks
   ├──► caliper evaluate       ──► leak-free CV, calibration ECE, OOF threshold, worst-slice CIs
   ├──► caliper drift          ──► KS + BH-FDR, W1/IQR, categorical TVD, unseen categories
   └──► caliper package        ──► RFC 8785 manifest + detached Ed25519 signature (external key)
             │
             ▼
        caliper release check  ──► APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```
