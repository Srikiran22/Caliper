# Installation & Supported Environments

## Python & OS support

Requires **Python >= 3.11**. CI tests Python `3.11`, `3.12`, and `3.13` on `ubuntu-latest`, plus Python `3.12` cross-platform on `ubuntu-latest` and `windows-latest` (`.github/workflows/ci.yml`).

## Headless SDK & CLI

```bash
pip install .                  # Core headless CLI (CSV, TSV, JSON, JSONL)
pip install ".[security]"      # Adds Ed25519 keygen, package, verify, release check
pip install ".[data,security]" # Adds Parquet and Excel (.xlsx / .xls) support
```

!!! note "Distribution boundary"
    Install from a source checkout or built wheel (PyPI distribution naming is tracked in [Release Guide](../developer/releasing.md)). Installing `caliper` bundles only `src/caliper/` (`caliper` and `caliper-ui`); `app.py`, `pages/`, and `workbench/` stay in the source checkout.

## Contributor / Workbench environment

```bash
python -m venv .venv
source .venv/bin/activate          # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[all,dev,docs]"   # SDK + UI + PDF/security extras + dev tools + MkDocs
```

See [Supported Environments](../reference/environments.md) and [SDK vs. Workbench](sdk-vs-workbench.md).
