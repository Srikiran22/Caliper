# Installation & Supported Environments

## Python & OS support

Caliper requires **Python >= 3.11** (see `pyproject.toml`). Automated CI tests the full coverage matrix across Python **3.11, 3.12, and 3.13** on `ubuntu-latest` (Linux) and includes a **Python 3.12** cross-platform job covering `ubuntu-latest`, `windows-latest`, and `macos-latest` in `.github/workflows/ci.yml`.

- **Headless SDK/CLI (`caliper`)**: pure Python + NumPy, pandas, SciPy, scikit-learn, joblib.
- **Optional extras**: install only what your environment needs without pulling frontend libraries into CI runners.

## Install the headless SDK & CLI

```bash
# Minimal core CLI (CSV, TSV, JSON, JSONL, XML, HTML)
pip install .

# Recommended for CI pipelines using Ed25519 release bundles
pip install ".[security]"

# Add Parquet and Excel (.xlsx / .xls) ingestion support
pip install ".[data,security]"
```

!!! note "Source checkout vs. PyPI wheel"
    Building or installing from the repository (`pip install .`) packages only `src/caliper/` (`caliper` and `caliper-ui` entry points). The Streamlit Workbench (`app.py`, `pages/`, `workbench/`) is never written into `site-packages`.

## Install the source-checkout developer / UI environment

To develop Caliper, run benchmarks, build documentation, or launch the local Streamlit Workbench:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Full source-checkout environment (core + data + ui + report + security + dev)
pip install -e ".[all,dev]"

# Add MkDocs + Material + mkdocstrings for local documentation builds
pip install -e ".[docs]"
```

See [Supported Environments](../reference/environments.md) for exact package lists per extra and [SDK vs. Workbench](sdk-vs-workbench.md) for distribution boundaries.
