# Supported Python Versions & Dependencies

Specifications match `pyproject.toml` and `.github/workflows/ci.yml`.

## Supported Runtime Matrix

| Dimension | Specification |
|---|---|
| **Python requirement** | `>= 3.11` |
| **CI verified versions** | Python `3.11`, `3.12`, `3.13` (`ubuntu-latest`) + cross-platform matrix across `ubuntu-latest` and `windows-latest` (Python `3.12`) in `.github/workflows/ci.yml` |
| **Local cross-platform checks** | LF line-ending canonicalization (`.gitattributes`), cross-platform DataFrame/schema fingerprints (`caliper.fingerprint`), and Windows/Linux path containment tests |

## Core Package Dependencies (`pip install caliper`)

Installed automatically with the headless `caliper` wheel (`src/caliper/`):

- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `scipy>=1.11.0`
- `scikit-learn>=1.3.0`
- `joblib>=1.3.0`
- `rfc8785>=0.1.4`

## Optional Dependency Extras

| Extra | Packages | Purpose |
|---|---|---|
| `[security]` | `cryptography>=42.0.0` | Ed25519 keygen, signing, keyring verification (`caliper keygen`, `package`, `verify`, `release check`). |
| `[data]` | `pyarrow>=14.0.0`, `openpyxl>=3.1.0`, `xlrd>=2.0.1` | Parquet (`.parquet`) and Excel (`.xlsx`, `.xls`) ingestion. |
| `[ui]` | `streamlit>=1.52.0`, `plotly>=5.18.0`, `statsmodels>=0.14.0` | Runtime packages for launching the source-checkout Workbench (`app.py`, `pages/`, `workbench/`). |
| `[report]` | `reportlab>=4.0.0`, `matplotlib>=3.7.0` | Workbench PDF export (`workbench/pdf/`). |
| `[docs]` | `mkdocs>=1.6.1,<2`, `mkdocs-material>=9.6`, `mkdocstrings[python]>=0.28`, `mike>=2.1` | Building and versioning documentation cleanly with `mkdocs build --strict` and `mike`. |
| `[dev]` | `ruff`, `mypy`, `pytest`, `pytest-cov`, `jsonschema`, `hypothesis>=6.100` | Linting, formatting, static typechecking, schema validation, property-based tests, and coverage gating. |
| `[all]` | Union of `[data]`, `[ui]`, `[report]`, `[security]` | Complete runtime environment (synchronized strictly with `requirements.txt` and `requirements-lock.txt`; `uv` is optional for regenerating the lockfile via `make lock`). |
