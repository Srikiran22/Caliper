# ADR-008: Lean headless `caliper` distribution with optional UI and data extras

## Status
Accepted

## Date
2026-12-05

## Context
Previously, `pyproject.toml` listed Streamlit, Plotly, ReportLab, Matplotlib, statsmodels, PyArrow, openpyxl, and xlrd as hard core dependencies, and packaged `utils*`, `pages*`, and `app.py` alongside `caliper`. This forced CI runners to download heavy UI/PDF dependencies just to run `caliper audit`, and risked top-level `utils` and `pages` namespace collisions in Python `site-packages`.

## Decision
Package `caliper` as a single lean wheel sourced exclusively from `src/caliper` (`where = ["src"]`, `include = ["caliper*"]`), with `schemas/*.json` included as package data:
- Core dependencies stay minimal for tabular validation: `numpy`, `pandas`, `scipy`, `scikit-learn`, and `joblib`.
- Optional capabilities are split into `[data]` (`pyarrow`, `openpyxl`, `xlrd`), `[ui]` (`streamlit`, `plotly`, `statsmodels`), `[report]` (`reportlab`, `matplotlib`), `[security]` (`cryptography`), `[dev]`, and `[all]`.
- `caliper.io` lazy-imports `pyarrow`, `openpyxl`, and `xlrd` inside format handlers and raises `MissingOptionalDependencyError` (mapped to CLI exit code `2` with an install hint) when absent.
- The Streamlit workbench (`app.py`, `pages/`, `workbench/` — originally `utils/`) stays runnable from the repository or Docker container (`PYTHONPATH=/app:/app/src`) without polluting `site-packages`.

## Alternatives considered

### Split into two separate PyPI distributions (`caliper` and `caliper-app`)
Two distributions add release synchronization overhead while the Streamlit workbench still lives in the same repository. Kept as a fallback if future UI packaging needs diverge.

### Keep all UI and data libraries in core dependencies
Leaves CI installs unnecessarily heavy and couples headless validation gates to frontend/reporting packages. Rejected.

## Consequences
- `pip install caliper` yields a working headless `caliper audit` CLI for CSV/TSV/JSON/JSONL with zero UI/PDF packages.
- Parquet and Excel audits require `pip install "caliper[data]"`.
- Top-level `utils`, `workbench`, and `pages` are not installed into `site-packages`.

## Verification
- Modules: [pyproject.toml](../../pyproject.toml), [Dockerfile](../../Dockerfile), [src/caliper/io/readers.py](../../src/caliper/io/readers.py), [src/caliper/io/structured.py](../../src/caliper/io/structured.py)
- Tests: [tests/test_deployment_config.py](../../tests/test_deployment_config.py), [tests/test_headless_imports.py](../../tests/test_headless_imports.py), [tests/test_caliper_audit_cli.py](../../tests/test_caliper_audit_cli.py)
