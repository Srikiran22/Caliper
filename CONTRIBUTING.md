# Contributing to Caliper

Keep changes small, offline-safe, tested, and inside existing module boundaries.

## Setup & Checks

1. Set up `.venv` per [docs/developer/setup.md](docs/developer/setup.md) (`pip install -e ".[all,dev,docs]"`).
2. Run `make gate` (`scripts/check_gate.sh` or `scripts/check_gate.ps1`) before pushing (`ruff`, `mypy`, `verify_pipeline`, `mkdocs build --strict`, `pytest --cov`). On Python 3.13+, pass `--python-version 3.12` to `mypy` if NumPy stubs require 3.12+ syntax.

## Workflow & Conventions

- Branch off `main`, use [the PR template](.github/PULL_REQUEST_TEMPLATE.md), and keep all CI jobs (`lint-and-types`, `tests`, `docs`, `cross-platform`, `docker-build`) green.
- Dependency direction: **Workbench -> SDK only**. Keep `src/caliper/` free of `workbench`, `pages`, `app`, Streamlit, or Plotly imports. Within `workbench/`, preserve the acyclic DAG (`ui -> pdf -> data -> security -> ml -> config -> caliper`); call `caliper.*` directly without forwarding shims.
- Canonical ingestion/resource limits live in `src/caliper/io/limits.py` (re-exported with `Datasets/`, `Models/`, `Reports/` in `workbench/config/limits.py`).
- Keep preprocessing inside `Pipeline`/`ColumnTransformer`, bundle signing in `src/caliper/bundle/` (Ed25519), and local UI signing in `workbench/security/` (HMAC-SHA256).
- `pyproject.toml` is the canonical dependency manifest; keep `requirements.txt` aligned (`tests/test_deployment_config.py` checks parity).
- Update affected `docs/` (including numbered ADRs in [docs/decisions/](docs/decisions/README.md)), follow [docs/developer/releasing.md](docs/developer/releasing.md) for releases, and add offline regression tests under `tests/`.
