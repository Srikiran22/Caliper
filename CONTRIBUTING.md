# Contributing to Caliper

Keep changes small, tested, offline, and within existing module boundaries.

## Development setup

1. Follow [docs/developer/setup.md](docs/developer/setup.md) to create `.venv` and install canonical dependencies (`pip install -e ".[all,dev,docs]"`). Optionally install the local hooks with `pre-commit install`.
2. Run lint, typecheck, static checks, strict docs build, and tests before pushing:
   ```bash
   ruff check .
   mypy workbench pages app.py scripts src/caliper benchmarks
   python scripts/verify_pipeline.py --check-only
   mkdocs build --strict
   pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
   ```
   Or use the `Makefile` shortcuts (`make lint`, `make typecheck`, `make verify`, `make test`, `make gate`). If running `mypy` locally on Python 3.13+ where newer NumPy stubs require 3.12+ syntax, pass `--python-version 3.12` (CI pins Python 3.11 in `pyproject.toml`).

## Branching and review workflow

- Use short-lived branches off `main` and open a pull request using [the PR template](.github/PULL_REQUEST_TEMPLATE.md).
- Keep all CI checks (`lint-and-types`, `tests`, `docker-build`) green before merging; enable GitHub branch rulesets to enforce required checks and `.github/CODEOWNERS` reviews on `main`.
- Squash or rebase clean history onto `main`, write short imperative commit messages (for example, `fix: handle empty groups in anova summary`), and tag releases from `main`.
- Automated or AI-assisted contributions are accepted only when the contributor understands, tests, and verifies every line, license boundary, and claim in the diff.

## Conventions

- Keep standalone SDK/CLI logic (`audit`, `evaluation`, `drift`, `bundle`, `release`, `io`, `splitting`, `policy`) inside `src/caliper/` with zero `workbench`, `pages`, `app`, Streamlit, or Plotly imports (`Workbench -> SDK` dependency direction only).
- Organize workbench services cleanly across the six layered packages under `workbench/` (`config`, `ml`, `security`, `data`, `pdf`, `ui`, following `ui -> pdf -> data -> security -> ml -> config -> caliper`). Do not add generic `utils/` catch-all modules or compatibility forwarding shims; call `caliper.*` directly from workbench code.
- Keep canonical file, row, column, and memory limits in `src/caliper/io/limits.py` (`workbench/config/limits.py` re-exports those limits alongside workspace roots `Datasets/`, `Models/`, `Reports/`) and path containment in `workbench/config/paths.py`.
- Keep ML preprocessing inside scikit-learn `Pipeline` and `ColumnTransformer` objects instead of fitting transforms before the train/test split.
- Keep Ed25519 manifest signing and single-read in-memory verification for release bundles (`src/caliper/bundle/`) and HMAC-SHA256 verification for local workbench artifacts (`workbench/security/model_signing.py`, `workbench/security/persistence.py`, `workbench/ml/`).
- Update `pyproject.toml` as the canonical source of dependencies and keep `requirements.txt` synchronized (`tests/test_deployment_config.py` verifies parity).
- Update impacted Diátaxis docs (`docs/`) alongside behavior changes, verify `mkdocs build --strict`, and record architectural trade-offs as numbered files in `docs/decisions/` per [docs/decisions/README.md](docs/decisions/README.md).
- Follow [docs/developer/releasing.md](docs/developer/releasing.md) when preparing a new release tag or wheel build.
- Add offline regression tests in `tests/` for bug fixes, parser edge cases, statistical calculations, or security checks.
