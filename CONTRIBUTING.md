# Contributing to Caliper

Keep changes small, tested, offline, and within existing module boundaries.

## Development setup

1. Follow [docs/SETUP.md](docs/SETUP.md) to create `.venv` and install canonical dependencies (`pip install -e ".[all,dev]"`).
2. Run lint, typecheck, static checks, and tests before pushing:
   ```bash
   ruff check .
   mypy utils pages app.py scripts src/caliper benchmarks
   python scripts/verify_pipeline.py --check-only
   pytest --cov=utils --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
   ```
   Or use the `Makefile` shortcuts (`make lint`, `make typecheck`, `make verify`, `make test`, `make gate`). If running `mypy` locally on Python 3.13+ where newer NumPy stubs require 3.12+ syntax, pass `--python-version 3.12` (CI pins Python 3.11 in `pyproject.toml`).

## Branching and review workflow

- Use short-lived branches off `main` and open a pull request using [the PR template](.github/PULL_REQUEST_TEMPLATE.md).
- Keep all CI checks (`lint-and-types`, `tests`, `docker-build`) green before merging; enable GitHub branch rulesets to enforce required checks and `.github/CODEOWNERS` reviews on `main`.
- Squash or rebase clean history onto `main`, write short imperative commit messages (for example, `fix: handle empty groups in anova summary`), and tag releases from `main`.
- Automated or AI-assisted contributions are accepted only when the contributor understands, tests, and verifies every line, license boundary, and claim in the diff.

## Conventions

- Keep standalone SDK/CLI logic (`audit`, `evaluation`, `drift`, `bundle`, `release`, `io`, `splitting`, `policy`) inside `src/caliper/` with zero `utils`, `pages`, `app`, Streamlit, or Plotly imports (`Workbench -> SDK` dependency direction only).
- Classify modules in `utils/` cleanly: internal workbench services (`utils/ml/`, `utils/pdf/`, `utils/charts.py`, `utils/dataset_ui.py`, `utils/eda_logic.py`, `utils/feature_engineering.py`, `utils/privacy.py`, `utils/preprocessing.py`, `utils/quality.py`, `utils/sampling.py`, `utils/theme.py`, `utils/logsys.py`, `utils/batch.py`, `utils/markup_parsing.py`, `utils/paths/`) implement local Streamlit app behavior, whereas pure SDK compatibility shims (`utils/checks.py`, `utils/frames.py`, `utils/parsing/{bounds,delimited,json_stream}.py`, plus canonical limits re-exports in `utils/limits.py`) bridge callers to `caliper.*` during migration. New SDK/CLI or external code must import from `caliper`, never `utils`; do not add new catch-all modules to `utils/`.
- Keep canonical file, row, column, and memory limits in `src/caliper/io/limits.py` (`utils/limits.py` re-exports those limits and defines workbench workspace roots `Datasets/`, `Models/`, `Reports/`) and path containment in `utils/paths/`.
- Keep ML preprocessing inside scikit-learn `Pipeline` and `ColumnTransformer` objects instead of fitting transforms before the train/test split.
- Keep Ed25519 manifest signing and single-read in-memory verification for release bundles (`src/caliper/bundle/`) and HMAC-SHA256 verification for local workbench artifacts (`utils/model_security.py`, `utils/ml/`).
- Update `pyproject.toml` as the canonical source of dependencies and keep `requirements.txt` synchronized (`tests/test_deployment_config.py` verifies parity).
- Update impacted docs alongside behavior changes, and record architectural trade-offs as numbered files in `docs/decisions/` per [docs/decisions/README.md](docs/decisions/README.md).
- Add offline regression tests in `tests/` for bug fixes, parser edge cases, statistical calculations, or security checks.
