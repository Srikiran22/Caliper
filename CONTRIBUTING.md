# Contributing to Caliper

Keep changes small, tested, offline, and within existing module boundaries.

## Development setup

1. Follow [docs/SETUP.md](docs/SETUP.md) to create `.venv` and install `requirements.txt`.
2. Run lint, typecheck, and tests before pushing:
   ```bash
   ruff check .
   mypy utils
   pytest --cov=utils --cov-report=term-missing
   python scripts/verify_pipeline.py
   ```

## Conventions

- Keep parsing, statistics, ML, and security logic inside `utils/`, leaving `app.py` and `pages/` as Streamlit UI wrappers.
- Keep file, row, column, and memory limits in `utils/limits.py` and path containment in `utils/paths/`.
- Keep ML preprocessing inside scikit-learn `Pipeline` and `ColumnTransformer` objects instead of fitting transforms before the train/test split.
- Keep HMAC-SHA256 signing and in-memory signature verification around `.joblib` reads and writes (`utils/model_security.py`, `utils/ml/`).
- Record architectural changes as numbered files in `docs/decisions/` per [docs/decisions/README.md](docs/decisions/README.md).
- Add regression tests in `tests/` for bug fixes, parser edge cases, statistical calculations, or security checks.
- Write short imperative commit messages (for example, `fix: handle empty groups in anova summary`).
