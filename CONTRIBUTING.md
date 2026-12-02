# Contributing to Caliper

Keep changes focused, local-first, tested, and aligned with existing module boundaries.

## Development Setup

1. Follow [docs/SETUP.md](docs/SETUP.md) to create `.venv` and install `requirements.txt`.
2. Run lint, typecheck, and tests:
   ```bash
   ruff check .
   mypy utils
   pytest --cov=utils --cov-report=term-missing
   python scripts/verify_pipeline.py
   ```

## Conventions

- **Module boundaries:** Keep parsing, statistics, ML, and security logic inside `utils/`, leaving `app.py` and `pages/` as thin Streamlit views.
- **Centralized bounds:** Define file, row, column, and memory limits in `utils/limits.py` and path containment in `utils/paths/`.
- **Leak-free ML:** Keep preprocessing inside scikit-learn `Pipeline` and `ColumnTransformer` estimators rather than fitting transforms before train/test splitting.
- **Model integrity:** Preserve HMAC-SHA256 signing and in-memory signature verification for all `.joblib` persistence (`utils/model_security.py`, `utils/ml/`).
- **ADRs:** Record non-trivial architectural changes as numbered ADRs in `docs/decisions/` per [docs/decisions/README.md](docs/decisions/README.md).
- **Tests:** Add regression tests in `tests/` for bug fixes, parser changes, statistical metrics, or security boundaries.
- **Commits:** Use concise imperative messages (e.g., `fix: handle empty groups in anova summary`).
