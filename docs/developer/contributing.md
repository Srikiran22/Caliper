# Contributing

Caliper welcomes focused, well-tested pull requests that preserve offline execution and strict architectural boundaries. See root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) for repository workflow policy.

## Architectural Rules

- **SDK vs. Workbench isolation:** Reusable validation, evaluation, drift, bundle, and release-gate logic lives in `src/caliper/` with zero imports from `workbench/`, `pages/`, `app.py`, or UI libraries (`streamlit`, `plotly`, `reportlab`, `matplotlib`).
- **Workbench subpackage DAG:** Modules under `workbench/` belong to six domain layers obeying `ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config -> caliper` with zero legacy `utils/` imports ([ADR-010](../decisions/0010-workbench-application-layer.md)).
- **Leak-free & fail-closed invariants:** Keep preprocessing inside scikit-learn `Pipeline` / `ColumnTransformer` objects, verify bundles in memory before deserializing, and keep `caliper.io` resource bounds strictly enforced.
- **Canonical manifest:** `pyproject.toml` is the single dependency source of truth; keep `requirements.txt` aligned (`tests/test_deployment_config.py` verifies parity).

## Pull Request Checklist

1. Add offline regression tests under `tests/` for bug fixes and new behavior.
2. Update impacted `docs/` pages and add numbered ADRs in [`docs/decisions/`](../decisions/README.md) for architectural changes.
3. Run `make gate` (`ruff check`, `ruff format --check`, `mypy`, `verify_pipeline`, `mkdocs build --strict`, `pytest --cov`).
4. Confirm all CI jobs pass: `lint-and-types`, `tests`, `docs`, `cross-platform`, and `docker-build`.

**Next:** [Development Setup](setup.md) · [Testing & QA](testing.md) · [Release Guide](releasing.md)
