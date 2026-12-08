# Contributing

Keep changes small, well-tested, offline, and faithful to Caliper's architectural boundaries.

See repository `CONTRIBUTING.md` for workflow conventions, or use the quick reference below:

- **SDK vs. Workbench isolation:** All reusable validation, evaluation, drift, bundle, and release-gate logic lives in `src/caliper/` with zero imports from `workbench/`, `pages/`, `app.py`, or UI libraries (`streamlit`, `plotly`, `reportlab`, `matplotlib`).
- **Workbench subpackage DAG:** Modules in `workbench/` belong to one of six domain packages (`config`, `ml`, `security`, `data`, `pdf`, `ui`) obeying the acyclic DAG `ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config -> caliper` with zero legacy `utils` imports ([ADR-010](../decisions/0010-workbench-application-layer.md)).
- **Leak-free & fail-closed invariants:** Keep preprocessing inside scikit-learn `Pipeline` / `ColumnTransformer` objects, validate bundles before deserializing, and keep `caliper.io` resource bounds strictly enforced.
- **Documentation & tests:** Update impacted Diátaxis pages (`docs/`) and offline tests (`tests/`) alongside code changes, add ADRs in `docs/decisions/` for architectural decisions, and ensure `mkdocs build --strict` and `pytest` pass cleanly before opening a PR.

Next steps: read [Development Setup](setup.md) and [Testing & QA](testing.md).
