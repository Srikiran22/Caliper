# ADR-010: Domain-structured `workbench/` application layer replacing `utils/`

## Status
Accepted (completes [ADR-007](0007-sdk-and-thin-ui-boundary.md))

## Date
2026-12-05

## Context
[ADR-007](0007-sdk-and-thin-ui-boundary.md) introduced the boundary between the headless `src/caliper/` SDK and the source-checkout Streamlit workbench while keeping compatibility shims under a generic `utils/` directory. Over time `utils/` accumulated 46 modules mixing pure SDK forwarding shims (`checks.py`, `frames.py`, `parsing/{bounds,delimited,json_stream}.py`) with genuine workbench services, UI helpers, PDF generation, and local HMAC signing.

## Decision
Replace `utils/` with a layered `workbench/` package organized into six cohesive domain subpackages and retire all pure SDK forwarding shims:
- `workbench.config` (`limits.py`, `paths.py`, `storage.py`, `logging.py`): workspace roots (`DATASETS_DIR`, `MODELS_DIR`, `REPORTS_DIR`), path containment, atomic I/O, reserved OS names, and structured logging.
- `workbench.ml` (`contracts.py`, `features.py`, `training.py`, `evaluation.py`, `thresholds.py`, `importances.py`, `inference.py`, `export.py`): local workbench model training, threshold tuning, inference, and CLI export.
- `workbench.security` (`model_signing.py`, `persistence.py`, `privacy.py`, `upload_guards.py`): local HMAC-SHA256 artifact signing, upload hashing/guards, and PII screening.
- `workbench.data` (`readers.py`, `markup.py`, `batch.py`, `quality.py`, `preprocessing.py`, `eda.py`, `feature_engineering.py`, `sampling.py`, `drift.py`): workbench ingestion, cleaning, EDA, feature engineering, and UI drift wrappers delegating statistical/parsing primitives to `caliper.*`.
- `workbench.pdf` (`builder.py`, `sections.py`, `tables.py`, `charts.py`, `fonts.py`, `formatting.py`): ReportLab + Matplotlib PDF reporting.
- `workbench.ui` (`theme.py`, `session.py`, `charts.py`, `ml_helpers.py`): Streamlit session state, styling tokens, and Plotly visual helpers.

Internal dependencies follow a strict acyclic layer DAG (`ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config -> caliper`), enforced alongside zero `utils` imports and UI library isolation by `tests/test_architecture_boundaries.py`.

## Alternatives considered

### Keep `utils/` shims indefinitely alongside `workbench/`
Keeping both namespaces perpetuates dual import paths, bloats test surface, and hides circular or inverted dependencies. Rejected once all internal callers moved cleanly to `caliper.*` and `workbench.*`.

### Bundle `workbench/` inside the `caliper` wheel
Installing workbench UI and PDF application modules into `site-packages` would violate [ADR-008](0008-lean-headless-packaging-and-extras.md). Rejected: `workbench/` stays source-checkout-only alongside `app.py` and `pages/`.

## Consequences
- Every pure SDK shim (`utils/checks.py`, `utils/frames.py`, `utils/parsing/*`) is removed; callers import directly from `caliper.results`, `caliper.io.*`, and `caliper.drift`.
- Headless workbench subpackages (`config`, `ml`, `security`, `data`) import cleanly without Streamlit, Plotly, ReportLab, or Matplotlib.
- Subpackage dependency direction and zero top-level cycles are verified continuously in CI.

## Verification
- Modules: [workbench/__init__.py](../../workbench/__init__.py), [tests/test_architecture_boundaries.py](../../tests/test_architecture_boundaries.py)
- Tests: [tests/test_architecture_boundaries.py](../../tests/test_architecture_boundaries.py), [tests/test_headless_imports.py](../../tests/test_headless_imports.py), [tests/test_documentation.py](../../tests/test_documentation.py)
