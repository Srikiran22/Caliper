# ADR-007: Standalone SDK in `src/caliper` with Streamlit UI as a thin client

## Status
Accepted (completed in Phase 3A; superseded `utils/` shims via [ADR-010](0010-workbench-application-layer.md))

## Date
2026-12-05

## Context
Core headless CLI code (`src/caliper/cli.py`) currently imports ingestion limits and readers from `utils/`, while `utils/checks.py` re-exports from `caliper`, and `pyproject.toml` installs `utils`, `pages`, Streamlit, Plotly, and ReportLab as hard dependencies. CI users who only want `caliper audit` should not need UI or PDF dependencies or risk top-level `utils`/`pages` namespace collisions.

## Decision
Establish a strict dependency direction between the SDK and the UI:
- `src/caliper/` is the canonical headless SDK and CLI package with zero imports from `utils/`, `pages/`, Streamlit, Plotly, Matplotlib, or ReportLab.
- `app.py`, `pages/`, and UI-only helpers in `utils/` act as a thin client over `caliper` APIs.
- During the transition period (Phases 0–1), legacy `utils.*` imports remain functional via compatibility shims (such as `utils/checks.py`) while readers, limits, evaluation, and drift modules are extracted into `src/caliper/`.

## Alternatives considered

### Keep statistical and audit logic inside `utils/`
Leaving `utils/` as a top-level package risks site-packages collisions and prevents a lean headless `pip install caliper` distribution. Rejected.

### Immediate big-bang removal of `utils/`
Deleting `utils/` in one commit would break existing UI pages and tests simultaneously. Rejected in favor of incremental extraction with shims.

## Consequences
- `src/caliper/` remains importable without Streamlit (`tests/test_headless_imports.py`).
- Packaging work in Phase 1 can split UI/reporting/data extras cleanly in `pyproject.toml`.

## Verification
- Modules: [src/caliper/results.py](../../src/caliper/results.py), [workbench/__init__.py](../../workbench/__init__.py), [pyproject.toml](../../pyproject.toml)
- Tests: [tests/test_headless_imports.py](../../tests/test_headless_imports.py), [tests/test_caliper_results.py](../../tests/test_caliper_results.py)
