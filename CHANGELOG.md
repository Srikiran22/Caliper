# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `src/caliper/` package (`CheckResult`, `CheckStatus`, `AuditPolicy`, `caliper audit` CLI via `[project.scripts]`, and `utils.checks` compatibility shim) enforcing duplicate overlap, group leakage, and temporal lookahead gates with JSON output and exit codes `0`/`1`/`2`.
- `caliper.toml` release-gate policy file, real UCI Oxford Parkinsons hero demo ([`examples/hero_demo.py`](examples/hero_demo.py)), and fault-injection recall benchmark ([`scripts/evaluate_fault_injection.py`](scripts/evaluate_fault_injection.py)).
- `[project].dependencies` in `pyproject.toml`.
- `.env.example` documenting optional logging and signing-key environment variables.
- `Makefile` command shortcuts and `pythonpath = ["."]` in `pyproject.toml` so `pytest` runs consistently on fresh checkouts.
- `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/ISSUE_TEMPLATE/config.yml`, and `.github/CODEOWNERS`.
- Unit tests in `tests/test_feature_engineering_and_eda.py` covering `utils/feature_engineering.py`, `calculate_vif`, and `calculate_anova`, plus internal Markdown link validation in `tests/test_documentation.py`.

### Changed
- Standardized package metadata (`caliper`), Docker service names, CI checks, UI views, and documentation on Caliper.
- Split ML, path/file-I/O, and parsing helpers into packages under `utils/ml/`, `utils/paths/`, and `utils/parsing/`.
- Added `mypy utils` and `pytest --cov=utils --cov-report=term-missing` alongside `ruff check .` in `.github/workflows/ci.yml` and `pyproject.toml`.
- Added `scripts/generate_demo_data.py`, `scripts/benchmark.py`, and `docs/BENCHMARKS.md`, moved `start.bat` to `scripts/start.bat`, and updated ADRs with verification links.
- Pinned GitHub Actions in `.github/workflows/ci.yml` to commit SHAs with `persist-credentials: false`, job timeouts, and Dependabot `cooldown` settings.

### Fixed
- Hardened SQLite ingestion in `utils/paths/readers.py` and `pages/upload.py` with upload size checks, read-only `?mode=ro` connections, a read-only `set_authorizer()`, bounded row/column/cell/memory limits, and safe temporary-file cleanup.
- Fixed standalone CLI export (`utils/ml/export.py`) to verify and deserialize in-memory bytes via `io.BytesIO(content)` (eliminating TOCTOU) and stream CSV inputs under size/row/column/cell/RAM caps; checked `stat().st_size` before reading model artifacts in `load_trained_model()`, made `verify_model_artifact_signature()` strictly read-only when `.model_signing_key` is absent, escaped `positive_class` HTML in `utils/ui_ml_helpers.py`, added streaming decompression checks and `.xlsx` row-count protection to `_check_zip_bomb()`, and fixed category schema isolation, `pipe.classes_` alignment, bounded OOF probability estimation, cloned `dummy_pipe` preprocessors, and holdout isolation in threshold tuning.
- Expanded static typechecking in `.github/workflows/ci.yml`, `Makefile`, `pyproject.toml`, and project docs from `mypy utils` to `mypy utils pages app.py scripts`, backed by `@overload` signatures on `list_saved_models()`, `sample_for_visualization()`, `sample_for_analysis()`, and `sanitize_for_csv_export()`.
- Resolved `mypy` errors across `utils/`, `pages/`, `app.py`, and `scripts/` and verified clean CI checkouts pass `scripts/verify_pipeline.py --check-only` without pre-existing `Datasets/`, `Models/`, or `Reports/` directories.
- Vectorized `_cap_hue_column()` in `utils/charts.py` (with `Categorical` dtype support) and bound `pages/predict.py` scoring cache keys to `threshold_override` and validated datetime-converted probability features.
- Updated `actions/checkout`, `actions/setup-python`, and locked Python dependencies in `requirements-lock.txt`.
- Replaced the silent `TimeSeriesSplit` `cross_val_predict` fallback with an expanding-window OOF collector (`_collect_expanding_oof_proba()`) and visible warnings in `utils/ml/evaluation.py` and `utils/ui_ml_helpers.py`.
- Fixed nullable extension dtype (`boolean`, `Int64`, `Float64`) imputation in `fill_missing_values()`, excluded all-`NaN` target groups before group-count filtering in `calculate_anova()`, preserved unrounded BH-FDR $q$-values in `benjamini_hochberg_correction()`, and deduplicated numeric hue dropdown columns in `pages/visualization.py`.

### Removed
- Removed unused conversion-manifest helpers (`utils/paths/conversions.py`), unused Streamlit-coupled cache (`utils/parsing/cache.py`), unused PDF AI insight rendering hooks, and package-level `sys.modules.get` monkeypatch shims so core `utils.*` packages import cleanly without Streamlit.
- Consolidated regression tests into domain test modules and renamed `AIConversionRequired` to `UnstructuredInputError`.

## [2.2.0] - 2026-11-25

### Changed
- Consolidated branch history onto `main`, added architecture decision records (`ADR-001` through `ADR-005`), and aligned docs with version `2.2.0` in `pyproject.toml`.
- Fixed uppercase `Pages/` and `Utils/` paths in tests for case-sensitive filesystems, aligned `docker-compose.yml` volume mounts (`./Datasets`, `./Models`, `./Reports`) and `scripts/verify_pipeline.py` directory checks, set `requires-python = ">=3.11"`, and updated `requirements-lock.txt`.

### Removed
- Removed internal planning notes and legacy cloud-assistant references.

## [2.1.0] - 2026-11-16

### Changed
- Standardized source layout to lowercase `snake_case` (`app.py`, `utils/`, `pages/`).
- Removed external LLM API dependencies, OCR converters, and AST execution sandboxes so all analytics run locally.
- Replaced large CSS overrides with theme tokens (<100 LOC) and native Streamlit styling.

### Added
- Candidate threshold evaluation ($0.05 \le \tau \le 0.95$) for binary classification (precision, recall, F1, MCC) using out-of-fold probabilities.
- Standalone CLI inference script export with HMAC signature verification and schema checks.
- Tukey IQR fences ($k=1.5$ to $3.0$), Z-score counts, skewness, kurtosis, and shape labels in `utils/eda_logic.py`.
- Multi-stage `Dockerfile` running as non-root `appuser` and GitHub Actions workflow.
- Pipeline verification script (`scripts/verify_pipeline.py`) and statistical notes (`docs/METHODOLOGY.md`).
