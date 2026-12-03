# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Standardized package metadata (`caliper`), Docker service names, CI checks, UI views, and documentation on Caliper.
- Split ML, path/file-I/O, and parsing helpers into packages under `utils/ml/`, `utils/paths/`, and `utils/parsing/`.
- Added `mypy utils` and `pytest --cov=utils --cov-report=term-missing` alongside `ruff check .` in `.github/workflows/ci.yml` and `pyproject.toml`.
- Added `scripts/generate_demo_data.py`, `scripts/benchmark.py`, and `docs/BENCHMARKS.md`, moved `start.bat` to `scripts/start.bat`, and updated ADRs with verification links.

### Fixed
- Resolved `mypy utils` type errors across `utils/` and ensured clean CI checkouts create `Datasets/` before path-resolution tests run.
- Updated `actions/checkout`, `actions/setup-python`, and locked Python dependencies in `requirements-lock.txt`.

## [2.2.0] - 2026-11-25

### Changed
- Consolidated branch history onto `main`, added architecture decision records (`ADR-001` through `ADR-005`), and aligned docs with version `2.2.0` in `pyproject.toml`.
- Fixed uppercase `Pages/` and `Utils/` paths in tests for case-sensitive filesystems, aligned `docker-compose.yml` volume mounts (`./Datasets`, `./Models`, `./Reports`) and `scripts/verify_pipeline.py` directory checks, set `requires-python = ">=3.11"`, and updated `requirements-lock.txt`.

### Removed
- Removed internal planning notes and legacy cloud-assistant references.

## [3.0.0] - 2026-11-16

### Refactored
- Standardized source layout to lowercase `snake_case` (`app.py`, `utils/`, `pages/`).
- Removed external LLM API dependencies, OCR converters, and AST execution sandboxes so all analytics run locally.
- Replaced large CSS overrides with theme tokens (<100 LOC) and native Streamlit styling.

### Added
- Candidate threshold evaluation ($0.05 \le \tau \le 0.95$) for binary classification (precision, recall, F1, MCC) using out-of-fold probabilities.
- Standalone CLI inference script export with HMAC signature verification and schema checks.
- Tukey IQR fences ($k=1.5$ to $3.0$), Z-score counts, skewness, kurtosis, and shape labels in `utils/eda_logic.py`.
- Multi-stage `Dockerfile` running as non-root `appuser` and GitHub Actions workflow.
- Pipeline verification script (`scripts/verify_pipeline.py`) and statistical notes (`docs/METHODOLOGY.md`).
