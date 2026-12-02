# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Rebrand to Caliper:** Standardized package name (`caliper`), Docker service, CI checks, UI views, and documentation on Caliper.
- **Modularized Utilities:** Split monolithic ML, path/file-I/O, and parsing modules into focused subpackages under `utils/ml/`, `utils/paths/`, and `utils/parsing/`.
- **CI Quality Gates:** Added `mypy utils` and `pytest --cov=utils --cov-report=term-missing` alongside `ruff check .` in `.github/workflows/ci.yml` and `pyproject.toml`.
- **Documentation & Benchmarks:** Restructured `README.md`, tightened technical docs, added `## Verification` links to all ADRs, moved `start.bat` to `scripts/start.bat`, and added `scripts/generate_demo_data.py`, `scripts/benchmark.py`, and `docs/BENCHMARKS.md`.

## [2.2.0] - 2026-11-25

### Changed
- **Documentation & Version Alignment:** Consolidated branch history onto `main`, added Architecture Decision Records (`ADR-001` through `ADR-005`), and aligned documentation with package version `2.2.0` in `pyproject.toml`.
- **Cross-Platform & Build Consistency:** Fixed uppercase `Pages/` and `Utils/` paths in tests for case-sensitive filesystems, aligned `docker-compose.yml` volume mounts (`./Datasets`, `./Models`, `./Reports`) and `scripts/verify_pipeline.py` directory checks, set `requires-python = ">=3.11"`, and regenerated `requirements-lock.txt` without `google-genai` or `pypdf`.

### Removed
- Removed internal planning/research working notes and legacy cloud-assistant references.

## [3.0.0] - 2026-11-16

### Refactored
- **Local-First Transition:** Standardized source layout to lowercase `snake_case` (`app.py`, `utils/`, `pages/`).
- **Purged GenAI & Sandbox Dependencies:** Removed external LLM API dependencies, OCR converters, and AST execution sandboxes in favor of local tabular analytics.
- **UI Theming:** Replaced 953-line DOM overrides with CSS design tokens (<100 LOC) and native Streamlit styling.

### Added
- **Decision Threshold Optimization:** Candidate threshold evaluation ($0.05 \le \tau \le 0.95$) for binary classification (precision, recall, F1, MCC) from out-of-fold probabilities.
- **Standalone Inference Export:** CLI inference script export with HMAC signature verification and schema enforcement.
- **Outlier & Distribution Diagnostics:** Tukey IQR fences ($k=1.5 \dots 3.0$), Z-score screening, skewness, kurtosis, and shape classification.
- **Production 2-Stage Docker & CI:** Unprivileged multi-stage `Dockerfile` (`appuser`) and GitHub Actions workflow.
- **Pipeline Verification & Methodology:** Added `scripts/verify_pipeline.py` and `docs/METHODOLOGY.md`.
