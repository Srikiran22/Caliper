# Testing and quality assurance

## 1. Testing principles

1. Tests redirect `utils.paths.DATASETS_DIR` and pass temporary directories to `save_trained_model` and `load_trained_model` so local datasets and saved models remain untouched.
2. Unit, security, and `AppTest` checks run offline with no network access.
3. Streamlit pages execute headless via `streamlit.testing.v1.AppTest` (`tests/test_page_smoke.py`, `tests/test_ui_workflows.py`).
4. Boundary tests verify path traversal, Windows reserved names and ADS, XML DTD/XXE, `.xlsx` ZIP bombs, CSV formula injection, memory/row/column limits, and tampered `.joblib` rejection.

## 2. Test modules (`tests/`)

| Module | Scope |
|---|---|
| `tests/test_app_version.py` | Package version lookup (`importlib.metadata` and `pyproject.toml` fallback) |
| `tests/test_benchmarks_and_demo.py` | Deterministic demo dataset generator and benchmark suite |
| `tests/test_core_pipeline.py` | Problem-type detection, model round-trips, multi-format parsing, `quality_metrics`, preprocessing, `schema_diff`, PDF generation |
| `tests/test_decision_threshold.py` | Threshold override behavior in `predict_with_model` and `evaluate_threshold_metrics` |
| `tests/test_deployment_config.py` | Multi-stage `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| `tests/test_documentation.py` | `README.md`, `docs/METHODOLOGY.md`, ADR structure, changelog ordering, and internal Markdown link checks |
| `tests/test_feature_engineering_and_eda.py` | `utils/feature_engineering.py` transforms and Mutual Information, `calculate_vif`, and `calculate_anova` |
| `tests/test_headless_imports.py` | Headless core-module imports without Streamlit and standalone `utils.parsing` initialization |
| `tests/test_inference_script_generation.py` | AST validation, subprocess execution, tampered-model rejection, invalid-threshold rejection |
| `tests/test_ingestion_parsers.py` | Delimited sniffing, JSON streaming, Parquet row bounding, HTML extraction, `.xlsx` ZIP bomb rejection |
| `tests/test_ml_and_drift.py` | `TimeSeriesSplit`, CV folds, baseline comparisons, KS + BH-FDR drift, categorical TVD, upload collision naming |
| `tests/test_observability.py` | Structured JSON/text logging, `run_context` and `entry_point` propagation, `timed_operation`, secret/PII redaction |
| `tests/test_offline_integrity.py` | Verifies external GenAI dependencies (`google-genai`, `pypdf`) remain absent |
| `tests/test_outlier_diagnostics.py` | `compute_outlier_summary` Tukey IQR fences, Z-scores, skewness/kurtosis labels |
| `tests/test_package_structure.py` | Lowercase package/module naming (`app.py`, `utils/`, `pages/`) and core imports |
| `tests/test_page_smoke.py` | Headless `AppTest` boot checks across `app.py` and `pages/*.py` plus seeded benchmark generation |
| `tests/test_security_boundaries.py` | HMAC verification, `__reduce__` blocking, path containment, XXE/DTD rejection, resource ceilings |
| `tests/test_theme_and_boundaries.py` | Theme tokens, path redaction (`sanitize_error_message`), Plotly styling, SVG wordmark |
| `tests/test_ui_hardening.py` | `.streamlit/config.toml` error-detail suppression and path redaction |
| `tests/test_ui_workflows.py` | Multi-file merges, row counting, logging config, PDF Unicode handling, ML/Predict workflows, PII/ID checks |
| `tests/test_verify_pipeline_cli.py` | Subprocess execution and exit code checks for `scripts/verify_pipeline.py --check-only` |

## 3. Running checks

```bash
# Static environment, layout, and HMAC tamper checks
python scripts/verify_pipeline.py --check-only

# Full verification runner (static checks and tests)
python scripts/verify_pipeline.py

# Pytest with 80% coverage gate across utils/ and src/caliper/
pytest --cov=utils --cov=src/caliper --cov-report=term-missing --cov-fail-under=80

# Lint and static typecheck
ruff check .
mypy utils pages app.py scripts src/caliper benchmarks
```

GitHub Actions (`.github/workflows/ci.yml`) runs three jobs in parallel: `lint-and-types` (`ruff check`, `mypy utils pages app.py scripts src/caliper benchmarks`, `scripts/verify_pipeline.py --check-only`), `tests` (`pip install -e ".[all,dev]"` and `pytest --cov=utils --cov=src/caliper --cov-report=term-missing --cov-fail-under=80` across the officially supported Python `3.11`, `3.12`, and `3.13` matrix, plus deterministic demo, hero demo, `examples/ci_release_gate/run_release_gate.py`, PR benchmark tier, and clean non-editable install smoke test), and `docker-build`. Dependabot (`.github/dependabot.yml`) checks `pip` and `github-actions` weekly.
