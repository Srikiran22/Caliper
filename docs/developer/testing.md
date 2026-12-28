# Testing and Quality Assurance

## 1. Testing principles

1. Tests redirect `workbench.config.paths` / `DATASETS_DIR` and pass temporary directories to `save_trained_model` and `load_trained_model` so workspace datasets and saved models remain untouched.
2. Unit, security, architecture-boundary, documentation, and `AppTest` checks run offline with zero network calls.
3. Streamlit pages execute headless via `streamlit.testing.v1.AppTest` (`tests/test_page_smoke.py`, `tests/test_ui_workflows.py`).
4. AST boundary checks (`tests/test_architecture_boundaries.py`) enforce SDK isolation, block legacy `utils` and private SDK imports in Workbench, and verify the acyclic `workbench/` subpackage DAG (`ui -> {pdf, data, security, ml, config}`, `pdf -> {data, security, config}`, `data -> {security, config}`, `security -> {ml, config}`, `ml -> config`).

## 2. Test modules (`tests/`)

| Module | Scope |
|---|---|
| `tests/test_app_version.py` | Package version lookup (`importlib.metadata` and `pyproject.toml` fallback) |
| `tests/test_architecture_boundaries.py` | AST import-boundary, `workbench/` layer DAG, cycle detection, and SDK-to-Workbench isolation checks |
| `tests/test_audit_v2.py` | Audit v2 canonical BLAKE2b duplicate overlap, conflicting labels, per-fold group leakage, temporal embargoes/label windows, feature contracts, target proxy, schema novelty, and end-to-end CI release-gate example |
| `tests/test_benchmarks_and_demo.py` | Deterministic demo dataset generator and benchmark suite |
| `tests/test_benchmarks_harness.py` | Cross-platform LF fixtures, SHA-256 dataset specs, Wilson CIs, PR-tier benchmark recall, drift sweep, and clean-commit provenance checks |
| `tests/test_caliper_audit_cli.py` | `caliper audit` CLI, JSON envelopes, schema validation, and exit codes |
| `tests/test_caliper_drift.py` | KS + BH-FDR, IQR-normalized Wasserstein-1, categorical TVD, reusable profiles, multivariate domain-classifier hardening, and CLI determinism |
| `tests/test_caliper_results.py` | `CheckResult`, `CheckStatus`, strict TOML policy validation |
| `tests/test_decision_threshold.py` | Threshold override behavior in `predict_with_model` and `evaluate_threshold_metrics` |
| `tests/test_deployment_config.py` | Multi-stage `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.github/workflows/ci.yml`, `pyproject.toml` & `requirements.txt` parity |
| `tests/test_documentation.py` | Diátaxis doc links, CLI `--help` sync, JSON schema inventory, `mkdocs build --strict`, executable examples, and changelog parity |
| `tests/test_evaluation_and_compare_splits.py` | Unified OOF cross-fitting, uniform/quantile calibration gating, slice metrics & cluster bootstrap, and equal-pool/overlap-HAC `compare-splits` |
| `tests/test_feature_engineering_and_eda.py` | `workbench/data/feature_engineering.py` transforms and Mutual Information, `calculate_vif`, and `calculate_anova` |
| `tests/test_headless_imports.py` | Headless core-module imports without Streamlit, standalone `caliper.io` / `workbench.data`, and lightweight CLI import isolation |
| `tests/test_hero_demo.py` | Reproducible Parkinsons random (`0.982`) vs. subject-grouped (`0.804`) hero demo |
| `tests/test_inference_script_generation.py` | Standalone inference script AST validation, subprocess execution, tampered-model rejection |
| `tests/test_ml_and_drift.py` | `TimeSeriesSplit`, CV folds, baseline comparisons, KS + BH-FDR drift, TVD, upload collision naming |
| `tests/test_model_security_boundaries.py` | HMAC verification, `__reduce__` pickle blocking, artifact bounds, and bundle key boundary tests |
| `tests/test_observability.py` | Structured JSON/text logging, `run_context` propagation, `timed_operation`, secret/PII redaction |
| `tests/test_offline_integrity.py` | Verifies external GenAI dependencies (`google-genai`, `pypdf`) remain absent |
| `tests/test_outlier_diagnostics.py` | `compute_outlier_summary` Tukey IQR fences, Z-scores, skewness/kurtosis labels |
| `tests/test_package_structure.py` | Lowercase package/module naming (`app.py`, `workbench/`, `pages/`) and core imports |
| `tests/test_page_smoke.py` | Headless `AppTest` boot checks across `app.py` and `pages/*.py` |
| `tests/test_parser_bounds.py` | Delimited sniffing, JSON streaming, XML DTD/entity guards, Parquet row bounding, HTML extraction, `.xlsx` ZIP bomb rejection |
| `tests/test_path_and_sqlite_isolation.py` | Path containment, Windows ADS/reserved names, CSV formula escaping, read-only SQLite authorizer |
| `tests/test_policy_and_fault_injection.py` | Fault injection checks and `caliper.toml` policy validation |
| `tests/test_property_based.py` | Hypothesis property tests for audit invariants, canonical hashing, splits, and calibration bounds |
| `tests/test_release_bundle.py` | Ed25519 keypairs/revocation/expiry, RFC 8785 manifests, single-read TOCTOU defense, duplicate/spoof fail-closed release checks |
| `tests/test_theme_and_boundaries.py` | Theme tokens, path redaction (`sanitize_error_message`), Plotly styling |
| `tests/test_ui_hardening.py` | `.streamlit/config.toml` error-detail suppression and path redaction |
| `tests/test_ui_workflows.py` | Multi-file merges, row counting, logging config, PDF Unicode handling, ML/Predict workflows, PII/ID checks |
| `tests/test_verify_pipeline_cli.py` | Subprocess execution and exit code checks for `scripts/verify_pipeline.py --check-only` |
| `tests/test_workbench_hardening.py` | Workbench ML validation, PII masking, chart bounds, EDA decoupling, and schema normalization |
| `tests/test_workbench_ingestion.py` | Workbench universal parsing, batch merges, dataset identity fingerprints, cache bounds |
| `tests/test_workbench_ml_and_quality.py` | Workbench ML pipeline round-trips, quality index, preprocessing, feature guards |
| `tests/test_workbench_pdf_and_security.py` | Workbench PDF report edge cases, XML DTD/depth guards, PII screening, CSV escaping |

## 3. Running checks & CI parity

Run `make gate` (`scripts/check_gate.sh` on POSIX, `scripts/check_gate.ps1` on Windows PowerShell) or individual `Makefile` targets (`make lint`, `make typecheck`, `make verify`, `make docs`, `make test`; see [Development Setup](setup.md)).

GitHub Actions (`.github/workflows/ci.yml`) enforces parallel jobs across `lint-and-types`, `docs`, `tests` (Python `3.11`, `3.12`, `3.13`), `cross-platform` (`ubuntu-latest`, `windows-latest`), and `docker-build`.
