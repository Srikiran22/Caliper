# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- MkDocs Material documentation site (`mkdocs.yml`) with `mkdocstrings[python]` automatic public SDK API generation (`docs/reference/python-api.md`), Diátaxis guides (`getting-started/`, `tutorials/`, `how-to/`, `reference/`, `explanation/`, `developer/`), `docs` optional extra in `pyproject.toml`, strict docs validation in CI, and curated intermediate/advanced SDK examples (`examples/temporal_evaluation_walkthrough.py`, `examples/drift_and_bundle_workflow.py`).
- Replaced generic `utils/` namespace (`46` modules) with a domain-structured `workbench/` application package (`config`, `ml`, `security`, `data`, `pdf`, `ui` — [ADR-010](docs/decisions/0010-workbench-application-layer.md)), enforced via acyclic layer rules and legacy-`utils` import bans in `tests/test_architecture_boundaries.py`.
- Automated AST import-boundary enforcement (`tests/test_architecture_boundaries.py`, wired into CI `lint-and-types`) blocking SDK imports into workbench/UI packages, top-level circular imports, and cross-page/private-API coupling; broke `utils.ml` circular import edges (`utils/ml/persistence.py` and `utils/ml/training.py` now import `utils.ml.contracts` directly).
- Split oversized >1,000-line test suites (`test_core_pipeline.py`, `test_security_boundaries.py`, `test_ingestion_parsers.py`) by domain responsibility across seven focused modules with preserved test parity and zero fixture duplication.
- Decomposed high-complexity SDK orchestrators into cohesive private stage helpers while preserving public APIs, security invariants, and statistical behavior: `src/caliper/drift/runner.py::run_drift()`, `src/caliper/bundle/verify.py::_verify_bundle_impl()`, `src/caliper/evaluation/optimism.py::compare_splits()`, `src/caliper/evaluation/slices.py::evaluate_slices()`, and `src/caliper/cli.py::_build_parser()`.
- Configurable classification slice evaluation metric (`[evaluation].slice_metric` across `accuracy`, `f1`, `f1_macro`, `recall`, `precision`, and `balanced_accuracy`) with automatic class-imbalance accuracy warnings and cluster/group-aware holdout bootstrap (`bootstrap_unit="group"`) when `strategy="group"` / `groups` are supplied.
- Configurable `[evaluation].calibration_binning` (`"uniform"` or equal-mass `"quantile"`), reporting both `uniform_ece` and `adaptive_ece` alongside `non_empty_bins` / `sparse_bins` counts.
- `.gitattributes` enforcing consistent LF line endings across `.csv`, `.toml`, `.py`, `.md`, `.yml`, `.yaml`, `.json`, and `.sh` files across Windows and Linux checkouts.
- Frozen offline LF CSV benchmark fixtures under `benchmarks/data/` (`breast_cancer.csv`, `diabetes.csv`, `bank_marketing_temporal.csv`) paired with LF-normalized `examples/data/parkinsons.csv` so all benchmark SHA-256 checks are invariant across OS line endings and upstream `pandas`/`scikit-learn` versions.
- Cross-platform canonical DataFrame/schema fingerprinting in `caliper.fingerprint` (immune to `os.linesep`, `-0.0` vs `0.0`, NaN representations, datetime precision, and pandas 2 vs 3 string dtypes).
- End-to-end group-aware CI release-gate example ([`examples/ci_release_gate/`](examples/ci_release_gate/README.md)) executing `caliper audit -> evaluate -> drift -> package -> release check` with external secret/keyring signing, `.pem`-free artifact checks, and independent download-and-verify deployment gating, smoke-tested directly in `.github/workflows/ci.yml`.
- Benchmark improvements in [`benchmarks/`](benchmarks/run.py): separated IID no-shift false-alarm control (`N1_iid_no_shift`) from clean grouped/chronological split variance (`N2_grouped_temporal_clean_split`), controlled drift effect-size sweep (`0.25..1.50 SD`) with per-dataset breakdown in `docs/BENCHMARKS.md`, universal SHA-256 spec enforcement, provenance columns, `caliper_source_version` vs `caliper_installed_version`, and `git_commit` freshness checks.
- Packaging and repository metadata: `src/caliper/py.typed` (PEP 561), `[project.urls]` and `keywords` in `pyproject.toml`, `CITATION.cff`, `.github/ISSUE_TEMPLATE/audit_false_positive.yml`, `docs/README.md`, and `docs/GLOSSARY.md`.

### Changed
- Consolidated `pyproject.toml` as the single dependency source of truth (syncing `requirements.txt` and `requirements-lock.txt` to include `cryptography`, updating CI to `pip install -e ".[all,dev]"` across Python `3.11`/`3.12`/`3.13`, and expanding `mypy` to cover `benchmarks`).
- Converted `caliper.__init__`, `caliper.bundle.__init__`, `caliper.io.__init__`, `caliper.fingerprint`, `caliper.policy`, and `caliper.cli` command handlers to lazy loading so verification/release/keyring entry points run without importing `pandas`, `numpy`, `scipy`, `scikit-learn`, or `joblib`.
- Updated `caliper compare-splits` (`strategy="time"`) to sample naive random splits from the identical `[0, end_pos)` prefix pool (removing training-size confounding), compute Bartlett overlap-adjusted HAC Student-$t$ confidence intervals (`overlap_hac_t`) when chronological windows overlap, and emit fail-closed exit code `1` on `INCONCLUSIVE` results.
- Enriched failed/warned `CheckResult` payloads (`affected_rows`/`affected_rate`, temporal boundaries/indices, and `recommended_action`) and drift CLI summaries (`ks_stat`, `ks_qvalue`, `wasserstein_normalized`, `iqr_reference`, `tvd`, sample sizes).
- Clarified SDK (`src/caliper`) vs. optional root Streamlit workbench distribution boundaries (`caliper-ui --help`, `[ui]` extra metadata), Ed25519 vs. local HMAC trust models, and `joblib`/pickle signing provenance caveats across `README.md`, `SECURITY.md`, `docs/SECURITY_MODEL.md`, `docs/ARCHITECTURE.md`, `docs/CI.md`, `docs/SETUP.md`, `docs/TESTING.md`, and `ADR-009`.
- Split `docs/API.md` into separate [Python SDK API](docs/reference/python-api.md), [CLI Reference](docs/reference/cli.md), and [Internal Workbench API](docs/workbench/internal-api.md) guides; updated `README.md` to match equal-pool / `overlap_hac_t` temporal CI behavior and explicitly separate clean-split hard FPR (`0/80`) from drift warning rates (`5/80` IID, `29/80` grouped/temporal); unified `Makefile` and `requirements-lock.txt` lockfile generation from `pyproject.toml`; clarified that only pure `utils.*` SDK forwarding shims (not genuine workbench services like `utils/ml/` or `utils/pdf/`) are deprecation candidates; and removed broad global `DeprecationWarning` / `UserWarning` suppression in `pyproject.toml` (fixing `Pandas4Warning` on `'7d'` in `parse_min_time_gap`).

### Removed
- Removed the obsolete `utils/` top-level compatibility shims and forwarding barrels (`utils/checks.py`, `utils/frames.py`, `utils/parsing/*`, `utils/paths/__init__.py`, `utils/__init__.py`) after migrating all internal callers to `caliper.*` and `workbench.*`.

### Fixed
- Hardened `src/caliper/release.py` and `bundle/verify.py` against duplicate `check_id` last-write-wins overrides across evidence JSON files, reserved bundle-verification check spoofing (`artifact_signature`, `manifest_hashes`, etc.), malformed check records, and duplicate file paths in `manifest.json["files"]`.
- Fixed crashes in `caliper.drift.runner._run_domain_classifier_drift` on non-finite (`±inf`) numeric values and mixed-type categorical columns, and fixed `check_temporal_leakage()` duplicate-index row alignment in `prediction_time_col` validation.
- Anchored `.gitignore` rules (`/Datasets/`, `/Reports/`, `/Models/`) so `benchmarks/datasets/*.toml` are no longer ignored on case-insensitive filesystems, and tracked all four dataset specs.
- Eliminated the verify-to-load TOCTOU race in `src/caliper/bundle/loader.py` and `verify.py` via single-read atomic `read_verified_artifact_bytes()`.
- Fixed `caliper.fingerprint.get_caliper_version()` so source checkouts resolve version directly from `pyproject.toml` without being shadowed by stale local `.egg-info`.

## [3.0.0] - 2026-12-05

### Added
- `src/caliper/` standalone SDK (`CheckResult`, `CheckStatus`, `AuditPolicy`, `EvaluationPolicy`, `DriftPolicy`, `ReleasePolicy`, `caliper` CLI via `[project.scripts]`, and `caliper-ui` launcher) with zero Streamlit/UI runtime dependencies in core CLI execution.
- Phase 7 Thin UI & Docs (`pages/audit.py`, `pages/release.py`, `docs/QUICKSTART.md`, `docs/POLICY.md`, `docs/CHECKS.md`, `docs/CI.md`, `docs/SECURITY_MODEL.md`): Streamlit Audit & Optimism-Gap view, Release Bundle Gate verification view, direct `scipy` import removal from `pages/eda.py`, and compatibility-shim deprecation notice for top-level `utils.*` statistical/I/O shims scheduled for removal in a subsequent minor release.
- `src/caliper/` package (`CheckResult`, `CheckStatus`, `AuditPolicy`, `caliper audit` CLI via `[project.scripts]`, and `utils.checks` compatibility shim) enforcing duplicate overlap, group leakage, and temporal lookahead gates with JSON output and exit codes `0`/`1`/`2`.
- `caliper.toml` release-gate policy file, real UCI Oxford Parkinsons hero demo ([`examples/hero_demo.py`](examples/hero_demo.py)), and fault-injection recall benchmark ([`scripts/evaluate_fault_injection.py`](scripts/evaluate_fault_injection.py)).
- `[project].dependencies` in `pyproject.toml`.
- `.env.example` documenting optional logging and signing-key environment variables.
- `Makefile` command shortcuts and `pythonpath = ["."]` in `pyproject.toml` so `pytest` runs consistently on fresh checkouts.
- `tests/_subprocess_env.py`, `tests/conftest.py`, `scripts/check_gate.sh`, `scripts/check_gate.ps1`, and ADRs `0006`–`0008`.
- Standalone `caliper.io` bounded ingestion package (`limits`, `frames`, `bounds`, `delimited`, `json_stream`, `structured`, `security`, `readers`) with lazy optional imports (`pyarrow`, `openpyxl`, `xlrd`) and `MissingOptionalDependencyError` mapped to exit code `2`.
- `CheckStatus.NOT_APPLICABLE` and `CheckStatus.ERROR`, `CheckResult` metadata (`check_version`, `sufficient_evidence`, `evidence`), schema-versioned JSON envelope (`schemas/audit-1.0.json`), `caliper.fingerprint`, `caliper.audit(...) -> AuditReport` Python API, `--output`, `--no-timestamp`, `--debug`, and `--version` CLI flags.
- Audit v2 (`src/caliper/audit/` & `src/caliper/splitting/`): chunked BLAKE2b duplicate overlap (`fingerprint_version = "1"`) with `--id-col` exclusion and conflicting-label detection, per-fold CV group leakage (`--folds`) plus `group_holdout_split` / `group_kfold_split` / `stratified_group_kfold_split` / `time_holdout_split`, duration-based temporal embargo (`min_time_gap`), `--prediction-time-col` and `--label-end-col` window checks, `[features]` / `--exclude-cols` feature contracts, target-proxy & missingness-indicator screening, schema/category novelty checks, `--html` static reports, and 500k-row audit throughput benchmarking in `scripts/benchmark.py`.
- Phase 3 Evaluation, Calibration, Slices & Optimism Gap (`src/caliper/splitting/crossfit.py`, `src/caliper/evaluation/`, `src/caliper/policy.py`, `src/caliper/cli.py`, `src/caliper/schemas/evaluate-1.0.json`, `src/caliper/schemas/compare-splits-1.0.json`): `[evaluation]` TOML policy section (`EvaluationPolicy`, `load_evaluation_policy`), unified leak-free OOF collector (`collect_oof_predictions`, `build_cv_splits`), cross-fitted binary `sigmoid`/`isotonic` calibration with reliability bins and `min_calibration_positives` sufficiency gating (`SKIPPED`/`NOT_APPLICABLE`), OOF-frozen threshold tuning isolated from holdout, bounded depth $\le 2$ worst-slice evaluation with bootstrap CIs, dummy baselines (`baseline_lift`), regression (`mae`/`rmse`/`r2` + residual slices), `caliper evaluate`, and `caliper compare-splits`.
- Phase 4 Evidence-First Drift (`src/caliper/drift/`, `src/caliper/policy.py`, `src/caliper/cli.py`, `src/caliper/schemas/drift-1.0.json`, `utils/compare_logic.py`): `[drift]` TOML policy section (`DriftPolicy`, `load_drift_policy`), KS + Benjamini-Hochberg FDR + IQR-normalized Wasserstein-1 (reporting `undefined` when reference IQR is zero), categorical TVD and unseen-category rates, reusable JSON reference profiles (`--save-profile` / `--profile`), optional `--multivariate` domain-classifier drift, explicit unknown-performance-impact notices without labels, `WARN`-by-default policy semantics (failing only on `fail_on_drift = true` or `critical_features`), and `utils/compare_logic.py` delegation shim.
- Phase 5 Verifiable Release Bundle & Gate (`src/caliper/bundle/`, `src/caliper/release.py`, `src/caliper/policy.py`, `src/caliper/cli.py`, `src/caliper/schemas/model_card-1.0.json`, `src/caliper/schemas/release-1.0.json`, ADR-009): `[release]` TOML policy section (`ReleasePolicy`, `load_release_policy`), Ed25519 manifest signing and pinned keyring verification (`generate_ed25519_keypair`, revocation and `not_before`/`not_after` checks), RFC 8785 canonical `manifest.json`, versioned `model_card.json`, strict pre-deserialization verification (`caliper verify`, exit code `4`), fail-closed `caliper.load_model()` requiring `trusted=True` for legacy standalone `.joblib` files, `caliper keygen`, `caliper package`, and `caliper release check` emitting `APPROVED` / `REJECTED` / `INCONCLUSIVE` to `release_decision.json`.
- Phase 6 Reproducible Benchmark Harness & Honest Limitations (`benchmarks/`, `benchmarks/datasets/*.toml`, `benchmarks/results/latest.json`, `docs/BENCHMARKS.md`): multi-dataset checksummed fault catalogue covering exact/type-cast duplicates, group leakage, temporal lookahead, label-window overlap, target-proxy columns, covariate drift, negative controls with 95% Wilson CIs, and explicitly verified `out_of_scope` misses (`F7` near-duplicate noise, `F8` renamed group IDs, `F9` whitespace/case group variants), plus a PR benchmark tier in `.github/workflows/ci.yml`.
- `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/ISSUE_TEMPLATE/config.yml`, and `.github/CODEOWNERS`.
- Unit tests in `tests/test_feature_engineering_and_eda.py` covering `utils/feature_engineering.py`, `calculate_vif`, and `calculate_anova`, plus internal Markdown link validation in `tests/test_documentation.py`.

### Changed
- Standardized package metadata (`caliper`), Docker service names, CI checks, UI views, and documentation on Caliper.
- Restructured `pyproject.toml` into lean core dependencies (`numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`), optional extras (`data`, `ui`, `report`, `security`, `dev`, `all`), `src/`-only package discovery (`caliper*` + `schemas/*.json`), and `caliper-ui` launcher; converted `utils/limits.py`, `utils/frames.py`, `utils/parsing/*`, and `utils/paths/` to thin wrappers over `caliper.io`.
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
- Fixed `_get_or_create_model_signing_key()` race condition via atomic temp-file write + `os.link` and bounded wait/retry; fixed `NaN`/bool threshold validation, unknown `[audit]`/top-level TOML section rejection, mixed-timezone normalization, numeric/str group key canonicalization, null-rate warnings/skips, boundary-tie detection, `ndarray`/bool cell canonicalization, duplicate-column rejection, and exit code `3` runtime error envelopes in `src/caliper/`.
- Fixed SQLite `Path.as_uri()` handling for `#` filenames, structured JSON logger scalar-list retention and `allow_nan=False`, non-finite filtering in `utils/compare_logic.py`, `utils/eda_logic.py`, and `utils/pdf/tables.py`, stack-based nested HTML table parsing, XML CDATA `<!DOCTYPE` false positives, duplicate-column handling in `merge_frames()`, millisecond-epoch and sequential-ID false positives in `utils/privacy.py`, `+inf`/`-nan` CSV formula escaping, cumulative Parquet batch memory checks, `random_state` preservation in ML evaluation dicts, non-duplicate Fault C temporal injection in `scripts/evaluate_fault_injection.py`, and session-keyed UI state in `pages/ml.py`, `pages/eda.py`, and `pages/feature_engineering.py`.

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
