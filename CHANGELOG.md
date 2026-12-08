# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Removed `macos-latest` from the cross-platform CI matrix (retaining `ubuntu-latest` and `windows-latest`), fixed PEP 639 + PEP 440 pre-release tag routing, hardened `release_check()` policy loading and verify-to-parse byte capture, and fixed temporal audit, proxy threshold, and small-sample window edge cases.
- External validation feedback collection and distribution-name transition (`caliper-ml` on production PyPI if published publicly due to upstream `caliper` package registration).

## [3.0.0] - 2026-12-06

### Added
- Standalone headless SDK and CLI (`src/caliper/`: `caliper audit`, `evaluate`, `compare-splits`, `drift`, `keygen`, `package`, `verify`, `release check`, plus `caliper-ui`), bounded `caliper.io` ingestion, `caliper.toml` policy validation, RFC 8785 + Ed25519 release bundles, and single-host HMAC-SHA256 signing for local workbench models.
- Release automation, independent evaluation kit ([`examples/independent_eval/`](examples/independent_eval/README.md)), `MANIFEST.in` SDK sdist scoping, PyPI Trusted Publishing release workflow (`.github/workflows/release.yml`), and `mike`-versioned GitHub Pages documentation workflow (`.github/workflows/docs.yml`).
- Calibrated-null binomial gate (`null_ece_p95`, `calibration_null_pvalue`, bias-centered `ece_ci_low`/`ece_ci_high` reducing balanced `N=200` null `FAIL` rate from `35.2%` to `4.2%`), joint cross-family drift BH-FDR + Good-Turing finite-reference unseen allowance (`3.9%` on `zipf12`, `4.3%` on `miss40`), cluster diagnostics (`effective_clusters` $G_{\text{eff}}$ skip when $< 4$), domain `max_duplicate_overlap_rate = 0.002` on quantized `uci_bike_sharing`, and `1,000`-trial Monte Carlo + `100`-trial competitor statistical comparison with 95% Wilson CIs.
- Real-world 10k+ grouped and temporal benchmark fixtures (`benchmarks/datasets/uci_diabetes_hospitals.toml`: `15,000` contiguous US clinical encounters with real `patient_nbr` entity groups, missingness, high-cardinality ICD codes, and `10.9%` readmission imbalance; `benchmarks/datasets/uci_bike_sharing.toml`: `17,379` real hourly D.C. observations with UTC timestamps) without manufacturing synthetic entity or timestamp metadata, plus head-to-head external competitor benchmark (`benchmarks/compare_external.py`, [external comparison report](docs/benchmarks/external-comparison.md)) against Evidently `0.7.23` and Deepchecks `0.19.1`.
- Debiased calibration diagnostics (`debiased_rms_ce`, `expected_null_ece_noise`, `finite_sample_reliable`) in `compute_calibration_metrics()` and holdout noise-floor `SKIPPED`/`INCONCLUSIVE` protection in `evaluate_calibration_gate()`.
- Expanded `scripts/validate_statistics.py` to 1,000 Monte Carlo trials per scenario with 95% Wilson score CIs and full before/after validation in [statistical validation report](docs/explanation/statistical-validation.md).
- Ruff formatting standardization (`[tool.ruff.format]` + `ruff format --check .` in CI, `Makefile`, and local gate scripts), Hypothesis property-based tests (`tests/test_property_based.py`), Monte Carlo statistical validation suite (`scripts/validate_statistics.py`, [statistical validation report](docs/explanation/statistical-validation.md)), executable documentation snippet checks (`tests/test_documentation.py`), cross-platform CI matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`), and benchmark reproducibility snapshots (`benchmarks/run.py` + verified zero-drift rerun from `b4c550e` to `625ff51`).
- MkDocs Material documentation site (`mkdocs.yml`) with `mkdocstrings[python]` automatic public SDK API generation (`docs/reference/python-api.md`), Diátaxis guides (`getting-started/`, `tutorials/`, `how-to/`, `reference/`, `explanation/`, `developer/`), `docs` optional extra in `pyproject.toml`, strict docs validation in CI, and curated intermediate/advanced SDK examples (`examples/temporal_evaluation_walkthrough.py`, `examples/drift_and_bundle_workflow.py`).
- Replaced generic `utils/` namespace (`46` modules) with a domain-structured `workbench/` application package (`config`, `ml`, `security`, `data`, `pdf`, `ui`; see [ADR-010](docs/decisions/0010-workbench-application-layer.md)), enforced via acyclic layer rules and legacy-`utils` import bans in `tests/test_architecture_boundaries.py`.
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
- Fixed temporal overlapping-window HAC confidence interval under-coverage (`0.7990` -> `0.9520` under trending AR(1) $\rho=0.9$) in `caliper.evaluation.optimism._paired_ci()` by enforcing lag-wise moving-average overlap lower bounds and finite-sample correlated sample-variance bias correction.
- Controlled worst-slice multiple-comparison bias (`0.244` -> `0.008` at $K=20, N=200$), small-cluster group-bootstrap under-coverage (`0.097` -> `0.003` at $G=18$), and small-positive imbalanced slice false alarms (`0.142` -> `0.006` at $5\%$ prevalence) in `caliper.evaluation.slices.evaluate_slices()` via Westfall-Young max-T simultaneous intervals, finite-cluster $t$-scaling, and class/cluster support guards.
- Fixed unadjusted missingness-shift (`0.424` -> `0.098`) and sparse Zipf categorical TVD/unseen noise false alarms (`0.729` -> `0.199`) in `caliper.drift.runner.run_drift()` via BH-FDR two-proportion $z$-tests, Pearson $\chi^2$ homogeneity BH-FDR, and exact binomial excess tests (while keeping zero-tolerance unseen mode strict), plus a reporting bug in `scripts/validate_statistics.py`.
- Hardened `src/caliper/bundle/signing.py::verify_manifest_signature()` to reject missing/mutated `schema_version`, unexpected keys, and non-canonical whitespace bytes in `manifest.sig` (discovered via Hypothesis property testing).
- Hardened `src/caliper/release.py` and `bundle/verify.py` against duplicate `check_id` last-write-wins overrides across evidence JSON files, reserved bundle-verification check spoofing (`artifact_signature`, `manifest_hashes`, etc.), malformed check records, and duplicate file paths in `manifest.json["files"]`.
- Fixed crashes in `caliper.drift.runner._run_domain_classifier_drift` on non-finite (`±inf`) numeric values and mixed-type categorical columns, and fixed `check_temporal_leakage()` duplicate-index row alignment in `prediction_time_col` validation.
- Anchored `.gitignore` rules (`/Datasets/`, `/Reports/`, `/Models/`) so `benchmarks/datasets/*.toml` are no longer ignored on case-insensitive filesystems, and tracked all four dataset specs.
- Eliminated the verify-to-load TOCTOU race in `src/caliper/bundle/loader.py` and `verify.py` via single-read atomic `read_verified_artifact_bytes()`.
- Fixed `caliper.fingerprint.get_caliper_version()` so source checkouts resolve version directly from `pyproject.toml` without being shadowed by stale local `.egg-info`.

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
