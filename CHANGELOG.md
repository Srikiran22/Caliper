# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security
- Removed implicit local file copying from untrusted `evaluation.json` `policy.path` in `caliper.bundle.package_bundle()` (requires explicit `policy_path`).
- Hardened `load_keyring()` to reject duplicate `key_id` entries (preventing silent un-revocation) and required non-empty matching `manifest.signing.key_id` whenever `manifest.sig` is present.
- Strictly validated `sufficient_evidence`, `check_version`, `metric`, and `threshold` types in `release_check()` so malformed string values cannot bypass `INCONCLUSIVE` gates.
- Moved `workflow_dispatch` inputs into step `env:` in `.github/workflows/docs.yml`, excluded local signing keys/caches in `.dockerignore`, and tightened TestPyPI verification and prerelease gating in `.github/workflows/release.yml`.

### Fixed
- Fixed pandas 3.x mixed-timezone parsing in `check_temporal_leakage()`, `datetime64` conversion in multivariate drift, pre-1677 timestamp handling in `parse_temporal_sort_key()`, and 1-row `time_holdout_split()` bounds.
- Preserved `time_col` lookahead failure detection when optional auxiliary temporal columns (`prediction_time_col`, `label_end_col`) are all-null, while returning `SKIPPED` when no lookahead violation occurs.
- Fixed chunk-boundary JSON number splitting in `caliper.io.json_stream`, `UnicodeDecodeError` propagation in header width inspection, negative `max_rows` validation, and empty-list JSON ambiguity handling.
- Fixed `CategoricalDtype` `fillna("Unknown")`, `±inf` handling in scaling/power/outlier helpers, small-sample/singleton-class crashes in `compute_mutual_information()`, and missing optional `[data]`/`[report]` guards in Workbench pages.
- Replaced deprecated Streamlit `use_container_width=True` calls with `width="stretch"` and removed `pypdf` from `test_batch_report_privacy_propagation` in favor of stdlib `zlib` + `base64.a85decode`.
- Fixed Python 3.11 `mypy` stream typing across `caliper.io` and `workbench.data.markup`, and removed unsupported `semver-major-days` under `github-actions` in `.github/dependabot.yml`.
- Fixed string-timestamp sorting (`evaluate`, `compare-splits`, `time_holdout_split`, Workbench), added SDK-wide encoded-cell RAM budgets, unified binary threshold/probability/calibration validation, preserved missingness separately from literal `"nan"` in categorical encoding, and converted standalone inference export into a streaming, parity-tested template.

### Changed
- Renamed `conflicting_labels` detail key `train_internal_conflict_keys` to `train_internal_conflict_rows` to match its row-count semantics.
- Updated CLI human output to print `INCONCLUSIVE` distinctly from `FAIL` (preserving `PASS` / `FAIL`).
- Aligned documentation across `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/`, and `examples/` with `v3.0.0` behavior, CLI flags, bundle contents, and CI jobs.

## [3.0.0] - 2026-12-06

### Added
- Standalone headless SDK and CLI (`src/caliper/`: `caliper audit`, `evaluate`, `compare-splits`, `drift`, `keygen`, `package`, `verify`, `release check`, `caliper-ui`), bounded `caliper.io` ingestion, `caliper.toml` policy validation, RFC 8785 + Ed25519 release bundles, and single-host HMAC-SHA256 signing for local workbench models.
- Calibrated-null binomial gate (`null_ece_p95`, `calibration_null_pvalue`, bias-centered `ece_ci_low`/`ece_ci_high`), debiased calibration diagnostics (`debiased_rms_ce`, `expected_null_ece_noise`), joint cross-family drift BH-FDR + Good-Turing finite-reference unseen allowance, cluster diagnostics (`effective_clusters`), and external competitor comparison ([external comparison report](docs/benchmarks/external-comparison.md), [statistical validation report](docs/explanation/statistical-validation.md)).
- Real-world 10k+ grouped/temporal benchmark fixtures (`uci_diabetes_hospitals`, `uci_bike_sharing`), frozen offline CSV fixtures, and end-to-end CI release-gate example ([`examples/ci_release_gate/`](examples/ci_release_gate/README.md)).
- Configurable `[evaluation].slice_metric` with class-imbalance warnings and group-aware cluster bootstrap (`bootstrap_unit="group"`), plus `[evaluation].calibration_binning` (`"uniform"` or `"quantile"`).
- Cross-platform canonical DataFrame/schema fingerprinting in `caliper.fingerprint` and MkDocs Material Diátaxis documentation site (`docs/`).

### Changed
- Consolidated `pyproject.toml` as the single dependency source of truth and converted `caliper` CLI/bundle/release/policy entry points to lazy loading without importing heavy ML dependencies.
- Updated `caliper compare-splits` (`strategy="time"`) to sample naive random splits from the identical `[0, end_pos)` prefix pool, compute Bartlett overlap-adjusted HAC Student-$t$ intervals (`overlap_hac_t`), and fail closed (`exit_code = 1`) on `INCONCLUSIVE` results.
- Enriched `CheckResult` payloads (`affected_rows`/`affected_rate`, temporal boundaries, `recommended_action`) and drift summaries (`ks_stat`, `ks_qvalue`, `wasserstein_normalized`, `iqr_reference`, `tvd`).
- Clarified SDK (`src/caliper`) vs. optional Workbench distribution boundaries, Ed25519 vs. local HMAC trust models, and `joblib`/pickle signing provenance caveats across security and architecture docs.
- Replaced legacy `utils/` namespace with domain-structured `workbench/` packages (`config`, `ml`, `security`, `data`, `pdf`, `ui`).

### Removed
- Removed legacy `utils/` compatibility shims and forwarding barrels after migrating callers to `caliper.*` and `workbench.*`.

### Fixed
- Fixed temporal overlapping-window HAC CI under-coverage (`overlap_hac_t`), worst-slice multiple-comparison bias via Westfall-Young max-T intervals, small-cluster group-bootstrap under-coverage, and unadjusted missingness/Zipf categorical drift false alarms.
- Hardened `verify_manifest_signature()` and `release_check()` against mutated schema versions, unexpected keys, duplicate `check_id` overrides, reserved bundle check spoofing, and verify-to-load TOCTOU races via atomic `read_verified_artifact_bytes()`.
- Fixed domain-classifier drift crashes on `±inf` and mixed-type categoricals, duplicate-index alignment in `check_temporal_leakage()`, and `get_caliper_version()` shadowing by stale `.egg-info`.

## [2.2.0] - 2026-11-25

### Changed
- Consolidated branch history onto `main`, added architecture decision records (`ADR-001` through `ADR-005`), fixed case-sensitive `pages/`/`workbench/` paths, set `requires-python = ">=3.11"`, and removed internal planning notes.

## [2.1.0] - 2026-11-16

### Changed
- Standardized lowercase `snake_case` layout, removed external LLM/OCR/AST-sandbox dependencies so all analytics run locally, and streamlined UI theming.

### Added
- Out-of-fold binary threshold evaluation (`0.05 <= tau <= 0.95`), standalone HMAC-verified CLI inference export, Tukey IQR / Z-score outlier diagnostics, multi-stage `Dockerfile`, and `scripts/verify_pipeline.py`.
