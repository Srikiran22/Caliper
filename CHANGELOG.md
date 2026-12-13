# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Hardened `release_check()` policy verification and verify-to-parse byte capture, temporal audit coverage, target-proxy threshold reporting, and small-sample window edge cases.
- Fixed string-timestamp sorting (`evaluate`, `compare-splits`, `time_holdout_split`, Workbench), added SDK-wide encoded-cell RAM budgets, unified binary threshold/probability/calibration validation, preserved missingness separately from literal `"nan"` in categorical encoding, and converted standalone inference export into a streaming, parity-tested template with explicit datetime parsing and strict `positive_class` resolution.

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
