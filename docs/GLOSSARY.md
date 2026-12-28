# Domain Glossary

Canonical terminology used across Caliper audits, evaluation reports, drift checks, and release gates. Terms are listed alphabetically.

**`CheckResult`**
: Per-check evidence record pairing a `CheckStatus` with `sufficient_evidence`, numeric `metric` and `threshold`, machine-readable `evidence`, and remediation `details` (including `recommended_action`).

**`CheckStatus`**
: Outcome enum with six values: `PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, and `ERROR`. `SKIPPED` denotes missing columns or insufficient evidence—never a silent pass.

**Clean Grouped Control (`N2`)**
: Benchmark negative control testing disjoint grouped and chronological splits to separate hard audit false-failure rates from natural cohort variance (contrast with **IID Negative Control**).

**Cross-Fitting**
: Out-of-fold validation fitting preprocessing, probability calibration, and binary thresholds strictly inside training folds before scoring untouched holdouts.

**Drift Profile**
: Compact JSON reference baseline summary (`caliper drift --save-profile`) used to monitor production drift without re-reading raw training rows.

**Entity Group Boundary (`group_col`)**
: Highest-level entity identifier (patient, customer, account, household, device) that must never repeat across train/test splits or CV folds.

**Expected Calibration Error (ECE)**
: Weighted average absolute gap between predicted binary probability and observed positive frequency across bins (`uniform_ece` uses equal-width intervals; `adaptive_ece` uses equal-mass quantile bins).

**Fingerprint**
: Canonical 16-byte `BLAKE2b` per-row hash (exact duplicate detection), SHA-256 dataset/schema digest (provenance), or UI session cache key.

**Good-Turing Unseen Mass**
: Finite-reference estimator ($f_1 / N_{\text{ref}}$, the singleton fraction) added to the null unseen-category allowance so rare valid tail categories do not trigger false drift alarms.

**IID Negative Control (`N1`)**
: Benchmark negative control drawing independent random splits from an unshifted distribution to verify null false-positive calibration for duplicate and drift checks.

**Optimism Gap**
: Paired difference between naive random-split performance and deployment-matched grouped or chronological performance (`naive - safe` for maximization metrics; `safe - naive` for error metrics such as RMSE/MAE).

**`overlap_hac_t`**
: Bartlett autocorrelation-adjusted HAC Student-$t$ confidence interval used by `caliper compare-splits` (`strategy="time"`) to account for serial dependence across overlapping sliding windows.

**Policy (`caliper.toml`)**
: Strictly validated threshold rules across `[audit]`, `[features]`, `[evaluation]`, `[drift]`, and `[release]`. Distinct from ingestion caps (`ResourcePolicy`).

**Release Bundle vs. Local Model Artifact**
: Release bundles combine `model.joblib`, evidence JSONs, `feature_schema.json`, `environment.json`, `model_card.json`, RFC 8785 `manifest.json`, and a detached `Ed25519` signature (`manifest.sig`) verified against a pinned keyring. Local Workbench saves (`Models/`) pair `.joblib` with a single-host `HMAC-SHA256` sidecar (`.joblib.sig`).

**Release Decision**
: Aggregate verdict emitted by `caliper release check`: `APPROVED` (all required checks passed with sufficient evidence), `REJECTED` (a check failed, a warning was promoted, or cryptographic verification failed), or `INCONCLUSIVE` (verification incomplete or a required check returned `SKIPPED`/`ERROR`).

**Slice Evaluation**
: Bounded subgroup audit (interaction depth $\le 2$) comparing worst-slice performance against overall holdout error using row or entity-cluster bootstrap intervals.

**Temporal Boundary (`time_col`, `prediction_time_col`, `label_end_col`)**
: Chronological ordering constraints ensuring training events, prediction timestamps, and delayed label windows finish before any test evaluation window starts.

**Westfall-Young max-T**
: Simultaneous Studentized resampling adjustment applied when evaluating $K > 1$ candidate slices to control family-wise error rate (FWER).
