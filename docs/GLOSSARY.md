# Domain Glossary

Canonical terms used across Caliper audits, drift reports, and release gates.

* **`CheckStatus`**: `PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, or `ERROR`. `SKIPPED` indicates missing columns or insufficient sample size (not a pass).
* **`CheckResult`**: Per-check record pairing `CheckStatus` with `sufficient_evidence`, numeric `metric` and `threshold`, and remediation `details`.
* **Release Decision**:
  * `APPROVED`: all enforced checks passed (or only emitted non-blocking warnings) with sufficient evidence.
  * `REJECTED`: an enforced check failed, a warning was promoted via policy, or bundle signature/hash verification failed.
  * `INCONCLUSIVE`: verification could not complete or a required check hit `SKIPPED`/`ERROR`.
* **Entity Group Boundary (`group_col`)**: Highest-level identifier (patient, customer, account, household, device) that must not repeat across train/test splits.
* **Temporal Boundary (`time_col`, `prediction_time_col`, `label_end_col`)**: Chronological ordering ensuring training observations, predictions, and delayed label windows complete before any test evaluation window starts.
* **Optimism Gap**: Paired difference between naive random-split performance and deployment-matched grouped/chronological performance (`naive - safe`).
* **IID Negative Control vs. Clean Grouped Control**: IID controls test null statistical false-positive drift (`N1`); disjoint grouped/chronological controls test hard audit false failures separately from natural cohort variance (`N2`).
* **Release Bundle vs. Local Model Artifact**: Release bundles pair `model.joblib`, evidence JSONs, RFC 8785 manifest, and detached `Ed25519` signature verified against a pinned keyring; local workbench saves (`Models/`) pair `.joblib` with an `HMAC-SHA256` `.joblib.sig` sidecar (`ModelArtifactBundle`) for single-host integrity.
* **Policy**: Threshold rules loaded from `caliper.toml` (`[audit]`, `[features]`, `[evaluation]`, `[drift]`, `[release]`), distinct from ingestion caps (`ResourcePolicy`).
* **Drift Profile**: JSON reference baseline summary used to check production drift without re-reading raw training rows.
* **Cross-Fitting**: Out-of-fold validation fitting preprocessing, probability calibration, and binary thresholds inside training folds before scoring holdouts.
* **Slice Evaluation**: Bounded subgroup audit (depth $\le 2$) comparing subgroup vs. overall holdout error with Westfall-Young max-T FWER control and row/cluster bootstrap intervals.
* **Fingerprint**: Canonical `BLAKE2b` per-row hash (duplicate detection), SHA-256 dataset/schema digest (provenance), or UI session cache key.
