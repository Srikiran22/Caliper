# Domain Glossary

Canonical terms for Caliper validation, drift reporting, and release decisions.

## CheckStatus

One of six outcomes returned by any individual check: `PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, or `ERROR`. `SKIPPED` means required columns or sample counts were absent, so the check stayed unverified rather than passing.

## Release Decision

Final verdict produced by an audit or release check:

- `APPROVED`: all enforced checks passed (or emitted only non-blocking warnings) and every required check had sufficient evidence.
- `REJECTED`: at least one enforced check failed, a warning was promoted under policy, or bundle signature/hash verification failed.
- `INCONCLUSIVE`: verification could not complete or a required check had insufficient evidence (`SKIPPED` or `ERROR`).

## Entity Group Boundary (`group_col`)

The highest-level entity identifier that must remain unseen during production inference (for example a patient, customer, account, household, or device). Splitting rows randomly across entities inflates measured performance.

## Temporal Boundary (`time_col`, `prediction_time_col`, `label_end_col`)

The chronological ordering rule ensuring all training observations, prediction timestamps, and delayed label observation windows finish before any test evaluation window starts.

## Optimism Gap

Paired difference between naive random-split evaluation performance and deployment-matched grouped or chronological evaluation performance (`naive - safe`).

## IID Negative Control vs. Clean Grouped Control

Two separate false-alarm baselines in benchmarks:

- **IID Negative Control:** random partition from the same distribution, measuring statistical false-positive drift rates under a true null.
- **Clean Grouped/Chronological Control:** disjoint entity groups with separated time windows and no injected fault, measuring hard audit false-failure rates separately from real cohort variance.

## Release Bundle vs. Local Model Artifact

- **Release Bundle:** a portable directory carrying `model.joblib`, audit/evaluation/drift evidence JSONs, policy snapshot, canonical manifest, and detached `Ed25519` signature verified against a pinned public keyring.
- **Local Model Artifact:** a standalone `.joblib` file and `.joblib.sig` `HMAC-SHA256` sidecar generated on one machine for single-host integrity checking in the Streamlit workbench.
