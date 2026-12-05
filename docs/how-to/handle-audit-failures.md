# How to Handle Audit Failures and Inconclusive Decisions

Every failure in `caliper audit`, `evaluate`, or `release check` reports structured remediation metadata instead of opaque booleans.

## 1. Inspect diagnostic fields in JSON output

Run any command with `--json` and inspect `checks[].details`:

- `affected_rows` / `affected_rate`: exact failing count and share of rows.
- `sample_shared_groups` / `sample_violating_row_indices`: non-sensitive IDs/indices pinpointing offending records.
- `train_max`, `test_min`, `embargo_cutoff`: temporal boundaries for lookahead errors.
- `recommended_action`: specific remediation instruction.

## 2. Distinguish `REJECTED` vs. `INCONCLUSIVE`

| Decision | Cause | Remediation |
|---|---|---|
| `REJECTED` | Hard check returned `FAIL` (or `WARN` promoted under policy), OR cryptographic `verify` failed (`exit 4`). | Fix the underlying data split, re-retrain without post-outcome columns, or re-sign bundle with trusted keyring. |
| `INCONCLUSIVE` | A required check in `[release].required_checks` was missing, `SKIPPED`, or `ERROR` (`sufficient_evidence = false`), OR `< 2` paired repeats completed in `compare-splits`. | Supply the missing column (`--group-col`, `--time-col`), increase positive counts (`min_calibration_positives`), or remove inapplicable checks from `required_checks`. |

## 3. Justified threshold adjustments (domain repeats)

If identical covariate vectors legitimately recur across splits in discretized surveys or low-dimensional discrete tables:

```toml
[audit]
max_duplicate_overlap_rate = 0.02
max_conflicting_label_rows = 10
```

Never weaken `[audit].max_shared_groups = 0` or `[audit].max_future_leak_rows = 0` unless an explicit entity-splitting protocol requires bounded overlap.
