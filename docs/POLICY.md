# Policy Configuration Reference (`caliper.toml`)

Caliper validates every section and key in `caliper.toml`. Unknown sections, unknown keys, booleans where numbers are expected, `NaN`/`Infinity`, or out-of-range values fail immediately with exit code `2`.

```toml
[audit]
max_duplicate_overlap_rate = 0.0
max_conflicting_label_rows = 0
max_shared_groups = 0
max_future_leak_rows = 0
min_time_gap = "7d"
promote_warnings = ["target_proxy"]
max_null_rate = 0.50
allow_boundary_ties = false

[features]
forbidden_columns = ["post_outcome_score"]
exclude_cols = []

[evaluation]
metric = "f1_macro"
min_holdout_f1 = 0.70
max_ece = 0.08
calibration_method = "sigmoid"
calibration_binning = "uniform"
calibration_bins = 10
min_calibration_positives = 50
max_worst_slice_gap = 0.15
min_slice_rows = 50
min_slice_fraction = 0.01
max_slices = 20
slice_cols = ["region"]
slice_metric = "balanced_accuracy"
slice_bootstrap_samples = 200
min_lift_over_baseline = 0.0
threshold_metric = "f1"

[drift]
max_unseen_category_rate = 0.02
max_tvd = 0.20
max_wasserstein_iqr = 0.50
max_missingness_shift = 0.10
fdr_alpha = 0.05
min_samples_for_significance = 30
fail_on_drift = false
critical_features = []
max_sample_rows = 50000

[release]
required_checks = ["group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"]
require_signature = true
fail_on_warning = false
inconclusive_exit_code = 1
```

## Key Summary

| Section | Key | Default | Description |
|---|---|---|---|
| `[audit]` | `max_duplicate_overlap_rate` | `0.0` | Maximum allowed test fraction matching training feature hashes (`[0.0, 1.0]`). |
| `[audit]` | `max_conflicting_label_rows` | `null` | `WARN` when `null`; `FAIL` when conflicting feature rows exceed integer threshold. |
| `[audit]` | `max_shared_groups` | `0` | Maximum allowed shared entities in `--group-col` across splits or `--folds`. |
| `[audit]` | `max_future_leak_rows` | `0` | Maximum allowed training timestamps past test cutoff (`--time-col`). |
| `[audit]` | `min_time_gap` | `null` | Minimum duration (`"7d"`) or numeric gap required between train max and test min. |
| `[audit]` | `promote_warnings` | `[]` | Check IDs (`"target_proxy"`, `"schema_novelty"`, etc.) promoted from `WARN` to `FAIL`. |
| `[audit]` | `max_null_rate` | `0.50` | Null fraction above which group/time checks emit low-evidence `WARN`. |
| `[audit]` | `allow_boundary_ties` | `false` | If `false`, timestamps equal to `test_min` fail temporal ordering. |
| `[features]` | `forbidden_columns` / `exclude_cols` | `[]` | Post-outcome columns forbidden from active feature matrices. |
| `[evaluation]` | `metric` | `null` | Explicit metric (`f1`, `f1_macro`, `accuracy`, `roc_auc`, `pr_auc`, `mcc`, `rmse`, `mae`, `r2`). Defaults to `f1_macro` / `rmse`. |
| `[evaluation]` | `min_holdout_f1` / `min_holdout_metric` | `null` | Minimum required holdout classification performance when configured. |
| `[evaluation]` | `max_holdout_rmse` / `max_holdout_mae` / `min_holdout_r2` | `null` | Optional regression holdout limits. |
| `[evaluation]` | `max_ece` | `0.08` | Maximum holdout Expected Calibration Error after cross-fitted calibration. |
| `[evaluation]` | `calibration_method` | `"sigmoid"` | Calibration strategy (`"sigmoid"`, `"isotonic"`, `"none"`). |
| `[evaluation]` | `calibration_binning` | `"uniform"` | Primary reliability binning (`"uniform"` or equal-mass `"quantile"`). |
| `[evaluation]` | `calibration_bins` | `10` | Probability bin count for ECE/MCE/reliability bins. |
| `[evaluation]` | `min_calibration_positives` | `50` | Minimum positives per training fold required before calibration emits `SKIPPED`. |
| `[evaluation]` | `max_worst_slice_gap` | `0.15` | Maximum tolerated slice performance deficit (only fails when 95% CI excludes `0`). |
| `[evaluation]` | `min_slice_rows` / `min_slice_fraction` | `50` / `0.01` | Minimum holdout slice support (`max(rows, ceil(fraction * N))`). |
| `[evaluation]` | `max_slices` / `slice_cols` / `slice_metric` / `slice_bootstrap_samples` | `20` / `[]` / `null` / `200` | Bounded slice budget, priority cohort columns, classification metric (`accuracy`, `f1`, `f1_macro`, `recall`, `precision`, `balanced_accuracy`), and bootstrap resamples. |
| `[evaluation]` | `min_lift_over_baseline` | `0.0` | Minimum lift required over `DummyClassifier` / `DummyRegressor`. |
| `[evaluation]` | `threshold_metric` / `positive_class` | `"f1"` / `null` | Objective tuned strictly on OOF probabilities and optional positive class token. |
| `[drift]` | `max_unseen_category_rate` | `0.02` | Maximum non-null current fraction of unseen categories before warning/failing. |
| `[drift]` | `max_tvd` | `0.20` | Categorical Total Variation Distance threshold. |
| `[drift]` | `max_wasserstein_iqr` | `0.50` | Reference-IQR-normalized Wasserstein-1 threshold. |
| `[drift]` | `max_missingness_shift` | `0.10` | Absolute null-rate shift threshold. |
| `[drift]` | `fdr_alpha` | `0.05` | Benjamini-Hochberg adjusted $q$-value threshold for KS tests. |
| `[drift]` | `min_samples_for_significance` | `30` | Minimum non-null observations per split for significance testing. |
| `[drift]` | `fail_on_drift` / `critical_features` | `false` / `[]` | Promote drift findings to `FAIL` globally or for critical columns. |
| `[drift]` | `max_sample_rows` | `50000` | Deterministic analysis sampling cap per dataset. |
| `[release]` | `required_checks` | `["group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"]` | Checks that must not be missing, `SKIPPED`, or `ERROR` to approve release. |
| `[release]` | `require_signature` | `true` | Require Ed25519 `manifest.sig` verified against a keyring. |
| `[release]` | `fail_on_warning` | `false` | Treat any `WARN` check in the bundle as `REJECTED`. |
| `[release]` | `inconclusive_exit_code` | `1` | Exit code emitted when release decision is `INCONCLUSIVE` (`0`, `1`, or `4`). |
