# Policy Configuration Reference (`caliper.toml`)

Caliper validates every section (`[audit]`, `[features]`, `[evaluation]`, `[drift]`, `[release]`) and key in `caliper.toml` strictly via dataclasses in `caliper.policy`. Unknown sections, unknown keys, booleans supplied for numeric fields, `NaN`/`Infinity`, or out-of-range thresholds abort immediately with exit code `2`.

By default, Caliper auto-discovers `./caliper.toml` in the current working directory unless `--policy PATH` or an explicit `policy=` argument is supplied.

## Complete Annotated Template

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
positive_class = 1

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

For a minimal working example enforced in CI, see `examples/ci_release_gate/caliper.toml`.

## Section Key Reference

### `[audit]` & `[features]` (`AuditPolicy`)

| Key | Type | Default | Constraint & Behavior |
|---|---|---|---|
| `max_duplicate_overlap_rate` | `float` | `0.0` | In `[0.0, 1.0]`. Fraction of test rows allowed to match canonical training feature hashes. |
| `max_conflicting_label_rows` | `int \| null` | `null` | `>= 0`. Emits `WARN` when `null`; `FAIL` when conflicting feature rows exceed integer bound. |
| `max_shared_groups` | `int` | `0` | `>= 0`. Maximum combined leaked entities in `group_col` (holdout-shared union cross-fold). |
| `max_future_leak_rows` | `int` | `0` | `>= 0`. Maximum training timestamps violating temporal ordering / `min_time_gap`. |
| `min_time_gap` | `str \| float \| int \| null` | `null` | Non-negative duration (`"7d"`, `"24h"`, `"30m"`, `"60s"`) or numeric gap required between train max and test min. |
| `promote_warnings` | `list[str]` | `[]` | Check IDs (`"target_proxy"`, `"schema_novelty"`, etc.) promoted from `WARN` to `FAIL`. |
| `max_null_rate` | `float` | `0.50` | In `[0.0, 1.0]`. Null fraction above which group/time checks report low-evidence `WARN`. |
| `allow_boundary_ties` | `bool` | `false` | If `false`, training timestamps equal to `test_min` fail temporal ordering. |
| `forbidden_columns` | `list[str]` | `[]` | Post-outcome columns forbidden under `[features]` (mapped to `AuditPolicy.forbidden_columns`). |
| `exclude_cols` | `list[str]` | `[]` | Additional columns excluded from audit, evaluation, and drift feature matrices. |

### `[evaluation]` (`EvaluationPolicy`)

| Key | Type | Default | Constraint & Behavior |
|---|---|---|---|
| `metric` | `str \| null` | `null` | Allowed: `accuracy`, `f1`, `f1_macro`, `roc_auc`, `pr_auc`, `mcc`, `rmse`, `mae`, `r2`. |
| `min_holdout_f1` | `float \| null` | `null` | In `[0.0, 1.0]`. Legacy alias for minimum holdout F1. |
| `min_holdout_metric` | `float \| null` | `null` | Finite float lower bound on maximization `metric`. |
| `max_holdout_rmse` | `float \| null` | `null` | Non-negative finite float upper bound for regression RMSE. |
| `max_holdout_mae` | `float \| null` | `null` | Non-negative finite float upper bound for regression MAE. |
| `min_holdout_r2` | `float \| null` | `null` | Finite float `<= 1.0` lower bound for regression $R^2$. |
| `max_ece` | `float` | `0.08` | In `[0.0, 1.0]`. Maximum holdout ECE after cross-fitted calibration. |
| `calibration_method` | `str` | `"sigmoid"` | One of `"sigmoid"`, `"isotonic"`, `"none"`. |
| `calibration_binning` | `str` | `"uniform"` | Primary reliability binning (`"uniform"` or equal-mass `"quantile"`). |
| `calibration_bins` | `int` | `10` | `>= 2`. Number of probability bins for ECE/MCE. |
| `min_calibration_positives` | `int` | `50` | `>= 1`. Minimum positives per training fold before emitting `SKIPPED`. |
| `max_worst_slice_gap` | `float` | `0.15` | `>= 0.0`. Maximum tolerated slice performance deficit (fails only when 95% CI excludes `0`). |
| `min_slice_rows` | `int` | `50` | `>= 5`. Minimum holdout slice row support. |
| `min_slice_fraction` | `float` | `0.01` | In `(0.0, 1.0]`. Minimum fraction of holdout rows required per slice. |
| `max_slices` | `int` | `20` | `>= 1`. Cap on candidate depth <= 2 slices evaluated. |
| `slice_cols` | `list[str]` | `[]` | Priority cohort columns inspected first during slicing. |
| `slice_metric` | `str \| null` | `null` | Allowed classification metrics: `accuracy`, `f1`, `f1_macro`, `recall`, `precision`, `balanced_accuracy`. |
| `slice_bootstrap_samples` | `int` | `200` | `>= 20`. Bootstrap iterations (cluster-resampled when groups supplied). |
| `min_lift_over_baseline` | `float` | `0.0` | Required improvement over `DummyClassifier` / `DummyRegressor`. |
| `threshold_metric` | `str` | `"f1"` | One of `"f1"`, `"f1_macro"`, `"mcc"`, `"youden"`. Tuned strictly on OOF probabilities. |
| `positive_class` | `str \| int \| null` | `null` | Explicit positive class label for binary classification. |

### `[drift]` (`DriftPolicy`)

| Key | Type | Default | Constraint & Behavior |
|---|---|---|---|
| `max_unseen_category_rate` | `float` | `0.02` | In `[0.0, 1.0]`. Unseen category fraction triggering drift flags. |
| `max_tvd` | `float` | `0.20` | In `[0.0, 1.0]`. Total Variation Distance cutoff for categorical columns. |
| `max_wasserstein_iqr` | `float` | `0.50` | `>= 0.0`. Reference-IQR-normalized Wasserstein-1 distance cutoff. |
| `max_missingness_shift` | `float` | `0.10` | In `[0.0, 1.0]`. Absolute null-rate shift threshold. |
| `fdr_alpha` | `float` | `0.05` | In `(0.0, 1.0]`. Joint Benjamini-Hochberg adjusted $q$-value threshold across KS, TVD, missingness, and unseen-category tests. |
| `min_samples_for_significance` | `int` | `30` | `>= 10`. Minimum non-null observations per split for significance testing. |
| `fail_on_drift` | `bool` | `false` | Promote statistical/categorical drift warnings to `FAIL`. |
| `critical_features` | `list[str]` | `[]` | Specific features whose shift fails the drift gate immediately. |
| `max_sample_rows` | `int` | `50000` | `>= 50`. Deterministic sampling cap per dataset. |

### `[release]` (`ReleasePolicy`)

| Key | Type | Default | Constraint & Behavior |
|---|---|---|---|
| `required_checks` | `list[str]` | `["group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"]` | Checks that must be present and neither `SKIPPED` nor `ERROR`. |
| `require_signature` | `bool` | `true` | Require valid Ed25519 `manifest.sig` verified against keyring. |
| `fail_on_warning` | `bool` | `false` | Treat any `WARN` check inside bundle evidence as `REJECTED`. |
| `inconclusive_exit_code` | `int` | `1` | Exit code emitted for `INCONCLUSIVE` (`0`, `1`, or `4`). |
