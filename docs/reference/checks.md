# Caliper Checks Catalog & Failure Modes

Every Caliper check returns a canonical `CheckResult` (`caliper.results.CheckResult`) with `status` in `{PASS, WARN, FAIL, SKIPPED, NOT_APPLICABLE, ERROR}`, `sufficient_evidence`, and structured `evidence` + `details` metadata.

## Actionable Feedback & Distinction of Signals

Failed and warned checks report five structured facts in JSON `details` and CLI output:

1. **What failed:** `check_id`, `status`, and concise diagnosis in `message`.
2. **Affected scope:** `affected_rows`, `affected_rate`, `sample_*_ids`, or `sample_violating_row_indices` (without printing raw feature rows).
3. **Observed value:** `metric` (and boundaries such as `train_min`, `train_max`, `test_min`, `embargo_cutoff`).
4. **Policy threshold:** `threshold`.
5. **Next step:** `recommended_action` in `details` (`Investigate: ...` in CLI text output).

Caliper separates four distinct release signals:

- **Schema/data corruption** (`schema_alignment` missing columns or dtype shifts): blocks when `critical_features` or `fail_on_drift = true`.
- **Statistical/practical distribution shift** (`feature_drift`, `unseen_categories`): emits `WARN` by default so shifts trigger investigation rather than blind rejection.
- **Measured model degradation** (`holdout_performance`, `baseline_lift`, `calibration`, `worst_slice`): requires ground-truth labels via `caliper evaluate`.
- **Insufficient evidence** (`SKIPPED`, `ERROR`, or `sufficient_evidence = false`): stays visibly unverified rather than passing, causing `caliper release check` to emit `INCONCLUSIVE` when required.

## Audit Checks (`caliper audit`)

| Check ID | What It Checks | Sufficiency / Limits | When This Can Mislead / False Positives |
|---|---|---|---|
| `exact_duplicate_overlap` | Chunked 16-byte `BLAKE2b` canonical feature hash overlap across train & test (excludes `target_col`, `id_col`). | Exact matches after bool/int/float canonicalization; does **not** detect noisy near-duplicates (`F7`). | Repeated valid records in naturally discretized domains (e.g. identical coarse survey answers); adjust `max_duplicate_overlap_rate` if repeats are expected. |
| `conflicting_labels` | Identical canonical feature rows carrying conflicting target values (`train_internal_conflict_rows` + `cross_split_conflict_rows`). | `WARN` by default; `FAIL` only when `max_conflicting_label_rows` is explicitly exceeded. | Legitimate stochastic measurements where identical covariates map to multiple outcomes. |
| `group_leakage` | Entity intersection across train/test and across `--folds`. | `SKIPPED` if `--group-col` absent or zero non-null values; `WARN` if nulls exceed `max_null_rate`. | Does not detect opaque bijective key renames (`F8`) or whitespace/case-mangled entity IDs (`F9`). |
| `temporal_leakage` | Chronological overlap, boundary ties (`allow_boundary_ties`), `min_time_gap`, prediction/label windows. | `SKIPPED` if `--time-col` absent or all null; rejects boolean or non-finite times. | Static snapshots using arbitrary insertion timestamps rather than true event causality. |
| `feature_contract` | Presence of forbidden/excluded post-outcome columns. | `NOT_APPLICABLE` when no forbidden columns are declared. | Only enforces columns explicitly listed in `caliper.toml` or `--exclude-cols`. |
| `target_proxy` | Univariate AUC / $R^2$ / MI & missingness-indicator association on train data only. | `SKIPPED` if no target, $< 20$ rows, or $< 2$ target classes/values. `WARN` by default. | Legitimately highly predictive leading features directly measuring signal. |
| `schema_novelty` | Missing/extra columns, dtype changes, missingness shifts $\ge 10\%$, unseen non-ID categories. | Excludes `group_col`, `id_col`, `time_col`, `folds_col` from unseen-category warnings. | Legitimate emergence of valid new product tiers or cohorts during rollout. |

## Evaluation Checks (`caliper evaluate` & `caliper compare-splits`)

| Check ID | What It Checks | Sufficiency / Limits | When This Can Mislead |
|---|---|---|---|
| `holdout_performance` | Frozen holdout metric vs policy bounds (`min_holdout_f1`, `max_holdout_rmse`, etc.). | Explicit policy metric only; never silently switches with imbalance. | Small holdouts produce wide variance; pair with `compare-splits`. |
| `baseline_lift` | Candidate holdout score minus `DummyClassifier`/`DummyRegressor`. | Fails when model fails to beat dummy baseline. | Severe class imbalance on `accuracy` alone (configure `f1_macro` or `roc_auc`). |
| `calibration` | Cross-fitted `sigmoid`/`isotonic` Brier, log loss, `uniform`/`quantile` ECE, `adaptive_ece`, & reliability bins. | `NOT_APPLICABLE` for regression, multiclass, or no-`predict_proba`; `SKIPPED` if positives per fold < `min_calibration_positives`, holdout has `< 5` positives or `< 5` negatives, or the calibrated-null noise floor is not exceeded (`expected_null_ece_noise >= policy.max_ece` or `calibration_null_pvalue >= 0.05` when ECE > `max_ece`). | Uniform bins on skewed probabilities leave sparse upper bins; configure `calibration_binning = "quantile"` or inspect `adaptive_ece`. |
| `worst_slice` | Bounded depth $\le 2$ subgroup/residual performance gaps (`slice_metric` configurable) with row or group-clustered bootstrap 95% CIs. | `SKIPPED` if no slice meets `min_slice_rows`/`min_slice_fraction`; fails only when CI excludes `0`. | Default `accuracy` can mask minority-class failures under class imbalance; set `slice_metric = "recall"`, `"f1"`, or `"balanced_accuracy"`. |
| `optimism_gap` | Equal-pool paired random split vs group/chronological split gap + Student-$t$ / overlap-adjusted HAC CI. | Requires >= 2 valid two-class paired repeats (`SKIPPED`, exit `1` otherwise). | Grouped datasets with very few distinct groups or strongly overlapping windows yield wider intervals. |

## Drift & Release Bundle Checks (`caliper drift`, `caliper verify`, `caliper release check`)

- **`feature_drift`, `unseen_categories`, `schema_alignment`, `multivariate_drift`:** `WARN` by default unless `fail_on_drift = true` or a column in `critical_features` drifts. Without ground-truth labels, drift reports explicitly warn that model accuracy impact is unknown. Zero reference IQR reports `wasserstein_normalized` as `undefined`.
- **`bundle_bounds`, `manifest_integrity`, `artifact_signature`, `manifest_hashes`:** Run strictly before `joblib.load()` on RFC 8785 canonical `manifest.json` (`schema_version = "1.1"`, legacy `"1.0"` accepted on verify). Rejects unsigned, tampered, untrusted, revoked, duplicate-key keyring, or expired bundles with exit code `4`.
