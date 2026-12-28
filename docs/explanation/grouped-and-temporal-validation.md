# Grouped and Temporal Validation

Standard independent and identically distributed (`iid`) random row splits silently break whenever rows share underlying generative dependencies.

## 1. Entity grouping (`group_col` / `folds_col`)

When a dataset contains repeated observations per entity (multiple clinical recordings per patient, multiple transactions per account, or telemetry windows per device), a random split places observations from the **same** entity in both training and evaluation sets. Models then exploit entity-level idiosyncrasies rather than transferable signal.

- **Detection:** `check_group_leakage()` canonicalizes identifiers across numeric and string dtypes (`"101"`, `101`, `101.0`) and fails whenever entities intersect across splits or across precomputed CV folds (`--folds`).
- **Remediation:** Use `caliper.group_holdout_split()`, `group_kfold_split()`, or `stratified_group_kfold_split()` (and `caliper evaluate --strategy group`).

## 2. Chronological causality (`time_col`, `prediction_time_col`, `label_end_col`)

In forecasting, credit risk, churn, and fraud detection, production inference runs at timestamp $t_{\text{pred}}$ on history before outcomes settle at $t_{\text{label\_end}}$. Naive random splitting leaks future regime behavior and delayed labels backward into training folds.

- **Ordering:** `check_temporal_leakage()` rejects boolean or non-finite timestamps, normalizes mixed timezones to UTC, and enforces $\max(t_{\text{train}}) < \min(t_{\text{test}})$ (disallowing boundary ties unless `allow_boundary_ties = true`).
- **Embargoes & delayed labels:** Setting `min_time_gap` (e.g. `"7d"`, configured in `caliper.toml` or the Python SDK) and `label_end_col` requires training observations and settled label windows to finish before the earliest test cutoff minus the embargo margin.
- **Cross-validation:** `TimeSeriesSplit` in `caliper.splitting.collect_oof_predictions()` excludes initial unvalidated prefix blocks from `oof_indices` instead of fabricating probabilities.

!!! tip "Configuring split boundaries"
    See [How to Choose Group and Temporal Split Strategies](../how-to/group-and-temporal-splits.md) for CLI and `caliper.toml` examples.

**See also:** [Statistical & ML Methodology](../METHODOLOGY.md) · [Optimism & Confidence Intervals](optimism-and-confidence-intervals.md) · [Checks Catalog](../reference/checks.md)
