# Multiple-Slice Evaluation

`caliper.evaluation.slices.evaluate_slices` audits subgroup fairness and localized model degradation across the untouched holdout split without exhaustive data dredging.

## 1. Bounded discovery & minimum support

To avoid overfitting noise across dozens of tiny sub-cohorts:
1. Prioritizes explicit columns declared in `[evaluation].slice_cols` / `--slice-cols`, followed by remaining categorical features and numeric quartile buckets up to interaction depth $\le 2$.
2. Filters candidate slices strictly to rows $\ge \max(\text{min\_slice\_rows}, \lceil \text{min\_slice\_fraction} \cdot N_{\text{holdout}} \rceil)$ (defaults `50` and `1%`), and caps candidate evaluations at `max_slices` (default `20`).
3. Enforces minimum positive/minority-class denominator support for imbalanced classification slice metrics (`recall`, `f1`, `balanced_accuracy`, `f1_macro`) and at least `4` distinct clusters per slice when holdout `groups` are provided (`skipped_insufficient_support`), emitting `CheckStatus.SKIPPED` (`sufficient_evidence = false`) when no slice qualifies.

## 2. Metric choices under class imbalance

- For classification, `slice_metric` supports `accuracy`, `f1`, `f1_macro`, `recall`, `precision`, and `balanced_accuracy`. If left unset (`None`), it defaults to `accuracy`—and emits an explicit warning note whenever minority prevalence on the holdout set falls below `20%`, because `accuracy` masks total minority-class failure.
- For regression, slice degradation measures relative MAE inflation vs. overall holdout MAE.

## 3. Simultaneous Max-T inference & cluster resampling (`bootstrap_unit="group"`)

`worst_slice` fails (`status = FAIL`) **only** when both:
1. The worst-slice deficit exceeds `max_worst_slice_gap`, **and**
2. A seeded bootstrap confidence interval (`slice_bootstrap_samples = 200`) strictly excludes zero ($\text{CI}_{\text{low}} > 0$).

- **Multiple-comparison control (`fwer_adjusted = True` when $K > 1$):** Evaluating $K > 1$ candidate slices simultaneously uses a centered Studentized **Westfall-Young max-T** critical value computed across the shared bootstrap resamples (`simultaneous_critical_z`, leaving $K = 1$ unchanged and still reporting raw `marginal_ci_low` / `marginal_ci_high`).
- **Cluster resampling & finite-cluster adjustment:** When `strategy="group"` (or `groups` contains $\ge 2$ distinct entity IDs), bootstrap resampling draws **whole entity groups** (`bootstrap_unit = "group"`) and scales standard errors with finite-cluster Student-$t$ factor $\sqrt{G_s / (G_s - 1)} \cdot (t_{0.975, G_s - 1} / z_{0.975})$ so small cluster counts do not under-cover.

**See also:** [Tutorial: Calibration & Slice Evaluation](../tutorials/calibration-and-slices.md) · [Statistical Validation](statistical-validation.md) · [Configuration Reference](../reference/configuration.md)
