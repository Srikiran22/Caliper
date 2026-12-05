# Multiple-Slice Evaluation

`caliper.evaluation.slices.evaluate_slices` audits subgroup fairness and localized model degradation across the untouched holdout split without exhaustive data dredging.

## 1. Bounded discovery & minimum support

To avoid overfitting noise across dozens of tiny sub-cohorts:
1. Prioritizes explicit columns declared in `[evaluation].slice_cols` / `--slice-cols`, followed by remaining categorical features and numeric quartile buckets up to interaction depth $\le 2$.
2. Filters candidate slices strictly to rows $\ge \max(\text{min\_slice\_rows}, \lceil \text{min\_slice\_fraction} \cdot N_{\text{holdout}} \rceil)$ (defaults `50` and `1%`), and caps candidate evaluations at `max_slices` (default `20`).
3. Emits `CheckStatus.SKIPPED` when zero candidate slices meet support thresholds.

## 2. Metric choices under class imbalance

- For classification, `slice_metric` supports `accuracy`, `f1`, `f1_macro`, `recall`, `precision`, and `balanced_accuracy`. If left unset (`None`), it defaults to `accuracy`—and emits an explicit warning note whenever minority prevalence on the holdout set falls below `20%`, because `accuracy` masks total minority-class failure.
- For regression, slice degradation measures relative MAE inflation vs. overall holdout MAE.

## 3. Bootstrap CI & cluster resampling (`bootstrap_unit="group"`)

`worst_slice` fails (`status = FAIL`) **only** when both:
1. The worst-slice deficit exceeds `max_worst_slice_gap`, **and**
2. A seeded bootstrap 95% confidence interval (`slice_bootstrap_samples = 200`) strictly excludes zero ($\text{CI}_{\text{low}} > 0$).

When `strategy="group"` (or `groups` contains $\ge 2$ distinct entity IDs), bootstrap resampling draws **whole entity groups** (`bootstrap_unit = "group"`) instead of individual rows so repeated correlated records do not produce artificially narrow intervals.
