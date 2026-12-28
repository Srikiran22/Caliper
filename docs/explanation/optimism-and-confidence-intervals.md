# Optimism Gap & Confidence Intervals

`caliper compare-splits` (`caliper.compare_splits`) quantifies how much a naive random split overstates true generalization performance relative to deployment-matched splitting ($\Delta = \text{naive} - \text{safe}$ for maximization metrics, or $\text{safe} - \text{naive}$ for error metrics such as RMSE/MAE).

## 1. Equal-pool protocol for chronological comparisons

A naive comparison between a random split on all $N$ rows and the last rolling window `[end_pos - n_test, end_pos)` confounds split strategy with sample size. Under `strategy="time"`, Caliper slices candidate windows `(train_time, test_time)` cleanly inside `[0, end_pos)` and draws each paired naive random split of identical `(n_train, n_test)` counts from that **same `[0, end_pos)` prefix pool**. This isolates chronological leakage cleanly from dataset-size differences.

## 2. Student-$t$ vs. Bartlett overlap-adjusted HAC CIs

- **Grouped splits (`ci_method = "student_t"`):** Repeated group splits with seeded group shuffles use standard paired 95% Student-$t$ intervals across $R$ repeats ($df = R - 1$).
- **Rolling time windows (`ci_method = "overlap_hac_t"`):** Adjacent sliding temporal test windows overlap heavily, creating positive lag-1..$k$ serial correlation across repeat differences $d_1, \dots, d_R$. Ignoring that dependence or using unadjusted sample autocorrelation underestimates interval width on short sequences ($R \approx 8$–$10$). Caliper combines empirical positive Bartlett ACF terms with lag-wise moving-average overlap lower bounds $\max(0, 1 - k(1 - f))$, adjusts sample variance for correlated degrees-of-freedom bias (`s_corr`), and records `n_eff` alongside `window_overlap_fraction`.

## 3. Interpretive caveats & fail-closed behavior

- Because rolling windows share records across nearby time cutoffs, `overlap_hac_t` remains conservative/noisy when very few windows or high `window_overlap_fraction` values are tested.
- Fewer than 2 completed paired two-class/regression repeats abort fail-closed as `INCONCLUSIVE` (`exit_code = 1`) rather than reporting point differences without uncertainty intervals.

**See also:** [Grouped & Temporal Validation Theory](grouped-and-temporal-validation.md) · [Statistical Validation](statistical-validation.md) · [CLI Reference](../reference/cli.md)
