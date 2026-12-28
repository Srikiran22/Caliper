# Drift Methodology & Signal Semantics

`caliper drift` separates **statistical significance**, **practical effect size**, **schema corruption**, and **missing label impact**.

## 1. Continuous numeric shifts (`caliper.drift.numeric`)

1. **Deterministic cap:** Inputs above `max_sample_rows` (`50,000`) are deterministically sampled before testing.
2. **Two-sample Kolmogorov-Smirnov + BH-FDR:** Columns with $\ge \text{min\_samples\_for\_significance}$ (`30` via policy, minimum `10` in low-level helper) run `scipy.stats.ks_2samp` and adjust all raw $p$-values simultaneously via `benjamini_hochberg_correction()` against `fdr_alpha` (`0.05`) to control false discoveries on wide tables.
3. **Practical magnitude (`compute_wasserstein_iqr`):** Because large samples make tiny shifts yield `q < 0.05`, Caliper pairs KS significance with reference-IQR-normalized Wasserstein-1 distance ($\text{W}_1 / \text{IQR}_{\text{ref}}$). When $\text{IQR}_{\text{ref}} = 0$, normalized Wasserstein reports `undefined` instead of dividing by an arbitrary constant.

## 2. Categorical shifts, novelty & missingness (`caliper.drift.categorical`, `caliper.drift.runner`)

- **Joint cross-family BH-FDR:** Rather than adjusting KS, categorical TVD, unseen-category excess, and missingness $p$-values in separate independent queues (which inflates experiment-wide null alarm rates across multiple families to $\approx 1 - (1 - \alpha)^F$), `run_drift()` pools all eligible column-level hypothesis $p$-values across families into a single joint Benjamini-Hochberg FDR adjustment (`fdr_alpha = 0.05`).
- **Categorical TVD + $\chi^2$:** Categorical columns compute Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum |p_{\text{ref}}(x) - p_{\text{cur}}(x)| \in [0, 1]$) paired with a two-sample Pearson $\chi^2$ homogeneity test (`tvd_qvalue < fdr_alpha` and `tvd >= max_tvd`, `max_tvd = 0.20`).
- **Unseen categories:** Tracks the non-null fraction of unseen current categories against `max_unseen_category_rate` (`0.02`) plus the finite-reference Good-Turing unseen-mass allowance ($f_1 / N_{\text{ref}}$), requiring statistical significance (`unseen_qvalue < fdr_alpha`) unless `max_unseen_category_rate == 0.0` enforces strict zero-tolerance.
- **Missingness shift:** Two-proportion $z$-tests across all common columns are jointly BH-FDR adjusted (`missingness_qvalue < fdr_alpha`) alongside practical magnitude (`|miss_shift| >= max_missingness_shift`).

## 3. Multivariate domain classifier (`--multivariate`)

Opting into `--multivariate` trains a deterministic 5-fold cross-validated classifier predicting `reference` vs. `current` membership (safely sanitizing `±inf` values and mixed categoricals) to detect joint covariate shifts that look subtle marginally.

## 4. Non-blocking default vs. critical features

By default, covariate drift returns `CheckStatus.WARN` (`exit_code = 0`) and records `performance_impact_note` explaining that $P(X)$ drift without ground-truth current labels cannot quantify $P(Y \mid X)$ accuracy loss. Set `drift.fail_on_drift = true` or declare mission-critical columns in `drift.critical_features` to fail gates immediately.

**See also:** [Tutorial: Drift Detection](../tutorials/drift-detection.md) · [Statistical Validation](statistical-validation.md) · [Configuration Reference](../reference/configuration.md)
