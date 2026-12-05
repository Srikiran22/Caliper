# Drift Methodology & Signal Semantics

`caliper drift` separates **statistical significance**, **practical effect size**, **schema corruption**, and **missing label impact**.

## 1. Continuous numeric shifts (`caliper.drift.numeric`)

1. **Deterministic cap:** Inputs above `max_sample_rows` (`50,000`) are deterministically sampled before testing.
2. **Two-sample Kolmogorov-Smirnov + BH-FDR:** Columns with $\ge \text{min\_samples\_for\_significance}$ (`30` via policy, minimum `10` in low-level helper) run `scipy.stats.ks_2samp` and adjust all raw $p$-values simultaneously via `benjamini_hochberg_correction()` against `fdr_alpha` (`0.05`) to control false discoveries on wide tables.
3. **Practical magnitude (`compute_wasserstein_iqr`):** Because large samples make tiny shifts yield `q < 0.05`, Caliper pairs KS significance with reference-IQR-normalized Wasserstein-1 distance ($\text{W}_1 / \text{IQR}_{\text{ref}}$). When $\text{IQR}_{\text{ref}} = 0$, normalized Wasserstein reports `undefined` instead of dividing by an arbitrary constant.

## 2. Categorical shifts & novelty (`caliper.drift.categorical`)

Categorical columns compute Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum |p_{\text{ref}}(x) - p_{\text{cur}}(x)| \in [0, 1]$) and the non-null fraction of unseen current categories (`max_unseen_category_rate = 0.02`, `max_tvd = 0.20`).

## 3. Multivariate domain classifier (`--multivariate`)

Opting into `--multivariate` trains a deterministic 5-fold cross-validated classifier predicting `reference` vs. `current` membership (safely sanitizing `±inf` values and mixed categoricals) to detect joint covariate shifts that look subtle marginally.

## 4. Non-blocking default vs. critical features

By default, covariate drift returns `CheckStatus.WARN` (`exit_code = 0`) and records `performance_impact_note` explaining that $P(X)$ drift without ground-truth current labels cannot quantify $P(Y \mid X)$ accuracy loss. Set `drift.fail_on_drift = true` or declare mission-critical columns in `drift.critical_features` to fail gates immediately.
