# ADR-003: Statistical Drift Auditing with Two-Sample KS, Benjamini-Hochberg FDR, and TVD

## Status
Accepted

## Date
2026-11-16

## Context
Evaluating unadjusted per-column $p$-values across wide tabular schemas inflates false-positive drift alerts via multiple testing. Meanwhile, continuous tests like Kolmogorov-Smirnov do not apply to unordered categorical columns, and tiny samples produce noisy alarms.

## Decision
Implement column-level drift auditing in `utils/compare_logic.py::column_drift_rows`:
1. **Deterministic row cap:** Sample each input up to `COMPARE_MAX_ANALYSIS_ROWS = 50_000` rows (`utils/sampling.py::sample_for_analysis`).
2. **Continuous features:** Run two-sample KS (`scipy.stats.ks_2samp`) when both datasets have $\ge 10$ finite non-null observations, adjust all conducted KS $p$-values jointly with `benjamini_hochberg_correction()`, and flag drift when `q < 0.05`.
3. **Categorical features:** Compute **Total Variation Distance** ($\text{TVD} = \frac{1}{2}\sum |P(x) - Q(x)|$) when both datasets have $\ge 10$ non-null observations, flagging shifts when $\text{TVD} \ge 0.20$.
4. **Structural & summary checks:** Report schema differences (`schema_diff`), dtype mismatches, missingness shifts ($\ge 10.0$ pp), relative mean shifts ($\ge 10.0\%$, or $|\Delta\mu| \ge 10^{-6}$ near zero), and std ratio shifts ($\ge 1.5\times$ or $\le 0.67\times$).

## Alternatives Considered

### Unadjusted Raw KS p-values
- Pros: Minimal code.
- Cons: At $\alpha = 0.05$ across 20 independent features, family-wise false-positive rate reaches $1 - 0.95^{20} \approx 64\%$.
- Rejected: Unreliable on wide tables.

### Bonferroni Correction
- Pros: Strict family-wise error control.
- Cons: Overly conservative ($\alpha / m$), masking real shifts in wide schemas.
- Rejected: Benjamini-Hochberg FDR balances precision and power for drift screening.

### Population Stability Index (PSI) with Fixed Binning
- Pros: Familiar in credit scoring.
- Cons: Sensitive to quantile binning choices on skewed or tie-heavy columns.
- Rejected: Two-sample KS avoids arbitrary binning on numeric columns while TVD bounds categorical shift to $[0, 1]$.

## Consequences
- Multi-column numeric screening maintains controlled false discovery rate ($Q = 0.05$).
- **Scope boundary:** KS + BH-FDR and TVD measure marginal input shift $P(X)$ and schema changes, not conditional concept drift $P(Y \mid X)$ or downstream accuracy loss.
- At large sample sizes (up to 50,000 rows), tiny shifts can yield `q < 0.05`; inspect KS statistic $D$ alongside $q$-values to judge practical magnitude.

## Verification
- **Implementing modules:** [utils/compare_logic.py](../../utils/compare_logic.py), [utils/sampling.py](../../utils/sampling.py), [pages/compare.py](../../pages/compare.py)
- **Enforcing tests:** [tests/test_ml_and_drift.py](../../tests/test_ml_and_drift.py), [tests/test_core_pipeline.py](../../tests/test_core_pipeline.py)
