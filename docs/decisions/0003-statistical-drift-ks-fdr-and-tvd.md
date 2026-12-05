# ADR-003: Statistical drift checks with two-sample KS, Benjamini-Hochberg FDR, and TVD

## Status
Accepted

## Date
2026-11-16

## Context
Evaluating unadjusted per-column $p$-values across wide schemas inflates false-positive drift alerts through multiple testing. Meanwhile, continuous tests like Kolmogorov-Smirnov do not apply to unordered categorical columns, and small samples produce noisy alarms.

## Decision
Implement column-level drift checks in `workbench/data/drift.py::column_drift_rows` (backed by `caliper.drift`):
1. Sample each input up to `COMPARE_MAX_ANALYSIS_ROWS = 50_000` rows (`workbench/data/sampling.py::sample_for_analysis`).
2. For continuous numeric features with $\ge 10$ finite non-null values in both datasets, run two-sample KS (`scipy.stats.ks_2samp`), adjust all conducted KS $p$-values with `benjamini_hochberg_correction()`, and flag drift when `q < 0.05`.
3. For categorical features with $\ge 10$ non-null values in both datasets, compute Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum |P(x) - Q(x)|$) and flag shifts when $\text{TVD} \ge 0.20$.
4. Report schema differences (`schema_diff`), dtype mismatches, missingness shifts ($\ge 10.0$ pp), relative mean shifts ($\ge 10.0\%$, or $|\Delta\mu| \ge 10^{-6}$ near zero), and std ratio shifts ($\ge 1.5\times$ or $\le 0.67\times$).

## Alternatives considered

### Unadjusted raw KS p-values
Unadjusted $p$-values take fewer lines of code, but at $\alpha = 0.05$ across 20 independent features the family-wise false-positive rate climbs to $1 - 0.95^{20} \approx 64\%$. Rejected as too noisy on wide tables.

### Bonferroni correction
Dividing $\alpha$ by $m$ controls family-wise error strictly, yet becomes overly conservative on wide schemas and misses real shifts. Benjamini-Hochberg FDR gives a better precision-power trade-off for screening.

### Population Stability Index (PSI) with fixed binning
PSI is common in credit scoring, though quantile binning choices shift scores on skewed or tie-heavy columns. Two-sample KS avoids arbitrary bins on numeric data, and TVD bounds categorical drift cleanly in $[0, 1]$.

## Consequences
- Multi-column numeric screening keeps the false discovery rate bounded at $Q = 0.05$.
- KS + BH-FDR and TVD measure marginal input shift $P(X)$ and schema changes, not conditional concept drift $P(Y \mid X)$ or downstream label accuracy.
- On large samples (up to 50,000 rows), tiny shifts can yield `q < 0.05`; inspect the KS statistic $D$ alongside $q$-values to judge practical magnitude.

## Verification
- Modules: [workbench/data/drift.py](../../workbench/data/drift.py), [workbench/data/sampling.py](../../workbench/data/sampling.py), [pages/compare.py](../../pages/compare.py)
- Tests: [tests/test_ml_and_drift.py](../../tests/test_ml_and_drift.py), [tests/test_workbench_ml_and_quality.py](../../tests/test_workbench_ml_and_quality.py)
