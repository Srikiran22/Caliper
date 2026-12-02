# Caliper Benchmarks

Measured empirical performance and statistical drift sensitivity of Caliper's modules on synthetic benchmark payloads from `scripts/benchmark.py` (distinct from the UI demo datasets such as `saas_customers_q1.csv`).

## Environment

- **OS:** Windows 11 (10.0.26300)
- **Architecture:** AMD64 (12 logical CPUs)
- **Processor:** Intel64 Family 6 Model 154 Stepping 3, GenuineIntel
- **Python:** 3.15.2
- **Key Libraries:** `pandas==3.1.1`, `numpy==2.5.4`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `pyarrow==26.0.1`, `joblib==1.6.0`, `streamlit==1.67.0`

## Reproduction

```bash
python scripts/benchmark.py --suite all --json-out benchmark_results.json
# Verify generated demo pair with Caliper's KS+FDR and TVD drift audit:
python scripts/generate_demo_data.py --verify-drift
```

## 1. Ingestion & Memory Ceiling (ADR-005)

Measured via `utils.paths.read_tabular` on 8-column mixed numeric/categorical CSV payloads (`chunk_size = 25_000` in `utils/parsing/bounds.py`). Timing runs report the median of 3 passes without `tracemalloc` overhead; peak traced memory reports the maximum across 3 separate `tracemalloc` passes.

| Rows | Columns | CSV Size (MB) | Median Parse Time (s) | Throughput (rows/s) | Peak `tracemalloc` (MB) | DataFrame Deep RAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.40 | 0.0103 | 967,539 | 0.95 | 0.68 |
| 100,000 | 8 | 4.09 | 0.0567 | 1,765,082 | 9.36 | 6.83 |
| 500,000 | 8 | 20.89 | 0.2411 | 2,073,563 | 46.20 | 34.13 |

- **Fail-fast boundary checks:** oversized upload (>200 MB) rejected in `0.024 ms` (`True`); wide schema (>200 cols) rejected in `7.492 ms` (`True`).

## 2. Training & OOF Threshold Tuning Latency

Measured via `utils.ml.train_and_evaluate_model` (80/20 split, fold-isolated `ColumnTransformer`, `Dummy` baseline, 5-fold CV, and 5-fold `cross_val_predict` OOF sweep across 19 thresholds `0.05..0.95` via `evaluate_threshold_metrics`, selecting the cutoff that maximizes positive-class F1).

### Classification

| Model | Rows | Train + 5-Fold CV + OOF (s) | Threshold Sweep (ms) | CV Macro-F1 | Holdout Macro-F1 | Optimal OOF Cutoff |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 5,000 | 0.4219 | 282.16 | 0.5912 | 0.6181 | 0.60 |
| Decision Tree | 5,000 | 0.4883 | 276.02 | 0.5585 | 0.5529 | 0.05 |
| Random Forest | 5,000 | 3.8851 | 278.31 | 0.6154 | 0.6216 | 0.45 |
| Gradient Boosting | 5,000 | 5.2858 | 270.12 | 0.5570 | 0.5418 | 0.20 |

### Regression

| Model | Rows | Train + 5-Fold CV (s) | CV R² | Holdout R² | Holdout RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 5,000 | 0.1405 | 0.9272 | 0.9282 | 28,555.71 |
| Ridge Regression | 5,000 | 0.1173 | 0.9272 | 0.9282 | 28,555.70 |
| Random Forest | 5,000 | 3.2317 | 0.9048 | 0.9120 | 31,616.14 |
| Gradient Boosting | 5,000 | 1.4565 | 0.9205 | 0.9234 | 29,502.72 |

## 3. Drift Sensitivity (KS + BH-FDR + TVD)

Measured via `utils.compare_logic.column_drift_rows` across `30` Monte Carlo trials (`2,000` rows per split, 5 numeric + 3 categorical columns; median audit time `16.15 ms`). Per-column FPR measures false discoveries across individual columns (target `q < 0.05` under BH-FDR), whereas trial-level false alarm rate counts trials where at least one of the 8 columns is flagged.

### Unshifted Baseline (False-Positive Rate)

| Metric | Measured Rate |
|---|---:|
| Numeric KS + BH-FDR (q < 0.05) per-column FPR | 0.0333 |
| Categorical TVD (>= 0.20) per-column FPR | 0.0000 |
| Trial-level false alarm rate (any of 8 columns flagged) | 0.1667 |

### Numeric Mean Shift Power (2 shifted + 3 unshifted numeric columns)

| Shift Magnitude (sigma) | Mean KS Stat | Detection Power (TPR) | Unshifted Bystander FPR |
|---:|---:|---:|---:|
| 0.05 | 0.0348 | 0.0833 | 0.0111 |
| 0.10 | 0.0566 | 0.7167 | 0.0333 |
| 0.20 | 0.0906 | 1.0000 | 0.0000 |
| 0.35 | 0.1459 | 1.0000 | 0.0111 |
| 0.50 | 0.2084 | 1.0000 | 0.0667 |

### Numeric Variance Shift Power (zero mean shift)

| Std Multiplier | Mean KS Stat | Detection Power (TPR) |
|---:|---:|---:|
| 1.50x | 0.1108 | 1.0000 |
| 2.00x | 0.1719 | 1.0000 |

### Categorical Shift Power (`TVD >= 0.20`)

| True TVD | Mean Observed TVD | Detection Power (TPR) |
|---:|---:|---:|
| 0.05 | 0.0540 | 0.0000 |
| 0.15 | 0.1536 | 0.0000 |
| 0.25 | 0.2529 | 1.0000 |
| 0.35 | 0.3574 | 1.0000 |

