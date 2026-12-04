# Caliper benchmarks

Measured runtime and statistical drift sensitivity of Caliper modules on synthetic benchmark inputs from `scripts/benchmark.py` (separate from UI sample datasets such as `saas_customers_q1.csv`).

## Environment

- OS: Windows 11 (10.0.26300)
- Architecture: AMD64 (12 logical CPUs)
- Processor: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel
- Python: 3.15.2
- Key libraries: `pandas==3.1.1`, `numpy==2.5.4`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `pyarrow==26.0.1`, `joblib==1.6.0`, `streamlit==1.67.0`

## Reproduction

```bash
python scripts/benchmark.py --suite all --json-out benchmark_results.json
# Verify generated demo pair with KS+FDR and TVD drift checks:
python scripts/generate_demo_data.py --verify-drift
```

## 1. Ingestion and memory limits (ADR-005)

Measured with `utils.paths.read_tabular` on 8-column mixed numeric and categorical CSV inputs (`chunk_size = 25_000` in `utils/parsing/bounds.py`). Timing runs report the median of 3 passes without `tracemalloc`; peak traced memory reports the maximum across 3 separate `tracemalloc` passes.

| Rows | Columns | CSV size (MB) | Median parse time (s) | Throughput (rows/s) | Peak `tracemalloc` (MB) | DataFrame deep RAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 8 | 0.40 | 0.0103 | 967,539 | 0.95 | 0.68 |
| 100,000 | 8 | 4.09 | 0.0567 | 1,765,082 | 9.36 | 6.83 |
| 500,000 | 8 | 20.89 | 0.2411 | 2,073,563 | 46.20 | 34.13 |

Fail-fast validation checks rejected an oversized upload (>200 MB) in `0.024 ms` (`True`) and a wide schema (>200 cols) in `7.492 ms` (`True`).

## 2. Training and OOF threshold sweep latency

Measured with `utils.ml.train_and_evaluate_model` (80/20 split, fold-isolated `ColumnTransformer`, `Dummy` baseline, 5-fold CV, and 5-fold `cross_val_predict` OOF sweep across 19 thresholds `0.05` to `0.95` using `evaluate_threshold_metrics` to pick the cutoff maximizing positive-class F1).

### Classification

| Model | Rows | Train + 5-fold CV + OOF (s) | Threshold sweep (ms) | CV Macro-F1 | Holdout Macro-F1 | Optimal OOF cutoff |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 5,000 | 0.4219 | 282.16 | 0.5912 | 0.6181 | 0.60 |
| Decision Tree | 5,000 | 0.4883 | 276.02 | 0.5585 | 0.5529 | 0.05 |
| Random Forest | 5,000 | 3.8851 | 278.31 | 0.6154 | 0.6216 | 0.45 |
| Gradient Boosting | 5,000 | 5.2858 | 270.12 | 0.5570 | 0.5418 | 0.20 |

### Regression

| Model | Rows | Train + 5-fold CV (s) | CV R² | Holdout R² | Holdout RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 5,000 | 0.1405 | 0.9272 | 0.9282 | 28,555.71 |
| Ridge Regression | 5,000 | 0.1173 | 0.9272 | 0.9282 | 28,555.70 |
| Random Forest | 5,000 | 3.2317 | 0.9048 | 0.9120 | 31,616.14 |
| Gradient Boosting | 5,000 | 1.4565 | 0.9205 | 0.9234 | 29,502.72 |

## 3. Drift sensitivity (KS, BH-FDR, and TVD)

Measured with `utils.compare_logic.column_drift_rows` over `30` Monte Carlo trials (`2,000` rows per split, 5 numeric + 3 categorical columns; median audit time `16.15 ms`). Per-column FPR measures false positives across individual columns (`q < 0.05` under BH-FDR), whereas trial-level false alarm rate counts trials where at least one of the 8 columns triggers a flag.

### Unshifted baseline false-positive rate

| Metric | Measured rate |
|---|---:|
| Numeric KS + BH-FDR (q < 0.05) per-column FPR | 0.0333 |
| Categorical TVD (>= 0.20) per-column FPR | 0.0000 |
| Trial-level false alarm rate (any of 8 columns flagged) | 0.1667 |

### Numeric mean shift power (2 shifted + 3 unshifted numeric columns)

| Shift magnitude (sigma) | Mean KS stat | Detection power (TPR) | Unshifted bystander FPR |
|---:|---:|---:|---:|
| 0.05 | 0.0348 | 0.0833 | 0.0111 |
| 0.10 | 0.0566 | 0.7167 | 0.0333 |
| 0.20 | 0.0906 | 1.0000 | 0.0000 |
| 0.35 | 0.1459 | 1.0000 | 0.0111 |
| 0.50 | 0.2084 | 1.0000 | 0.0667 |

### Numeric variance shift power (zero mean shift)

| Std multiplier | Mean KS stat | Detection power (TPR) |
|---:|---:|---:|
| 1.50x | 0.1108 | 1.0000 |
| 2.00x | 0.1719 | 1.0000 |

### Categorical shift power (`TVD >= 0.20`)

| True TVD | Mean observed TVD | Detection power (TPR) |
|---:|---:|---:|
| 0.05 | 0.0540 | 0.0000 |
| 0.15 | 0.1536 | 0.0000 |
| 0.25 | 0.2529 | 1.0000 |
| 0.35 | 0.3574 | 1.0000 |

## 4. Real-dataset fault-injection detection rates (`scripts/evaluate_fault_injection.py`)

Measured across `20` randomized trials on the public UCI Oxford Parkinsons dataset ([`examples/data/parkinsons.csv`](../examples/data/parkinsons.csv), `195` recordings across `32` repeated subjects) using `caliper.run_audit()`:

```bash
python scripts/evaluate_fault_injection.py --trials 20
```

| Evaluation scenario | Trials | Outcome metric | Measured rate |
|---|---:|---|---:|
| Clean grouped and ordered splits | 20 | False alarm rate (FPR) | 0.0000 (`0 / 20`) |
| Exact duplicate overlap injected into test | 20 | Detection recall (TPR) | 1.0000 (`20 / 20`) |
| Group leakage via row-level random split | 20 | Detection recall (TPR) | 1.0000 (`20 / 20`) |
| Future rows injected into training split | 20 | Detection recall (TPR) | 1.0000 (`20 / 20`) |


