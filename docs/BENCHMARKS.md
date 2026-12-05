# Benchmarks & Fault-Detection Evidence

Generated automatically by [`benchmarks/run.py`](../benchmarks/run.py) from measured outputs stored in [`benchmarks/results/latest.json`](../benchmarks/results/latest.json). Numbers on this page are never hand-edited.

```bash
python benchmarks/run.py --tier full --update-docs
```

## 1. Execution Environment

- **Tier:** `full` (`20` seeds per dataset)
- **Runtime:** Python `3.15.2` on `Windows 11` (`AMD64`, `12` logical CPUs)
- **Core Libraries:** `numpy 2.5.4`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`

## 2. Checksummed Datasets

| Dataset | Problem | Rows x Cols | Checksum (`sha256` prefix) | Runtime (s) | Peak Traced RAM (MB) |
|---|---|---:|---|---:|---:|
| Bank Marketing Temporal Cohort Simulation ([spec](../benchmarks/datasets/bank_marketing_temporal.toml)) | Classification | 600 x 10 | `c0b11fa74a01...` | 9.2242 | 0.49 |
| UCI Wisconsin Diagnostic Breast Cancer ([spec](../benchmarks/datasets/breast_cancer.toml)) | Classification | 569 x 34 | `356be0dfd4d1...` | 45.8717 | 3.04 |
| Diabetes Disease Progression Regression ([spec](../benchmarks/datasets/diabetes.toml)) | Regression | 442 x 14 | `2c063d5eb65d...` | 10.9838 | 0.97 |
| UCI Oxford Parkinsons Voice Recordings ([spec](../benchmarks/datasets/parkinsons.toml)) | Classification | 195 x 26 | `b60718a25f91...` | 30.3188 | 1.07 |

## 3. Fault Detection Recall & Negative Controls (95% Wilson CIs)

| Fault ID | Expected Before Run | Target Check | Triggered / Trials | Rate | 95% Wilson CI |
|---|---|---|---:|---:|---:|
| `F1_exact_duplicate_overlap` | `should_detect` | `exact_duplicate_overlap` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F2_type_normalized_duplicate` | `should_detect` | `exact_duplicate_overlap` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F3_group_leakage` | `should_detect` | `group_leakage` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F4_temporal_lookahead` | `should_detect` | `temporal_leakage` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F5_label_window_overlap` | `should_detect` | `temporal_leakage` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F6_target_proxy_feature` | `should_detect` | `target_proxy` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `F7_near_duplicate_noise` | `out_of_scope` | `exact_duplicate_overlap` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |
| `F8_renamed_group_ids` | `out_of_scope` | `group_leakage` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |
| `F9_group_case_whitespace` | `out_of_scope` | `group_leakage` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |
| `F10_covariate_drift_shift` | `should_detect` | `feature_drift` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `N1_negative_control_clean_split` | `negative_control` | `audit_gate` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |

### Per-Dataset Negative-Control False-Alarm Summary

- **Clean audit hard-failure FPR (aggregate):** `0.0000` (`0 / 80`, 95% Wilson CI `[0.0000, 0.0458]`)
- **Unshifted drift warning FPR (aggregate):** `0.3625` (95% Wilson CI `[0.2657, 0.4719]`)

## 4. Real-Dataset Optimism Gap (`caliper compare-splits`)

Measured on [`examples/data/parkinsons.csv`](../examples/data/parkinsons.csv) (`195` recordings across `32` subjects; `9/10` paired two-class repeats):

| Metric | Naive Random Mean | Subject-Grouped Mean | Optimism Gap (`naive - safe`) | 95% Student-t CI |
|---|---:|---:|---:|---:|
| `roc_auc` | `0.9533` | `0.7833` | `+0.1700` | `[0.0681, 0.2719]` |

## 5. Audit Micro-Throughput Probe

- Audited `10,000` train + `2,500` test rows across duplicate, group, and temporal checks in `0.2972 s` (`42,058 rows/s`). Run `python scripts/benchmark.py --suite audit` for 500k-row stress measurements.

## 6. What Caliper Misses & Known Limitations

Caliper explicitly documents fault classes outside its detection guarantees (verified with `0.0000` recall above):

1. **Near-duplicate rows with small numeric noise (`F7_near_duplicate_noise`):** Duplicate checks hash canonicalized exact row values (`BLAKE2b`). Perturbations of $10^{-3}\sigma$ do not collide without locality-sensitive hashing (intentionally excluded from scope).
2. **Opaque bijectively renamed group keys (`F8_renamed_group_ids`):** When entity IDs are remapped across splits without sharing a lookup key (`subj_1` -> `opaque_1`), string/numeric set intersection cannot infer entity identity.
3. **Unnormalized group whitespace/case variants (`F9_group_case_whitespace`):** Group keys preserve casing and whitespace unless explicitly normalized upstream (`normalize_strings` applies to feature values, not entity keys).
4. **Unlabeled drift uncertainty:** Covariate drift findings without ground-truth current labels warn about distribution shift and cannot quantify production accuracy drop.
