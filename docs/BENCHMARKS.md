# Benchmarks & Fault-Detection Evidence

Generated automatically by [`benchmarks/run.py`](../benchmarks/run.py) from measured outputs stored in [`benchmarks/results/latest.json`](../benchmarks/results/latest.json). Numbers on this page are never hand-edited.

Controlled fault-injection recall measures whether Caliper detects the specific faults it is designed to catch under tested splits, not arbitrary real-world accuracy across unseen schemas.

```bash
python benchmarks/run.py --tier full --update-docs
```

## 1. Execution Environment

- **Tier:** `full` (`20` seeds per dataset: `0..19`; optimism seed=`42`, throughput seed=`7`)
- **Source revision:** `caliper 3.0.0` (`git a2d3174`, dirty=`False`)
- **Installed package metadata:** `caliper 3.0.0` (note: source checkout imports `src/caliper/` directly via `sys.path`)
- **Runtime:** Python `3.15.2` on `Windows 11` (`AMD64`, `12` logical CPUs) (CI matrix verifies Python `3.11`, `3.12`, and `3.13`)
- **Core Libraries:** `numpy 2.5.4`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`

## 2. Checksummed Datasets & Provenance

Real public feature matrices and generated group/timestamp metadata columns are labeled separately below.

| Dataset | Classification | Problem | Rows x Cols | Feature Source | Group & Time Metadata | Checksum (`sha256` prefix) | Runtime (s) | Peak Traced RAM (MB) |
|---|---|---|---:|---|---|---|---:|---:|
| Bank Marketing Temporal Cohort Simulation ([spec](../benchmarks/datasets/bank_marketing_temporal.toml)) | `synthetic` | Classification | 600 x 10 | `frozen_synthetic_panel` | `synthetic_account_and_timestamps` | `3fd4a5d208ea...` | 14.2858 | 0.44 |
| UCI Wisconsin Diagnostic Breast Cancer ([spec](../benchmarks/datasets/breast_cancer.toml)) | `real_features_synthetic_metadata` | Classification | 569 x 34 | `frozen_real_uci_breast_cancer_features` | `generated_clinic_group_and_timestamps` | `5413f0169ef6...` | 50.0454 | 1.39 |
| Diabetes Disease Progression Regression ([spec](../benchmarks/datasets/diabetes.toml)) | `real_features_synthetic_metadata` | Regression | 442 x 14 | `frozen_real_diabetes_features` | `generated_cohort_and_timestamps` | `540e4b03027c...` | 11.8894 | 0.43 |
| UCI Oxford Parkinsons Voice Recordings ([spec](../benchmarks/datasets/parkinsons.toml)) | `real_features_synthetic_metadata` | Classification | 195 x 26 | `real_uci_recordings` | `real_subject_id_with_generated_timestamps` | `00d791aa615e...` | 31.7546 | 0.38 |

## 3. Controlled Fault-Injection Recall & Negative Controls (95% Wilson CIs)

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
| `N1_iid_no_shift` | `negative_control_iid` | `drift_and_overlap` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |
| `N2_grouped_temporal_clean_split` | `negative_control_grouped` | `audit_gate` | 0 / 80 | 0.0000 | `[0.0000, 0.0458]` |

### Negative-Control False-Alarm Breakdown (Kept Strictly Separate)

- **IID no-shift duplicate-overlap hard FPR (`N1_iid_no_shift`):** `0.0000` (`0 / 80`, 95% Wilson CI `[0.0000, 0.0458]`)
- **IID no-shift statistical drift false-alarm rate (`N1_iid_no_shift`):** `0.0625` (`5 / 80`, 95% Wilson CI `[0.0270, 0.1381]`)
- **Clean grouped & chronological audit hard FPR (`N2_grouped_temporal_clean_split`):** `0.0000` (`0 / 80`, 95% Wilson CI `[0.0000, 0.0458]`)
- **Clean grouped & chronological split drift warning rate (`N2_grouped_temporal_clean_split`):** `0.3625` (`29 / 80`, 95% Wilson CI `[0.2657, 0.4719]`) — reflects real feature variance across disjoint cohorts/time windows rather than statistical null calibration.

## 4. Controlled Drift Effect-Size Sweep (IID Baseline)

| Shift Magnitude | Reference Rows (range) | Current Rows (range) | Detected / Trials | Rate | 95% Wilson CI |
|---:|---|---|---:|---:|---:|
| `+0.25 SD` | `146..450` | `49..150` | 35 / 80 | 0.4375 | `[0.3341, 0.5466]` |
| `+0.50 SD` | `146..450` | `49..150` | 75 / 80 | 0.9375 | `[0.8619, 0.9730]` |
| `+1.00 SD` | `146..450` | `49..150` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |
| `+1.50 SD` | `146..450` | `49..150` | 80 / 80 | 1.0000 | `[0.9542, 1.0000]` |

### Per-Dataset Drift Effect-Size Breakdown

| Dataset | `+0.25 SD` | `+0.50 SD` | `+1.00 SD` | `+1.50 SD` |
|---|---:|---:|---:|---:|
| `bank_marketing_temporal` | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) |
| `breast_cancer` | 6/20 (0.30) | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) |
| `diabetes` | 5/20 (0.25) | 18/20 (0.90) | 20/20 (1.00) | 20/20 (1.00) |
| `parkinsons` | 4/20 (0.20) | 17/20 (0.85) | 20/20 (1.00) | 20/20 (1.00) |

## 5. Real-Dataset Optimism Gap (`caliper compare-splits`)

Measured on [`examples/data/parkinsons.csv`](../examples/data/parkinsons.csv) (`195` recordings across `32` subjects; `9/10` paired two-class repeats):

| Metric | Naive Random Mean | Subject-Grouped Mean | Optimism Gap (`naive - safe`) | 95% Student-t CI |
|---|---:|---:|---:|---:|
| `roc_auc` | `0.9533` | `0.7833` | `+0.1700` | `[0.0681, 0.2719]` |

## 6. Audit Micro-Throughput Probe

- Audited `10,000` train + `2,500` test rows across duplicate, group, and temporal checks in `0.2704 s` (`46,229 rows/s`). Run `python scripts/benchmark.py --suite audit` for 500k-row stress measurements.

## 7. What Caliper Misses & Known Limitations

Caliper explicitly documents fault classes outside its detection guarantees (verified with `0.0000` recall above):

1. **Near-duplicate rows with small numeric noise (`F7_near_duplicate_noise`):** Duplicate checks hash canonicalized exact row values (`BLAKE2b`). Perturbations of $10^{-3}\sigma$ do not collide without locality-sensitive hashing (intentionally excluded from scope).
2. **Opaque bijectively renamed group keys (`F8_renamed_group_ids`):** When entity IDs are remapped across splits without sharing a lookup key (`subj_1` -> `opaque_1`), string/numeric set intersection cannot infer entity identity.
3. **Unnormalized group whitespace/case variants (`F9_group_case_whitespace`):** Group keys preserve casing and whitespace unless explicitly normalized upstream (`normalize_strings` applies to feature values, not entity keys).
4. **Unlabeled drift uncertainty:** Covariate drift findings without ground-truth current labels warn about distribution shift and cannot quantify production accuracy drop.
