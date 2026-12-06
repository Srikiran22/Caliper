# Benchmarks & Fault-Detection Evidence

Generated automatically by [`benchmarks/run.py`](../benchmarks/run.py) from measured outputs stored in [`benchmarks/results/latest.json`](../benchmarks/results/latest.json). Numbers on this page are never hand-edited.

Controlled fault-injection recall measures whether Caliper detects the specific faults it is designed to catch under tested splits, not arbitrary real-world accuracy across unseen schemas.

```bash
python benchmarks/run.py --tier full --update-docs
```

## 1. Execution Environment

- **Tier:** `full` (`20` seeds for `<10k`-row datasets, `8` seeds for `>=10k`-row datasets when unoverridden; optimism seed=`42`, throughput seed=`7`)
- **Source revision:** `caliper 3.0.0` (`git 628cd99`, dirty=`False`)
- **Installed package metadata:** `caliper 3.0.0` (note: source checkout imports `src/caliper/` directly via `sys.path`)
- **Runtime:** Python `3.15.2` on `Windows 11` (`AMD64`, `12` logical CPUs) (CI matrix verifies Python `3.11`, `3.12`, and `3.13`)
- **Core Libraries:** `numpy 2.5.4`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`

## 2. Checksummed Datasets & Provenance

Real public feature matrices and generated group/timestamp metadata columns are labeled separately below.

| Dataset | Classification | Problem | Rows x Cols | Feature Source | Group & Time Metadata | Checksum (`sha256` prefix) | Runtime (s) | Peak Traced RAM (MB) |
|---|---|---|---:|---|---|---|---:|---:|
| Bank Marketing Temporal Cohort Simulation ([spec](../benchmarks/datasets/bank_marketing_temporal.toml)) | `synthetic` | Classification | 600 x 10 | `frozen_synthetic_panel` | `synthetic_account_and_timestamps` | `3fd4a5d208ea...` | 16.1524 | 0.46 |
| UCI Wisconsin Diagnostic Breast Cancer ([spec](../benchmarks/datasets/breast_cancer.toml)) | `real_features_synthetic_metadata` | Classification | 569 x 34 | `frozen_real_uci_breast_cancer_features` | `generated_clinic_group_and_timestamps` | `5413f0169ef6...` | 50.7270 | 1.44 |
| Diabetes Disease Progression Regression ([spec](../benchmarks/datasets/diabetes.toml)) | `real_features_synthetic_metadata` | Regression | 442 x 14 | `frozen_real_diabetes_features` | `generated_cohort_and_timestamps` | `540e4b03027c...` | 12.1002 | 0.45 |
| UCI Oxford Parkinsons Voice Recordings ([spec](../benchmarks/datasets/parkinsons.toml)) | `real_features_synthetic_metadata` | Classification | 195 x 26 | `real_uci_recordings` | `real_subject_id_with_generated_timestamps` | `00d791aa615e...` | 32.9209 | 0.39 |
| UCI Washington D.C. Bike Sharing Hourly Demand (17.4k Hours) ([spec](../benchmarks/datasets/uci_bike_sharing.toml)) | `real` | Regression | 17379 x 15 | `real_uci_hourly_demand` | `real_hourly_timestamps_no_group` | `1fb7c8de810e...` | 44.4839 | 17.63 |
| UCI Diabetes 130-US Hospitals Readmission (15k Contiguous Encounters) ([spec](../benchmarks/datasets/uci_diabetes_hospitals.toml)) | `real` | Classification | 15000 x 50 | `real_uci_clinical_encounters` | `real_patient_id_no_timestamp` | `3904220d842f...` | 196.0009 | 43.73 |

## 3. Controlled Fault-Injection Recall & Negative Controls (95% Wilson CIs)

| Fault ID | Expected Before Run | Target Check | Triggered / Trials | Rate | 95% Wilson CI |
|---|---|---|---:|---:|---:|
| `F1_exact_duplicate_overlap` | `should_detect` | `exact_duplicate_overlap` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |
| `F2_type_normalized_duplicate` | `should_detect` | `exact_duplicate_overlap` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |
| `F3_group_leakage` | `should_detect` | `group_leakage` | 88 / 88 | 1.0000 | `[0.9582, 1.0000]` |
| `F4_temporal_lookahead` | `should_detect` | `temporal_leakage` | 88 / 88 | 1.0000 | `[0.9582, 1.0000]` |
| `F5_label_window_overlap` | `should_detect` | `temporal_leakage` | 88 / 88 | 1.0000 | `[0.9582, 1.0000]` |
| `F6_target_proxy_feature` | `should_detect` | `target_proxy` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |
| `F7_near_duplicate_noise` | `out_of_scope` | `exact_duplicate_overlap` | 0 / 96 | 0.0000 | `[0.0000, 0.0385]` |
| `F8_renamed_group_ids` | `out_of_scope` | `group_leakage` | 0 / 88 | 0.0000 | `[0.0000, 0.0418]` |
| `F9_group_case_whitespace` | `out_of_scope` | `group_leakage` | 0 / 88 | 0.0000 | `[0.0000, 0.0418]` |
| `F10_covariate_drift_shift` | `should_detect` | `feature_drift` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |
| `N1_iid_no_shift` | `negative_control_iid` | `drift_and_overlap` | 0 / 96 | 0.0000 | `[0.0000, 0.0385]` |
| `N2_grouped_temporal_clean_split` | `negative_control_grouped` | `audit_gate` | 0 / 96 | 0.0000 | `[0.0000, 0.0385]` |

### Negative-Control False-Alarm Breakdown (Kept Strictly Separate)

- **IID no-shift duplicate-overlap hard FPR (`N1_iid_no_shift`):** `0.0000` (`0 / 96`, 95% Wilson CI `[0.0000, 0.0385]`)
- **IID no-shift statistical drift false-alarm rate (`N1_iid_no_shift`):** `0.0625` (`6 / 96`, 95% Wilson CI `[0.0290, 0.1297]`)
- **Clean grouped & chronological audit hard FPR (`N2_grouped_temporal_clean_split`):** `0.0000` (`0 / 96`, 95% Wilson CI `[0.0000, 0.0385]`)
- **Clean grouped & chronological split drift warning rate (`N2_grouped_temporal_clean_split`):** `0.3646` (`35 / 96`, 95% Wilson CI `[0.2752, 0.4643]`) — reflects real feature variance across disjoint cohorts/time windows rather than statistical null calibration.

## 4. Controlled Drift Effect-Size Sweep (IID Baseline)

| Shift Magnitude | Reference Rows (range) | Current Rows (range) | Detected / Trials | Rate | 95% Wilson CI |
|---:|---|---|---:|---:|---:|
| `+0.25 SD` | `146..13034` | `49..4345` | 44 / 96 | 0.4583 | `[0.3622, 0.5577]` |
| `+0.50 SD` | `146..13034` | `49..4345` | 87 / 96 | 0.9062 | `[0.8313, 0.9499]` |
| `+1.00 SD` | `146..13034` | `49..4345` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |
| `+1.50 SD` | `146..13034` | `49..4345` | 96 / 96 | 1.0000 | `[0.9615, 1.0000]` |

### Per-Dataset Drift Effect-Size Breakdown

| Dataset | `+0.25 SD` | `+0.50 SD` | `+1.00 SD` | `+1.50 SD` |
|---|---:|---:|---:|---:|
| `bank_marketing_temporal` | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) |
| `breast_cancer` | 4/20 (0.20) | 20/20 (1.00) | 20/20 (1.00) | 20/20 (1.00) |
| `diabetes` | 3/20 (0.15) | 16/20 (0.80) | 20/20 (1.00) | 20/20 (1.00) |
| `parkinsons` | 1/20 (0.05) | 15/20 (0.75) | 20/20 (1.00) | 20/20 (1.00) |
| `uci_bike_sharing` | 8/8 (1.00) | 8/8 (1.00) | 8/8 (1.00) | 8/8 (1.00) |
| `uci_diabetes_hospitals` | 8/8 (1.00) | 8/8 (1.00) | 8/8 (1.00) | 8/8 (1.00) |

## 5. Real-Dataset Optimism Gap (`caliper compare-splits`)

Measured on [`examples/data/parkinsons.csv`](../examples/data/parkinsons.csv) (`195` recordings across `32` subjects; `9/10` paired two-class repeats):

| Dataset | Strategy | Metric | Naive Mean | Safe Mean | Optimism Gap (`naive - safe`) | 95% CI (Method) | Repeats |
|---|---|---|---:|---:|---:|---|---:|
| `parkinsons` | `group` | `roc_auc` | `0.9533` | `0.7833` | `+0.1700` | `[0.0681, 0.2719]` (`student_t`) | `9/10` |
| `uci_bike_sharing` | `time` | `r2` | `0.3943` | `0.2401` | `+0.1542` | `[0.0294, 0.2790]` (`overlap_hac_t`) | `6/6` |
| `uci_diabetes_hospitals` | `group` | `roc_auc` | `0.5986` | `0.5875` | `+0.0111` | `[-0.0051, 0.0274]` (`student_t`) | `5/5` |

## 6. Audit Micro-Throughput Probe

- Audited `10,000` train + `2,500` test rows across duplicate, group, and temporal checks in `0.3000 s` (`41,673 rows/s`). Run `python scripts/benchmark.py --suite audit` for 500k-row stress measurements.

## 7. What Caliper Misses & Known Limitations

Caliper explicitly documents fault classes outside its detection guarantees and real-data background collision caveats observed above:

1. **Near-duplicate rows with small numeric noise (`F7_near_duplicate_noise`):** Duplicate checks hash canonicalized exact row values (`BLAKE2b`). Perturbations of $10^{-3}\sigma$ do not collide without locality-sensitive hashing (`0/96` triggered across all datasets once `uci_bike_sharing` sets domain duplicate tolerance `max_duplicate_overlap_rate = 0.002`).
2. **Opaque bijectively renamed group keys (`F8_renamed_group_ids`):** When entity IDs are remapped across splits without sharing a lookup key (`subj_1` -> `opaque_1`), string/numeric set intersection cannot infer entity identity.
3. **Unnormalized group whitespace/case variants (`F9_group_case_whitespace`):** Group keys preserve casing and whitespace unless explicitly normalized upstream (`normalize_strings` applies to feature values, not entity keys).
4. **Natural quantized feature collisions (`N1_iid_no_shift` / `N2_grouped_temporal_clean_split`):** On `uci_bike_sharing`, `10/17,379` rows share identical discrete calendar and 2-decimal quantized weather features across different dates (`<=0.0014` overlap per split). Configuring `max_duplicate_overlap_rate = 0.002` in `uci_bike_sharing.toml` eliminates background collision false alarms while still catching 1% planted duplicate leakage (`F1`/`F2`).
5. **Unlabeled drift uncertainty:** Covariate drift findings without ground-truth current labels warn about distribution shift and cannot quantify production accuracy drop.
6. **Competitor comparison:** See [`docs/benchmarks/external-comparison.md`](benchmarks/external-comparison.md) for side-by-side results against Evidently and Deepchecks.
