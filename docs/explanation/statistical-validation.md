# Statistical Validation via Controlled Simulation

All empirical rates below were measured directly by [`scripts/validate_statistics.py`](../../scripts/validate_statistics.py) across **`1,000` Monte Carlo trials per scenario** (with exact **95% Wilson score confidence intervals** reported for all proportions). Before Phase 5A fixes were implemented, baseline 1,000-trial runs exposed statistically significant under-coverage and multiple-comparison false-alarm inflation; both before-fix baseline measurements and post-fix verified outcomes are reported without hiding residual limitations.

## 1. Temporal Optimism & Overlapping-Window HAC (`compare_splits`)

Controlled DGPs compare `roc_auc` across overlapping rolling windows vs. matched-pool naive random splits (`student_t` vs. `overlap_hac_t`):

- **Baseline defect (`<= 332f89c`):** Using a single-parameter `overlap_floor` left `n_eff ~ 4.72–5.31` on `n = 8..10` rolling splits (`window_overlap_fraction = 0.80–0.84`), causing systematic empirical 95% CI under-coverage (`0.9210` on IID null, `0.9140` on stationary AR(1), and **`0.7990`** under AR(1) $\rho=0.9$ with temporal drift).
- **Correction (`src/caliper/evaluation/optimism.py`):** Replaced scalar floor with lag-wise moving-average overlap covariance lower bounds $\text{overlap}_k = \max(0, 1 - k(1 - f))$ inside the Bartlett sum, paired with finite-sample correlated sample-variance bias adjustment (`s_corr`, `df = n - 1`).

| Scenario ($N$, $\rho$, Repeats) | Trials | Baseline 95% Cov `[Wilson CI]` | Post-Fix 95% Cov `[Wilson CI]` | Post-Fix Mean Width | Post-Fix Mean $n_{\text{eff}}$ | Reject (`ci_low > 0`) |
|---|---:|---:|---:|---:|---:|---:|
| `iid_null_n180_r8` (`N=180, rho=0.0, r=8`) | 1000 | `0.9210` `[0.9026, 0.9362]` | **`0.9800`** `[0.9693, 0.9870]` | `0.2912` | `2.35` | `0.0100` `[0.0054, 0.0183]` |
| `ar1_rho0.8_n240_r8` (`N=240, rho=0.8, r=8`) | 1000 | `0.9140` `[0.8950, 0.9298]` | **`0.9790`** `[0.9681, 0.9862]` | `0.2641` | `2.35` | `0.0140` `[0.0084, 0.0234]` |
| `short_n120_r4_rho0.6` (`N=120, rho=0.6, r=4`) | 1000 | `0.9760` `[0.9645, 0.9838]` | **`0.9750`** `[0.9634, 0.9830]` | `0.5030` | `2.25` | `0.0110` `[0.0062, 0.0196]` |
| `ar1_rho0.9_drift_n360_r10` (drift + trend) | 1000 | `0.7990` `[0.7730, 0.8227]` | **`0.9520`** `[0.9369, 0.9636]` | `0.2859` | `2.21` | `0.1040` `[0.0866, 0.1245]` |

**Residual trade-off:** Honest overlap discounting reduces 8–10 overlapping windows to `n_eff ~ 2.21–2.35`, producing wider intervals (`0.26–0.50` AUC). When $r = 4$, `compare_splits` still detects only large optimism gaps unless $N$ and non-overlapping horizons increase.

## 2. Worst-Slice Evaluation, Group Bootstrap & Imbalance (`evaluate_slices`)

Three distinct baseline failure modes appeared at `1,000` trials (`K <= 20` depth $\le 2$ candidate slices):

1. **Unadjusted multiple comparisons (`iid_null_k20_n200_gap10`):** Marginal 95% CIs across $K = 20$ slices falsely failed **`24.4%` (`244/1000`)** of clean IID models when `max_worst_slice_gap = 0.10` and `min_slice_rows = 30`.
2. **Small-cluster group bootstrap (`cluster_null_g18_group_boot`):** Even with `groups` supplied (`18` clusters across `3` cohorts, $\approx 6$ clusters per cohort), raw cluster percentile bootstrap falsely failed **`9.7%` (`97/1000`)** of clustered null models.
3. **Imbalanced minority-class metrics (`imbalance_p05_recall_k8_n400`):** Evaluating `slice_metric="recall"` on 50-row slices at `5%` prevalence (only $\approx 2.5$ positives per slice) produced **`14.2%` (`142/1000`)** false failures with `0.723` average CI width.

**Correction (`src/caliper/evaluation/slices.py`):**

- Applied centered Studentized **Westfall-Young max-T** simultaneous inference across all $K > 1$ evaluated slices (`fwer_adjusted = True` when $K > 1$, leaving $K = 1$ unchanged).
- Added finite-cluster $t_{G_s - 1}$ / $\sqrt{G_s/(G_s - 1)}$ scaling plus minimum cluster support (`>= 4` distinct clusters per slice).
- Enforced positive/minority-class denominator support guards before evaluating `recall`, `f1`, `balanced_accuracy`, or `f1_macro` (`SKIPPED` / `sufficient_evidence = false` when no slice qualifies).

| Scenario | Expect | Trials | Baseline Rate `[Wilson CI]` | Post-Fix Rate `[Wilson CI]` | Mean Width (Post) |
|---|---|---:|---:|---:|---:|
| `cluster_null_g18_row_boot` (omitted `groups`) | Null | 1000 | `0.2750` `[0.2482, 0.3035]` | `0.1560` `[0.1348, 0.1798]` | `0.1906` |
| `cluster_null_g18_group_boot` | Null | 1000 | `0.0970` `[0.0802, 0.1169]` | **`0.0030`** `[0.0010, 0.0088]` | `0.4717` |
| `cluster_null_g8_group_boot` | Null | 1000 | `0.0690` `[0.0549, 0.0864]` | **`0.0000`** `[0.0000, 0.0038]` (`8` skipped) | `0.3394` |
| `cluster_null_g40_group_boot` | Null | 1000 | `0.0210` `[0.0138, 0.0319]` | **`0.0020`** `[0.0005, 0.0073]` | `0.2498` |
| `iid_null_k1_n200_gap10` ($K=1$) | Null | 1000 | `0.0000` `[0.0000, 0.0038]` | `0.0000` `[0.0000, 0.0038]` | `0.1021` |
| `iid_null_k5_n200_gap10` ($K=5$) | Null | 1000 | `0.0300` `[0.0211, 0.0425]` | **`0.0170`** `[0.0106, 0.0271]` | `0.1927` |
| `iid_null_k20_n200_gap10` ($K=20$) | Null | 1000 | `0.2440` `[0.2184, 0.2716]` | **`0.0080`** `[0.0041, 0.0157]` | `0.3601` |
| `iid_null_k20_n800_gap10` ($K=20$) | Null | 1000 | `0.0170` `[0.0106, 0.0271]` | **`0.0080`** `[0.0041, 0.0157]` | `0.1888` |
| `iid_null_default_k20_n400_gap15` | Null | 1000 | `0.0020` `[0.0005, 0.0073]` | **`0.0010`** `[0.0002, 0.0056]` | `0.2749` |
| `imbalance_p05_recall_k8_n400` (`5%` pos) | Null | 1000 | `0.1420` `[0.1217, 0.1650]` | **`0.0060`** `[0.0028, 0.0130]` (`46` skipped) | `0.4884` |
| `iid_power_k10_n400_gap10` (`-0.22` drop) | **Power** | 1000 | `0.9930` `[0.9856, 0.9966]` | **`0.9930`** `[0.9856, 0.9966]` | `0.1703` |
| `cluster_power_g30_group_boot` (`-0.25` drop) | **Power** | 1000 | `0.9720` `[0.9598, 0.9806]` | **`0.7940`** `[0.7678, 0.8179]` | `0.3091` |
| `cluster_null_g4_group_boot` (`G=4`, 2 cohorts) | Null | 1000 | — | **`0.0000`** `[0.0000, 0.0038]` (`1000` skipped) | — |
| `cluster_null_g8_unequal_high_het` (`G=8`, `[60..10]`) | Null | 1000 | — | **`0.0000`** `[0.0000, 0.0038]` (`9` skipped) | `0.5590` |
| `cluster_heavy_imbalance_g6_geff_lt4` ($G_{\text{eff}} < 4$) | Null | 1000 | — | **`0.0000`** `[0.0000, 0.0038]` (`1000` skipped) | — |
| `partial_null_1bad_9null_k10_n400` (`1` bad + `9` null) | **Power** | 1000 | — | **`0.9770`** `[0.9657, 0.9846]` | `0.1711` |
| `near_threshold_gap14_vs_10_n600` (`gap~0.14` vs `0.10`) | **Power** | 1000 | — | **`0.7880`** `[0.7616, 0.8122]` | `0.1251` |

Note that `0.0000` observed failures over `1,000` trials carries a 95% Wilson upper bound of `0.0038`, not zero underlying risk, and omitting `groups` on clustered data still permits `15.6%` false rejections (`0.3%` once `groups` are passed).

## 3. Calibration ECE Finite-Sample Bias & Calibrated-Null Gate (`calibration.py`)

Measured over `1,000` Monte Carlo trials per cell with oracle calibrated logistic draws (`true ECE = 0.0`) and miscalibrated alternatives (`temperature = 1.8` and `2.5`). In Phase 5A.1, `compute_calibration_metrics()` adds a 500-draw exact binomial calibrated-null reference (`null_ece_p95`, `calibration_null_pvalue`) and bias-centered 95% CI, so `evaluate_calibration_gate()` emits `FAIL` only when `ece > max_ece` **and** `calibration_null_pvalue < 0.05` (otherwise `SKIPPED` / `INCONCLUSIVE`):

| Scenario | $N_{\text{rows}}$ | Pos Rate | Uniform ECE Mean | Quantile ECE Mean | Raw `> 0.08` Rate `[CI95]` | Hardened Gate `FAIL` Rate `[CI95]` | Gate `PASS / FAIL / SKIP` (`max_ece=0.08`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `null_p50_n100_b10` | 100 | 0.50 | `0.1024` | `0.1147` | `0.7810` `[0.7543, 0.8055]` | **`0.0000`** `[0.0000, 0.0038]` | `0 / 0 / 1000` (`INCONCLUSIVE`) |
| `null_p50_n200_b10` | 200 | 0.50 | `0.0729` | `0.0806` | `0.3520` `[0.3230, 0.3821]` | **`0.0420`** `[0.0312, 0.0563]` | `648 / 42 / 310` |
| `null_p05_n200_b10` | 200 | 0.05 | `0.0221` | `0.0365` | `0.0000` `[0.0000, 0.0038]` | `0.0000` `[0.0000, 0.0038]` | `984 / 0 / 16` |
| `null_p50_n1000_b10` | 1000 | 0.50 | `0.0328` | `0.0361` | `0.0000` `[0.0000, 0.0038]` | `0.0000` `[0.0000, 0.0038]` | `1000 / 0 / 0` |
| `null_p50_n200_b5` | 200 | 0.50 | `0.0528` | `0.0581` | `0.0830` `[0.0675, 0.1017]` | **`0.0490`** `[0.0373, 0.0642]` | `917 / 49 / 34` |
| `miscal_temp1.8_p50_n500_b10` | 500 | 0.50 | `0.0972` | `0.0951` | `0.8340` `[0.8097, 0.8558]` | **`0.8340`** `[0.8097, 0.8558]` | `166 / 834 / 0` (**`83.4%` power**) |
| `miscal_temp2.5_p50_n500_b10` | 500 | 0.50 | `0.1435` | `0.1406` | `1.0000` `[0.9962, 1.0000]` | **`1.0000`** `[0.9962, 1.0000]` | `0 / 1000 / 0` (**`100%` power**) |

**Interpretation:** On balanced `N=200` holdouts (`max_ece=0.08`), false rejections drop from `35.2%` (`352/1000`) under naive raw L1 ECE comparison to **`4.2%` (`42/1000`)**, with `310/1000` borderline noise runs routed to `SKIPPED` (`INCONCLUSIVE`) rather than silent false failures, while retaining `83.4%–100%` power on genuine miscalibration.

## 4. Distribution Drift False-Positive & Power Rates (`run_drift`)

Phase 5A.1 replaces separate per-family BH-FDR queues with **joint cross-family BH-FDR** across all column-level hypothesis tests (`ks`, `tvd`, `missingness`, `unseen`) plus a **Good-Turing finite-reference unseen-mass allowance** ($f_1 / N_{\text{ref}}$):

- **`null_p10_n200_miss40` (`N=200`, 40% MCAR missingness across 13 cols):** Baseline raw missingness thresholding caused `42.4%` (`424/1000`) false alarms; separate per-family BH-FDR dropped this to `9.8%`; joint cross-family BH-FDR reduces total null alarms to **`4.3%` (`[0.0321, 0.0574]`)**.
- **`null_p10_n100_zipf12` (`N=100`, 10 numeric + 3 Zipf-12 heavy-tail categoricals):** Baseline unadjusted TVD and unseen checks triggered `72.9%` (`729/1000`); joint cross-family BH-FDR + Good-Turing unseen allowance reduces total null alarms to **`3.9%` (`[0.0287, 0.0529]`)**.

| Scenario (`1,000` trials) | Baseline Any Drift `[CI95]` | Phase 5A Per-Family `[CI95]` | Phase 5A.1 Joint FDR `[CI95]` | Post-Fix Trial KS |
|---|---:|---:|---:|---:|
| `null_p1_n300` | `0.0490` `[0.0373, 0.0642]` | `0.0490` `[0.0373, 0.0642]` | **`0.0070`** `[0.0034, 0.0144]` | `0.0070` |
| `null_p10_n300` | `0.0440` `[0.0329, 0.0586]` | `0.0440` `[0.0329, 0.0586]` | **`0.0200`** `[0.0130, 0.0307]` | `0.0200` |
| `null_p25_n300` | `0.0500` `[0.0381, 0.0653]` | `0.0500` `[0.0381, 0.0653]` | **`0.0160`** `[0.0099, 0.0258]` | `0.0160` |
| `null_p10_n1500` | `0.0480` `[0.0364, 0.0631]` | `0.0480` `[0.0364, 0.0631]` | **`0.0140`** `[0.0084, 0.0234]` | `0.0140` |
| `null_p10_n100_zipf12` | `0.7290` `[0.7006, 0.7556]` | `0.1990` `[0.1754, 0.2249]` | **`0.0390`** `[0.0287, 0.0529]` | `0.0080` |
| `null_p10_n200_miss40` | `0.4240` `[0.3937, 0.4549]` | `0.0980` `[0.0811, 0.1180]` | **`0.0430`** `[0.0321, 0.0574]` | `0.0170` |
| `power_1col_0.5sd_n300` (`+0.50 SD`) | `0.9930` `[0.9856, 0.9966]` | `0.9930` `[0.9856, 0.9966]` | **`0.9790`** `[0.9681, 0.9862]` | `0.9790` |
