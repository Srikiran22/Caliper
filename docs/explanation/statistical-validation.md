# Statistical Validation via Controlled Simulation

Results below were measured directly by [`scripts/validate_statistics.py`](../../scripts/validate_statistics.py) (`python scripts/validate_statistics.py --trials 40`) against unmodified Caliper v3.0.0 estimators on deterministic synthetic data-generating processes (DGPs).

## 1. Temporal Optimism & Overlapping-Window HAC (`compare_splits`)

Controlled DGPs with `n_repeats = 8` (`window_overlap_fraction = 0.80`):
- **IID null (`N = 180`, `rho = 0.0`, true gap = `0.0`):** `logistic_regression` on stationary features (`40` trials).
- **Autocorrelated time series (`N = 240`, `AR(1) rho = 0.8`):** `40` trials against ensemble reference mean gap.

| Scenario | Completed / Trials | Mean Gap | Empirical 95% Coverage | Mean CI Width | Mean Overlap | Mean $n_{\text{eff}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `iid_null_n180_r8` | 40 / 40 | `0.0034` | **`0.9500`** | `0.2118` | `0.8000` | `4.74` |
| `ar1_rho0.8_n240_r8` | 40 / 40 | `0.0011` | **`0.9500`** | `0.2032` | `0.8000` | `4.72` |

**Interpretation & failure conditions:** Bartlett overlap-adjusted HAC shrinks $8$ nominal overlapping windows to `n_eff ~ 4.72–4.74` and attains nominal `95.0%` empirical coverage under both tested regimes at the cost of relatively wide intervals (`~0.20–0.21` AUC units). Notice `compare-splits` requires `< 2` failed repeats to avoid fail-closed `INCONCLUSIVE`, and very short series with fewer repeats will show even wider $t$-quantiles.

## 2. Group Bootstrap & Multiple-Slice Selection (`evaluate_slices`)

Tested on `40` Monte Carlo trials per configuration under true zero subgroup deficit:
1. **Clustered null (`18` groups $\times$ `12` rows, shared cluster shock `p=0.25`, `max_worst_slice_gap=0.05`):** comparing omitted `groups=None` (row bootstrap) vs. `groups=grp_ids` (`bootstrap_unit="group"`).
2. **Multiple-slice IID null (`max_slices=20` across 4 columns, `min_slice_rows=30`, `max_worst_slice_gap=0.10`):** measuring winner's-curse selection bias on the worst observed slice.

| Scenario | Trials | False-Positive `FAIL` Rate | Mean Worst-CI Width | Mean Max Observed Gap |
|---|---:|---:|---:|---:|
| `clustered_null_row_bootstrap` | 40 | **`0.2250`** | `0.1636` | — |
| `clustered_null_group_bootstrap` | 40 | **`0.1000`** | `0.2589` | — |
| `multi_slice_iid_null_n200` | 40 | **`0.3500`** | — | `0.1084` |
| `multi_slice_iid_null_n800` | 40 | **`0.0250`** | — | `0.0567` |

**Interpretation & documented risks:**
- Supplying `groups` widens CIs from `0.1636` to `0.2589` cleanly, cutting clustered null false positives more than in half (`22.5%` -> `10.0%`).
- Because `evaluate_slices` selects the maximum observed deficit across up to `max_slices=20` subsets without a formal FWER adjustment across slices, setting aggressive thresholds (`max_worst_slice_gap <= 0.10` with `min_slice_rows = 30`) on small holdouts (`N=200`) yields `35.0%` false rejections (`2.5%` at `N=800`). Keep default `min_slice_rows >= 50` and `max_worst_slice_gap >= 0.15` (or constrain `slice_cols` cleanly).

## 3. Calibration Binning (`uniform` vs. `quantile`)

Measured over `50` trials per cell using perfectly calibrated logistic draws (true population ECE = `0.0`, `n_bins = 10`):

| Positive Rate | $N_{\text{rows}}$ | Uniform ECE Mean Bias | Quantile ECE Mean Bias | Mean Uniform Sparse Bins | Mean Quantile Sparse Bins |
|---:|---:|---:|---:|---:|---:|
| `0.50` | 200 | `0.0728` | `0.0792` | `1.80` | `0.00` |
| `0.05` | 200 | `0.0231` | `0.0354` | **`7.72`** | **`0.00`** |
| `0.05` | 1000 | `0.0112` | `0.0159` | **`6.34`** | **`0.00`** |
| `0.50` | 1000 | `0.0324` | `0.0348` | `0.00` | `0.00` |

**Interpretation:** Equal-width uniform bins produce `6.34`–`7.72` sparse bins (`< 10` samples/bin) under `5%` positive imbalance even at `N=1,000`, whereas equal-mass `quantile` binning (`adaptive_ece`) keeps **`0.00` sparse bins**. Both estimators exhibit positive finite-sample L1 bias (`~0.07`–`0.08` at `N=200` balanced), justifying Caliper's `min_calibration_positives = 50` sufficiency guard.

## 4. Drift False-Positive Rates (`run_drift`)

Measured across `40` IID null trials (`DriftPolicy(fdr_alpha=0.05, max_tvd=0.20, min_samples_for_significance=30)` with `3` categorical + `n_numeric` standard normal columns):

| Numeric Cols | $N_{\text{rows}}$ | Per-Column KS FDR FPR | Trial-Level KS Alarm Rate | Per-Column TVD FPR |
|---:|---:|---:|---:|---:|
| 1 | 300 | `0.0000` | `0.0000` | `0.0000` |
| 10 | 300 | `0.0000` | `0.0000` | `0.0000` |
| 25 | 300 | `0.0000` | `0.0000` | `0.0000` |
| 10 | 1500 | `0.0000` | `0.0000` | `0.0000` |

Across all `4` regimes (`0/40`), combined KS + BH-FDR (`q < 0.05`) and TVD (`>= 0.20`) maintained `0%` null false alarms while preserving power against genuine shift (separately measured in [`BENCHMARKS.md`](../BENCHMARKS.md)).
