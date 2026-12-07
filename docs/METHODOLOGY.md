# Statistical and machine learning methodology

## 1. Distribution drift checks (`workbench/data/drift.py` & `caliper.drift`)

When comparing baseline $A$ against target $B$, each input is sampled deterministically to at most `COMPARE_MAX_ANALYSIS_ROWS = 50_000` rows (`workbench/data/sampling.py::sample_for_analysis`).

### 1.1 Two-sample Kolmogorov-Smirnov test

For shared continuous numeric columns (excluding booleans) with $\ge 10$ finite non-null observations in both $A$ and $B$, `scipy.stats.ks_2samp` tests $H_0: F_1(x) = F_2(x)$ vs. $H_1: F_1(x) \neq F_2(x)$:

$$D = \sup_x |F_{1,n_1}(x) - F_{2,n_2}(x)|$$

### 1.2 Benjamini-Hochberg false discovery rate control

Checking raw $p$-values across $m$ numeric columns inflates false positives. `benjamini_hochberg_correction()` adjusts all KS $p$-values together with backward monotonicity:

1. Sort raw $p$-values ascending: $P_{(1)} \le P_{(2)} \le \dots \le P_{(m)}$.
2. Walk backward from $i = m$ to $1$:
   $$q_{(i)} = \min\left(1.0,\; \min\left(q_{(i+1)},\; \frac{m}{i} P_{(i)}\right)\right)$$
3. Round to 4 decimal places and restore column order.

`column_drift_rows()` flags numeric drift when $q < 0.05$. For $m = 1$, $q = P_{(1)}$, keeping the same $0.05$ cutoff.

### 1.3 Total variation distance for categorical features

For non-numeric columns (or numeric columns without finite means) with $\ge 10$ non-null values in both $A$ and $B$, TVD is computed over the union of observed categories $\Omega$:

$$\text{TVD}(P, Q) = \frac{1}{2} \sum_{x \in \Omega} |P(x) - Q(x)| \in [0, 1]$$

Categorical drift is flagged when $\text{TVD} \ge 0.20$.

### 1.4 Complementary summary flags

`column_drift_rows()` also flags:
- Dtype mismatch (`str(sa.dtype) != str(sb.dtype)`)
- Missingness shift ($|\text{miss}_B - \text{miss}_A| \ge 10.0$ percentage points)
- Mean shift where relative delta $(\mu_B - \mu_A) / |\mu_A| \times 100$ exceeds $\pm 10.0\%$ when $|\mu_A| > 10^{-12}$, or $|\mu_B - \mu_A| \ge 10^{-6}$ when $|\mu_A| \le 10^{-12}$
- Dispersion shift where std ratio $\sigma_B / \sigma_A \ge 1.5$ or $\le 0.67$ (or $\sigma_B > 0.01$ when $\sigma_A \le 10^{-12}$)

These checks measure marginal feature shift $P(X)$ and schema changes, not conditional concept drift $P(Y \mid X)$ or accuracy loss without ground-truth labels.

## 2. Multicollinearity and Variance Inflation Factor (`workbench/data/eda.py`)

For each non-constant numeric predictor $X_j$ (requiring $\ge 2$ non-constant numeric columns), `calculate_vif()` fits OLS `LinearRegression` predicting $X_j$ from $X_{-j}$:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

Guards:
- Uses complete-case rows when `len(clean_data) >= len(vif_candidates) + 1`; otherwise imputes column means (then `0.0`) to avoid singular sample loss.
- Clips $R_j^2 \in [0.0, 1.0]$ and caps `VIF` at `999.99` when $1 - R_j^2 \le 10^{-6}$.
- Bands are Low (`< 5`), Moderate (`5 to 10`), and High (`>= 10`).

## 3. Outlier and distribution diagnostics (`workbench/data/eda.py`)

Evaluated per numeric column with $\ge 4$ non-null observations (`detect_tukey_outliers`, `compute_outlier_summary`):

- Tukey IQR fences compute $\text{IQR} = Q_3 - Q_1$, $\text{Lower} = Q_1 - k \cdot \text{IQR}$, and $\text{Upper} = Q_3 + k \cdot \text{IQR}$, with UI multiplier $k \in \{1.5, 2.0, 2.5, 3.0\}$.
- When sample std $s > 10^{-9}$ (`compute_outlier_summary`) or $s > 0$ (`detect_tukey_outliers`), counts $|(x_i - \bar{x})/s| \ge 3.0$ via `scipy.stats.zscore`. Shape labels use `scipy.stats.skew` and excess `scipy.stats.kurtosis`:
  - `skew > 1.0`: `Right-skewed (positive tail)`
  - `skew < -1.0`: `Left-skewed (negative tail)`
  - `kurt > 2.0`: `Heavy-tailed (Leptokurtic)`
  - `kurt < -1.0`: `Light-tailed (Platykurtic)`
  - Otherwise: `Symmetric / Normal-like`

Because Z-scores assume approximate symmetry, skewed distributions are better checked with non-parametric Tukey IQR fences.

## 4. Data hygiene index (`workbench/data/quality.py`)

Both `pages/dashboard.py` and `workbench/pdf/` call `quality_metrics()` so UI and PDF values match:

$$\text{Completeness} = \frac{\text{total\_cells} - \text{missing\_cells}}{\text{total\_cells}} \times 100, \quad \text{Uniqueness} = \frac{\text{rows} - \text{duplicate\_rows}}{\text{rows}} \times 100$$

$$\text{Index} = \frac{\text{Completeness} + \text{Uniqueness}}{2}$$

This measures completeness and exact-row uniqueness only; it does not check semantic correctness.

## 5. Leak-free modeling and cross-validation (`workbench/ml/`)

`train_and_evaluate_model()` supports `Logistic Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting` for classification, and `Linear Regression`, `Ridge Regression`, `Random Forest`, and `Gradient Boosting` for regression.

Guarantees:
1. Forbids the target column in `feature_cols` (`ValueError`); `pages/ml.py` deselects ID-like columns (`is_likely_id_column`) by default.
2. `train_test_split` partitions $(X_{\text{train}}, y_{\text{train}})$ and untouched holdout $(X_{\text{test}}, y_{\text{test}})$ first (stratified for IID classification when feasible; `shuffle=False` chronological split when `time_series_cv=True`).
3. `ColumnTransformer` fits `SimpleImputer(strategy="median")` + `StandardScaler()` on numeric features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` on categorical features inside the `Pipeline` per fold.
4. Fits `DummyClassifier(strategy="most_frequent")` or `DummyRegressor(strategy="mean")` on the identical split.
5. Runs up to 5-fold CV (`TimeSeriesSplit`, `StratifiedKFold`, or `KFold`) on $(X_{\text{train}}, y_{\text{train}})$. For `Random Forest` and `Gradient Boosting` above $10{,}000$ training rows, CV subsamples to $10{,}000$ rows (`cv_sampled = True`) to keep latency bounded.

Interactive transforms in `pages/feature_engineering.py` (`workbench/data/feature_engineering.py`) fit on the active DataFrame globally. For unbiased evaluation, train on raw columns so learned transforms stay isolated inside CV folds.

## 6. Decision threshold optimization (`workbench/ml/`)

For binary classification (`len(classes) == 2`), `pages/ml.py` exposes probability cutoff $\theta \in [0.05, 0.95]$ (step $0.05$):

$$\hat{y}_\theta = \begin{cases} \text{positive\_class} & \text{if } P(y = \text{positive\_class} \mid \mathbf{x}) \ge \theta \\ \text{negative\_class} & \text{otherwise} \end{cases}$$

### 6.1 Out-of-fold tuning and limitation

`cross_val_predict(pipe, X_cv, y_cv, cv=cv, method="predict_proba")` computes out-of-fold validation probabilities (`y_val_proba`) on non-temporal CV splits (`<= 10,000` rows for tree ensembles). When `time_series_cv=True`, `_collect_expanding_oof_proba()` collects expanding-window probabilities strictly on valid future `TimeSeriesSplit` validation windows and surfaces a visible warning noting skipped initial/single-class windows. Interactive slider tuning evaluates `val_metrics` via `evaluate_threshold_metrics()` without touching `X_test`. If all validation folds lack target class diversity or OOF probabilities fail, `val_metrics` stays unset and the threshold slider is disabled with a visible warning. Holdout scores update only when explicitly applied.

### 6.2 Vectorized metric recalculation

`evaluate_threshold_metrics()` recomputes Accuracy, weighted Precision/Recall/F1, Macro F1, positive-class Precision/Recall/F1, Confusion Matrix, and Matthews Correlation Coefficient (MCC) without refitting:

$$\text{MCC} = \frac{\text{TP} \cdot \text{TN} - \text{FP} \cdot \text{FN}}{\sqrt{(\text{TP} + \text{FP})(\text{TP} + \text{FN})(\text{TN} + \text{FP})(\text{TN} + \text{FN})}}$$

The chosen `decision_threshold` and `positive_class` persist in the signed bundle and apply in `predict_with_model()` and exported CLI scripts.

## 7. Cryptographic model integrity (`src/caliper/bundle/` & `workbench/security/model_signing.py`)

Because `joblib` wraps `pickle`, untrusted `.joblib` files risk arbitrary code execution. Primary CLI/SDK release bundles (`caliper.bundle`) verify Ed25519 signatures against an external pinned keyring over canonical RFC 8785 `manifest.json` bytes, check exact SHA-256 digests and size bounds, and pass the single verified in-memory byte buffer to `joblib.load(io.BytesIO(...))` (`load_model()` fails closed on unbundled artifacts unless `trusted=True`). For local Streamlit workbench artifacts (`workbench/security/persistence.py`, `workbench/security/model_signing.py`), `save_trained_model()` and `load_trained_model()` enforce:
1. Path containment in `MODELS_DIR` (`Models/`) and a `100 MB` file cap (`MAX_MODEL_FILE_SIZE`).
2. Atomic `0o600` creation of a 32-byte key (`Models/.model_signing_key`) via private temp-file write + `fsync` + `os.link` (with `O_CREAT | O_EXCL` fallback).
3. Sidecar `.joblib.sig` JSON storing the `HMAC-SHA256` hex digest over artifact bytes and filename.
4. In-memory read and constant-time `hmac.compare_digest` verification before `joblib.load(io.BytesIO(content))`.

## 8. Audit v2 checks and evidence sufficiency (`src/caliper/audit/`)

Every check returns a `CheckResult` carrying `status` (`PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, `ERROR`), `sufficient_evidence`, and an `evidence` dictionary.

### 8.1 Canonical duplicate fingerprints (`fingerprint_version = "1"`)

`check_exact_duplicate_overlap()` and `check_conflicting_labels()` hash feature vectors in 25,000-row chunks using 16-byte `BLAKE2b` over sorted columns (excluding `target_col` and `id_col`):
- Null forms (`None`, `NaN`, `pd.NA`, `NaT`) map to a shared null tag.
- Booleans (`bool`/`np.bool_`) are tagged separately from numbers so `True != 1`.
- Integral numeric values (`1` and `1.0`, `-0.0` and `0.0`) normalize to identical canonical integer bytes.
- Strings are compared verbatim unless `normalize_strings=True` is requested.
- `check_conflicting_labels()` emits `WARN` when identical features carry different labels, or `FAIL` when `max_conflicting_label_rows` is explicitly exceeded.

### 8.2 Group, temporal, contract, proxy, and schema checks

- **Group leakage (`check_group_leakage`):** Canonicalizes group identifiers across numeric/string dtypes and checks both holdout splits and optional CV fold columns (`--folds`).
- **Temporal leakage (`check_temporal_leakage`):** Normalizes mixed timezones to UTC, rejects boolean or non-finite time columns, catches boundary ties (`train == test_min`) by default, and enforces duration embargoes (`min_time_gap`), prediction-time ordering (`--prediction-time-col`), and label windows (`--label-end-col`).
- **Feature contract (`check_feature_contract`):** Emits `FAIL` if any column declared in `[features].forbidden_columns` or `--exclude-cols` remains in active features, and `NOT_APPLICABLE` when none are declared.
- **Target-proxy and missingness screening (`check_target_proxy`):** Screens univariate AUC, $R^2$, mutual information, and missingness-indicator association on training data only (`WARN` by default; promoted to `FAIL` only via `audit.promote_warnings`).
- **Schema and category novelty (`check_schema_novelty`):** Flags missing/extra columns, dtype changes, missingness shifts $\ge 10\%$, and unseen non-entity/non-time categories (`WARN`).

### 8.3 Minimum sufficiency thresholds

| Check | Insufficient Evidence Condition | Outcome |
|---|---|---|
| `group_leakage` | No `--group-col` or 0 non-null values in train/test | `SKIPPED`, `sufficient_evidence = false` |
| `temporal_leakage` | No `--time-col` or 0 non-null values in train/test | `SKIPPED`, `sufficient_evidence = false` |
| `target_proxy` | No `--target-col`, $< 20$ non-null training rows, $< 2$ target values, or 0 candidate features | `SKIPPED`, `sufficient_evidence = false` |
| `group_leakage` / `temporal_leakage` | Null rate $> 50\%$ (`max_null_rate`) without leakage | `WARN` with null rates recorded |

## 9. Cross-fitted evaluation, calibration, worst-slice analysis, and optimism gaps (`src/caliper/evaluation/`)

1. **Unified cross-fitting (`src/caliper/splitting/crossfit.py`):** `collect_oof_predictions()` supports IID, stratified, group/stratified-group, and chronological `TimeSeriesSplit` folds. Folds lacking target class diversity are skipped, and `oof_indices` records only the row indices actually scored, never fabricating predictions for initial prefixes or skipped folds.
2. **Holdout isolation, calibration & finite-sample bias (`calibration.py`, `thresholds.py`):** Holdout data never enters CV, cross-fitted `CalibratedClassifierCV` (`sigmoid` or `isotonic` fitted strictly inside outer-train folds), or OOF decision threshold search. `compute_calibration_metrics()` supports configurable `binning` (`"uniform"` or `"quantile"` via `evaluation.calibration_binning`), reports `uniform_ece`, equal-mass `adaptive_ece`, `debiased_rms_ce` (Kumar et al. debiased L2 calibration error), analytical null L1 bias floor `expected_null_ece_noise`, `finite_sample_reliable`, and `non_empty_bins` / `sparse_bins` counts. When holdout positives $< 5$, negatives $< 5$, or `expected_null_ece_noise >= policy.max_ece`, `evaluate_calibration_gate()` emits `SKIPPED` (`sufficient_evidence = false`, yielding `INCONCLUSIVE` in strict release gates rather than noise-driven failures), and returns `NOT_APPLICABLE` for regression, multiclass targets, or estimators without `predict_proba()`.
3. **Bounded simultaneous worst-slice evaluation (`slices.py`):** Evaluates up to `max_slices` candidate subsets (depth $\le 2$, prioritizing pre-specified `slice_cols`, then categorical values and numeric quartiles) meeting $\max(\text{min\_slice\_rows}, \lceil \text{min\_slice\_fraction} \cdot N_{\text{holdout}} \rceil)$ plus positive/minority-class denominator sufficiency checks (and $\ge 4$ distinct clusters when `groups` are passed). When $K > 1$ candidate slices are evaluated, Studentized **Westfall-Young max-T** critical values (`fwer_adjusted = True`) control family-wise Type-I error simultaneously across all slices, with finite-cluster $t_{G_s - 1}$ / $\sqrt{G_s/(G_s-1)}$ variance scaling when holdout `groups` are present. `worst_slice` emits `FAIL` against `max_worst_slice_gap` only when its simultaneous CI excludes zero ($\text{CI}_{\text{low}} > 0$).
4. **Optimism-gap quantification (`optimism.py`):** `caliper compare-splits` evaluates the same estimator across $R$ paired random splits vs. group-disjoint or rolling chronological splits (`strategy="time"` samples both naive random and chronological splits from the same `[0, end_pos)` prefix pool with matching train/test row counts). Non-overlapping group splits report standard 95% Student-$t$ intervals (`ci_method="student_t"`), while overlapping sliding time windows combine Bartlett positive ACF with lag-wise moving-average overlap lower bounds $\max(0, 1 - k(1-f))$ and correlated sample-variance bias correction (`ci_method="overlap_hac_t"`, recording `window_overlap_fraction` and `effective_sample_size`). Insufficient completed repeats (`< 2`) fail closed as `INCONCLUSIVE` (`exit_code = 1`).

## 10. Evidence-first distribution drift (`src/caliper/drift/`)

1. **Numeric & missingness significance vs. practical magnitude:** Numeric features run two-sample Kolmogorov-Smirnov tests (`ks_stat`) adjusted with Benjamini-Hochberg FDR (`ks_qvalue`, default $\alpha = 0.05$) paired with Wasserstein-1 distance normalized by reference IQR and sample sizes (`ref_non_null`, `current_non_null`). Missingness shifts (`|miss_shift| >= max_missingness_shift`) require BH-FDR significance from two-proportion $z$-tests (`missingness_qvalue < fdr_alpha`) above `min_samples_for_significance`. When reference $\text{IQR} = 0$, normalized Wasserstein is explicitly reported as `undefined` without dividing by an artificial epsilon.
2. **Categorical shift & novelty:** Categorical features report Total Variation Distance ($\text{TVD} = \frac{1}{2}\sum |p_{\text{ref}} - p_{\text{cur}}|$) gated on Pearson $\chi^2$ homogeneity BH-FDR significance (`tvd_qvalue < fdr_alpha`), alongside unseen-category rates gated via exact one-sided binomial excess tests (`unseen_pvalue < fdr_alpha`, preserving strict zero-tolerance when `max_unseen_category_rate == 0.0`).
3. **Reference profiles (`--save-profile` / `--profile`):** Reference quantile grids (201 quantiles), IQRs, missingness rates, and category frequency maps serialize to JSON for offline reuse without raw reference rows.
4. **Honest decision semantics & separated controls:** Drift findings emit `WARN` (`decision = "APPROVED"`, exit code `0`) under default policy unless `drift.fail_on_drift = true` or a column listed in `drift.critical_features` shifts. When ground-truth labels are absent, the report states explicitly that model accuracy impact is unknown. Benchmarks separate IID no-shift statistical false alarms (`N1_iid_no_shift`) from clean grouped/chronological split variance (`N2_grouped_temporal_clean_split`).
