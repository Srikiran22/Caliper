# Statistical and machine learning methodology

## 1. Distribution drift checks (`workbench/data/drift.py`)

This section describes the Workbench interactive comparison engine (`workbench/data/drift.py`). The headless SDK (`caliper.drift`) extends this with **joint cross-family Benjamini-Hochberg FDR control** across KS, TVD, missingness, and unseen-category tests plus a Good-Turing finite-reference unseen-mass allowance (see Section 10 and [Statistical Validation](explanation/statistical-validation.md)).

Baseline $A$ and target $B$ are deterministically sampled up to `COMPARE_MAX_ANALYSIS_ROWS = 50_000` rows (`sample_for_analysis`).

### 1.1 Two-sample Kolmogorov-Smirnov test

For shared numeric columns (non-boolean) with $\ge 10$ finite values in both $A$ and $B$, `scipy.stats.ks_2samp` tests $H_0: F_1(x) = F_2(x)$:

$$D = \sup_x |F_{1,n_1}(x) - F_{2,n_2}(x)|$$

### 1.2 Benjamini-Hochberg false discovery rate control

`benjamini_hochberg_correction()` adjusts all KS $p$-values jointly with backward monotonicity:

1. Sort raw $p$-values ascending: $P_{(1)} \le \dots \le P_{(m)}$.
2. Walk backward $i = m \dots 1$: $q_{(i)} = \min\left(1.0,\; \min\left(q_{(i+1)},\; \frac{m}{i} P_{(i)}\right)\right)$.

Numeric drift is flagged when $q < 0.05$.

### 1.3 Total variation distance (categorical features)

For non-numeric columns (or numeric columns without finite means) with $\ge 10$ non-null values in both $A$ and $B$, over category union $\Omega$:

$$\text{TVD}(P, Q) = \frac{1}{2} \sum_{x \in \Omega} |P(x) - Q(x)| \in [0, 1]$$

Categorical drift is flagged at $\text{TVD} \ge 0.20$.

### 1.4 Complementary summary flags

`column_drift_rows()` also flags dtype mismatches, missingness shifts $\ge 10.0$ pp, mean shifts exceeding $\pm 10.0\%$ when $|\mu_A| > 10^{-12}$ (or $|\Delta\mu| \ge 10^{-6}$ near zero), and std ratios $\ge 1.5$ or $\le 0.67$ (or $\sigma_B > 0.01$ when $\sigma_A \le 10^{-12}$). These measure marginal shift $P(X)$, not conditional concept drift $P(Y \mid X)$.

## 2. Multicollinearity and Variance Inflation Factor (`workbench/data/eda.py`)

For each non-constant numeric predictor $X_j$ ($\ge 2$ candidates), `calculate_vif()` fits OLS predicting $X_j$ from $X_{-j}$:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

Uses complete-case rows when `len >= n_features + 1` (else imputes column means, then `0.0`), clips $R_j^2 \in [0, 1]$, and caps at `999.99` when $1 - R_j^2 \le 10^{-6}$. Bands: Low (`< 5`), Moderate (`5–10`), High (`>= 10`).

## 3. Outlier diagnostics (`workbench/data/eda.py`)

Evaluated per numeric column with $\ge 4$ non-null values (`detect_tukey_outliers`, `compute_outlier_summary`):

* **Tukey IQR fences:** $[Q_1 - k \cdot \text{IQR},\; Q_3 + k \cdot \text{IQR}]$ with $k \in \{1.5, 2.0, 2.5, 3.0\}$.
* **Z-score & shape:** Counts $|(x_i - \bar{x})/s| \ge 3.0$ (`s > 1e-9` or `s > 0`), and labels distribution shape using `skew > 1.0` (`Right-skewed`), `skew < -1.0` (`Left-skewed`), excess `kurt > 2.0` (`Heavy-tailed`), `kurt < -1.0` (`Light-tailed`), or `Symmetric / Normal-like`. Use Tukey IQR fences when skewed.

## 4. Data hygiene index (`workbench/data/quality.py`)

Shared by `pages/dashboard.py` and `workbench/pdf/` via `quality_metrics()`:

$$\text{Index} = \frac{\text{Completeness} + \text{Uniqueness}}{2}, \quad \text{Completeness} = \frac{\text{cells} - \text{missing}}{\text{cells}} \times 100, \quad \text{Uniqueness} = \frac{\text{rows} - \text{duplicates}}{\text{rows}} \times 100$$

## 5. Leak-free modeling and cross-validation (`workbench/ml/`)

`train_and_evaluate_model()` trains 4 classifiers (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`) and 4 regressors (`Linear Regression`, `Ridge Regression`, `Random Forest`, `Gradient Boosting`):

1. Blocks target leakage (`target_col` in `feature_cols` raises `ValueError`); `pages/ml.py` excludes ID-like columns by default.
2. Splits holdout $(X_{\text{test}}, y_{\text{test}})$ first (stratified when feasible, or chronological `shuffle=False` when `time_series_cv=True`).
3. Fits `ColumnTransformer` (`SimpleImputer` + `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")`) strictly per training fold alongside a `Dummy` baseline.
4. Runs up to 5-fold CV (`TimeSeriesSplit`, `StratifiedKFold`, `KFold`), subsampling CV to `10,000` rows (`cv_sampled = True`) for tree ensembles above `10,000` rows.

## 6. Decision threshold optimization (`workbench/ml/`)

For binary classification, `pages/ml.py` tunes probability cutoff $\theta \in [0.05, 0.95]$ (`step = 0.05`) using out-of-fold probabilities (`cross_val_predict`, or `_collect_expanding_oof_proba()` on valid future `TimeSeriesSplit` windows) without touching $X_{\text{test}}$. `evaluate_threshold_metrics()` recomputes Accuracy, Precision/Recall/F1, Confusion Matrix, and Matthews Correlation Coefficient (MCC) without refitting; `decision_threshold` and `positive_class` persist into signed artifacts and standalone CLI exports.

## 7. Cryptographic model integrity (`src/caliper/bundle/` & `workbench/security/`)

Release bundles (`caliper.bundle`) verify canonical RFC 8785 `manifest.json` bytes with Ed25519 against an external pinned keyring (`trusted-keys.json`), enforce size/path bounds and SHA-256 hashes, and pass the single verified buffer to `joblib.load(io.BytesIO(...))` (`load_model()` rejects unbundled files unless `trusted=True`). Local workbench saves (`Models/`) enforce `MODELS_DIR` containment, `100 MB` size limits, atomic `0o600` `.model_signing_key` creation, and `hmac.compare_digest` verification over `.joblib.sig`.

## 8. Audit v2 checks and sufficiency (`src/caliper/audit/`)

Checks return `CheckResult` (`PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, `ERROR`), `sufficient_evidence`, and structured `evidence`:

* **Duplicate & conflicting labels (`check_exact_duplicate_overlap`, `check_conflicting_labels`):** Hash canonicalized feature rows in `25,000`-row chunks via 16-byte `BLAKE2b` (`fingerprint_version = "1"`, distinguishing nulls, booleans vs integers, normalized numeric equality `1 == 1.0`, `-0.0 == 0.0`, and optional `normalize_strings`).
* **Group & temporal checks (`check_group_leakage`, `check_temporal_leakage`):** Canonicalize group IDs across splits and `--folds`; normalize timestamps to UTC, reject bool/non-finite times, catch ties (`train == test_min`), and enforce `min_time_gap`, `--prediction-time-col`, and `--label-end-col`.
* **Contracts, proxies & schema (`check_feature_contract`, `check_target_proxy`, `check_schema_novelty`):** Enforce forbidden columns (`FAIL`), screen univariate AUC/$R^2$/MI/missingness association on training data (`WARN`), and flag schema/dtype/unseen-category shifts (`WARN`).

| Check | Insufficient Evidence Condition | Outcome |
|---|---|---|
| `group_leakage` | Missing `--group-col` or 0 non-null values | `SKIPPED`, `sufficient_evidence = false` |
| `temporal_leakage` | Missing `--time-col` or 0 non-null values | `SKIPPED`, `sufficient_evidence = false` |
| `target_proxy` | Missing `--target-col`, $< 20$ rows, $< 2$ target values, or 0 candidate features | `SKIPPED`, `sufficient_evidence = false` |
| `group_leakage` / `temporal_leakage` | Null rate $> 50\%$ (`max_null_rate`) without leakage | `WARN` with recorded null rates |

## 9. Evaluation, calibration, slices, and optimism (`src/caliper/evaluation/`)

* **Cross-fitting (`splitting/crossfit.py`):** Supports IID, stratified, group/stratified-group, and chronological `TimeSeriesSplit`; skips degenerate folds and scores only reached `oof_indices`.
* **Calibration (`calibration.py`):** Fits `CalibratedClassifierCV` (`sigmoid`/`isotonic`) inside outer-train folds; reports uniform/quantile ECE, `adaptive_ece`, `debiased_rms_ce`, analytical null noise floor `expected_null_ece_noise`, and `finite_sample_reliable`. Underpowered holdouts (`< 5` positives/negatives or `expected_null_ece_noise >= max_ece`) emit `SKIPPED` (`INCONCLUSIVE`).
* **Worst slices (`slices.py`):** Evaluates bounded depth $\le 2$ subgroups passing `min_slice_rows`, `min_slice_fraction`, minority counts, and $\ge 4$ clusters (when grouped); applies Westfall-Young max-T FWER CIs (`fwer_adjusted = True`) for $K > 1$ slices and triggers `FAIL` only when `CI_low > 0`.
* **Optimism gaps (`optimism.py`):** Pairs naive random vs. group or equal-pool chronological splits (`student_t` CI for groups; Bartlett + moving-average overlap-adjusted `overlap_hac_t` CI for overlapping time windows). Fewer than `2` completed repeats emit `INCONCLUSIVE`.

## 10. Evidence-first distribution drift (`src/caliper/drift/`)

Pools numeric KS, categorical $\chi^2$, unseen-category binomial tests, and missingness $z$-tests into one joint Benjamini-Hochberg FDR queue (`fdr_alpha = 0.05`) alongside Wasserstein-1/IQR and TVD magnitude metrics, reusable JSON profiles (`--profile`), and non-blocking `WARN` defaults unless `fail_on_drift = true` or `critical_features` triggers. See [Drift Methodology](explanation/drift-methodology.md) and [Configuration Reference](reference/configuration.md).
