# Statistical and machine learning methodology

## 1. Distribution drift checks (`utils/compare_logic.py`)

When comparing baseline $A$ against target $B$, each input is sampled deterministically to at most `COMPARE_MAX_ANALYSIS_ROWS = 50_000` rows (`utils/sampling.py::sample_for_analysis`).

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

## 2. Multicollinearity and Variance Inflation Factor (`utils/eda_logic.py`)

For each non-constant numeric predictor $X_j$ (requiring $\ge 2$ non-constant numeric columns), `calculate_vif()` fits OLS `LinearRegression` predicting $X_j$ from $X_{-j}$:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

Guards:
- Uses complete-case rows when `len(clean_data) >= len(vif_candidates) + 1`; otherwise imputes column means (then `0.0`) to avoid singular sample loss.
- Clips $R_j^2 \in [0.0, 1.0]$ and caps `VIF` at `999.99` when $1 - R_j^2 \le 10^{-6}$.
- Bands are Low (`< 5`), Moderate (`5 to 10`), and High (`>= 10`).

## 3. Outlier and distribution diagnostics (`utils/eda_logic.py`)

Evaluated per numeric column with $\ge 4$ non-null observations (`detect_tukey_outliers`, `compute_outlier_summary`):

- Tukey IQR fences compute $\text{IQR} = Q_3 - Q_1$, $\text{Lower} = Q_1 - k \cdot \text{IQR}$, and $\text{Upper} = Q_3 + k \cdot \text{IQR}$, with UI multiplier $k \in \{1.5, 2.0, 2.5, 3.0\}$.
- When sample std $s > 10^{-9}$ (`compute_outlier_summary`) or $s > 0$ (`detect_tukey_outliers`), counts $|(x_i - \bar{x})/s| \ge 3.0$ via `scipy.stats.zscore`. Shape labels use `scipy.stats.skew` and excess `scipy.stats.kurtosis`:
  - `skew > 1.0`: `Right-skewed (positive tail)`
  - `skew < -1.0`: `Left-skewed (negative tail)`
  - `kurt > 2.0`: `Heavy-tailed (Leptokurtic)`
  - `kurt < -1.0`: `Light-tailed (Platykurtic)`
  - Otherwise: `Symmetric / Normal-like`

Because Z-scores assume approximate symmetry, skewed distributions are better checked with non-parametric Tukey IQR fences.

## 4. Data hygiene index (`utils/quality.py`)

Both `pages/dashboard.py` and `utils/pdf/` call `quality_metrics()` so UI and PDF values match:

$$\text{Completeness} = \frac{\text{total\_cells} - \text{missing\_cells}}{\text{total\_cells}} \times 100, \quad \text{Uniqueness} = \frac{\text{rows} - \text{duplicate\_rows}}{\text{rows}} \times 100$$

$$\text{Index} = \frac{\text{Completeness} + \text{Uniqueness}}{2}$$

This measures completeness and exact-row uniqueness only; it does not check semantic correctness.

## 5. Leak-free modeling and cross-validation (`utils/ml/`)

`train_and_evaluate_model()` supports `Logistic Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting` for classification, and `Linear Regression`, `Ridge Regression`, `Random Forest`, and `Gradient Boosting` for regression.

Guarantees:
1. Forbids the target column in `feature_cols` (`ValueError`); `pages/ml.py` deselects ID-like columns (`is_likely_id_column`) by default.
2. `train_test_split` partitions $(X_{\text{train}}, y_{\text{train}})$ and untouched holdout $(X_{\text{test}}, y_{\text{test}})$ first (stratified for IID classification when feasible; `shuffle=False` chronological split when `time_series_cv=True`).
3. `ColumnTransformer` fits `SimpleImputer(strategy="median")` + `StandardScaler()` on numeric features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` on categorical features inside the `Pipeline` per fold.
4. Fits `DummyClassifier(strategy="most_frequent")` or `DummyRegressor(strategy="mean")` on the identical split.
5. Runs up to 5-fold CV (`TimeSeriesSplit`, `StratifiedKFold`, or `KFold`) on $(X_{\text{train}}, y_{\text{train}})$. For `Random Forest` and `Gradient Boosting` above $10{,}000$ training rows, CV subsamples to $10{,}000$ rows (`cv_sampled = True`) to keep latency bounded.

Interactive transforms in `pages/feature_engineering.py` (`utils/feature_engineering.py`) fit on the active DataFrame globally. For unbiased evaluation, train on raw columns so learned transforms stay isolated inside CV folds.

## 6. Decision threshold optimization (`utils/ml/`)

For binary classification (`len(classes) == 2`), `pages/ml.py` exposes probability cutoff $\theta \in [0.05, 0.95]$ (step $0.05$):

$$\hat{y}_\theta = \begin{cases} \text{positive\_class} & \text{if } P(y = \text{positive\_class} \mid \mathbf{x}) \ge \theta \\ \text{negative\_class} & \text{otherwise} \end{cases}$$

### 6.1 Out-of-fold tuning and limitation

`cross_val_predict(pipe, X_cv, y_cv, cv=cv, method="predict_proba")` computes out-of-fold validation probabilities (`y_val_proba`) on non-temporal CV splits (`<= 10,000` rows for tree ensembles). When `time_series_cv=True`, `_collect_expanding_oof_proba()` collects expanding-window probabilities strictly on valid future `TimeSeriesSplit` validation windows and surfaces a visible warning noting skipped initial/single-class windows. Interactive slider tuning evaluates `val_metrics` via `evaluate_threshold_metrics()` without touching `X_test`. If all validation folds lack target class diversity or OOF probabilities fail, `val_metrics` stays unset and the threshold slider is disabled with a visible warning. Holdout scores update only when explicitly applied.

### 6.2 Vectorized metric recalculation

`evaluate_threshold_metrics()` recomputes Accuracy, weighted Precision/Recall/F1, Macro F1, positive-class Precision/Recall/F1, Confusion Matrix, and Matthews Correlation Coefficient (MCC) without refitting:

$$\text{MCC} = \frac{\text{TP} \cdot \text{TN} - \text{FP} \cdot \text{FN}}{\sqrt{(\text{TP} + \text{FP})(\text{TP} + \text{FN})(\text{TN} + \text{FP})(\text{TN} + \text{FN})}}$$

The chosen `decision_threshold` and `positive_class` persist in the signed bundle and apply in `predict_with_model()` and exported CLI scripts.

## 7. Cryptographic model integrity (`utils/model_security.py`)

Because `joblib` wraps `pickle`, untrusted `.joblib` files risk arbitrary code execution. `save_trained_model()` and `load_trained_model()` enforce:
1. Path containment in `MODELS_DIR` (`Models/`) and a `100 MB` file cap (`MAX_MODEL_FILE_SIZE`).
2. Atomic `0o600` creation of a 32-byte key (`Models/.model_signing_key`) via `os.open(..., os.O_CREAT | O_EXCL)`.
3. Sidecar `.joblib.sig` JSON storing the `HMAC-SHA256` hex digest over artifact bytes and filename.
4. In-memory read and constant-time `hmac.compare_digest` verification before `joblib.load(io.BytesIO(content))`.
