# ADR-002: Pipeline-Encapsulated Preprocessing and Out-of-Fold Threshold Tuning

## Status
Accepted

## Date
2026-11-16

## Context
Fitting imputers, scalers, or encoders before `train_test_split`, or tuning classification cutoffs against holdout targets, leaks test distribution statistics and inflates metrics. Interactive exploration still benefits from standalone transforms and threshold inspection without retraining per slider change.

## Decision
1. **Pipeline encapsulation (`utils/ml/`):** Partition target-filtered data first (`train_test_split`, stratified for IID classification when feasible, or `shuffle=False` chronological split when `time_series_cv=True`), then fit `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical) strictly inside the scikit-learn `Pipeline` on training folds.
2. **Naive baselines:** Fit `DummyClassifier(strategy="most_frequent")` or `DummyRegressor(strategy="mean")` on the identical split for baseline comparison.
3. **Out-of-fold threshold tuning:** For binary classification, compute out-of-fold probabilities on `(X_train, y_train)` via `cross_val_predict(..., method="predict_proba")` so slider tuning (`0.05 <= threshold <= 0.95` via `evaluate_threshold_metrics`) evaluates validation metrics without touching `X_test`. Persist `decision_threshold` and `positive_class` in saved bundles (`save_trained_model`) and enforce them in `predict_with_model` and `generate_standalone_inference_code`.
4. **Standalone CLI export:** Synthesize self-contained Python scripts (`predict_*.py`) that verify `.joblib.sig`, enforce feature columns, and run batch inference outside Streamlit.

## Alternatives Considered

### Pre-Split Preprocessing Before `train_test_split`
- Pros: Simpler estimator wrappers.
- Cons: Leaks holdout mean, variance, median, and category frequencies into training.
- Rejected: Invalidates out-of-sample evaluation.

### Unbounded AutoML Search (Optuna / TPOT)
- Pros: Potentially higher peak benchmark accuracy.
- Cons: Unbounded CPU time in synchronous Streamlit requests and higher overfitting risk on small tabular sets.
- Rejected: Fixed linear and tree ensembles (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForest`, `GradientBoosting`, `LinearRegression`, `Ridge`) keep latency predictable.

## Consequences
- Metrics in `pages/ml.py` remain free of pipeline preprocessing leakage.
- **Known boundary:** Interactive transforms on `pages/feature_engineering.py` (`utils/feature_engineering.py`) fit on the full active DataFrame; feeding learned transforms (e.g., `StandardScaler`) into `Model Studio` leaks global statistics unless performed inside the pipeline.
- **Known limitation:** With `time_series_cv=True`, `TimeSeriesSplit` lacks validation folds for the initial training block; `cross_val_predict` fails and is caught (`oof_proba = None`), leaving validation threshold metrics unset.
- **Known limitation:** `predict_with_model` and exported CLI scripts target batch scoring rather than an HTTP serving daemon.

## Verification
- **Implementing modules:** [utils/ml/training.py](../../utils/ml/training.py), [utils/ml/evaluation.py](../../utils/ml/evaluation.py), [utils/ml/thresholds.py](../../utils/ml/thresholds.py), [utils/ml/inference.py](../../utils/ml/inference.py), [utils/ml/export.py](../../utils/ml/export.py), [pages/ml.py](../../pages/ml.py), [pages/predict.py](../../pages/predict.py)
- **Enforcing tests:** [tests/test_ml_and_drift.py](../../tests/test_ml_and_drift.py), [tests/test_decision_threshold.py](../../tests/test_decision_threshold.py), [tests/test_core_pipeline.py](../../tests/test_core_pipeline.py), [tests/test_inference_script_generation.py](../../tests/test_inference_script_generation.py)
