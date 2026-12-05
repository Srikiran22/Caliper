# ADR-002: Pipeline-encapsulated preprocessing and out-of-fold threshold tuning

## Status
Accepted

## Date
2026-11-16

## Context
Fitting imputers, scalers, or encoders before `train_test_split`, or tuning classification cutoffs against holdout targets, leaks test distribution statistics and inflates metrics. Users still need standalone transforms and interactive threshold inspection without retraining on every slider change.

## Decision
1. Partition target-filtered data first (`train_test_split`, stratified for IID classification when feasible, or `shuffle=False` chronological split when `time_series_cv=True`), then fit `ColumnTransformer` (`SimpleImputer` and `StandardScaler` for numeric; `SimpleImputer` and `OneHotEncoder(handle_unknown="ignore")` for categorical) inside the scikit-learn `Pipeline` per fold.
2. Fit `DummyClassifier(strategy="most_frequent")` or `DummyRegressor(strategy="mean")` on the same split for baseline comparison.
3. For binary classification, compute out-of-fold probabilities on `(X_train, y_train)` via `cross_val_predict(..., method="predict_proba")` so slider tuning (`0.05 <= threshold <= 0.95` via `evaluate_threshold_metrics`) evaluates validation metrics without reading `X_test`. Store `decision_threshold` and `positive_class` in saved bundles (`save_trained_model`) and apply them in `predict_with_model` and `generate_standalone_inference_code`.
4. Generate standalone Python CLI scripts (`predict_*.py`) that verify `.joblib.sig`, enforce expected feature columns, and run batch inference outside Streamlit.

## Alternatives considered

### Pre-split preprocessing before `train_test_split`
Wrapping global transforms before splitting takes less code, yet it leaks holdout mean, variance, median, and category frequencies into training folds. Rejected because it corrupts out-of-sample evaluation.

### Unbounded AutoML search (Optuna / TPOT)
Automated hyperparameter search can raise peak accuracy, yet unbounded CPU time stalls synchronous Streamlit requests and increases overfitting risk on small tables. Fixed linear and tree ensembles (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForest`, `GradientBoosting`, `LinearRegression`, `Ridge`) keep latency bounded.

## Consequences
- Metrics in `pages/ml.py` stay isolated from holdout leakage during training and threshold tuning.
- Interactive transforms on `pages/feature_engineering.py` (`workbench/data/feature_engineering.py`) still fit across the full active DataFrame; feeding globally scaled columns into Model Training leaks global statistics unless done inside the pipeline.
- When `time_series_cv=True`, `TimeSeriesSplit` lacks validation folds for the first block, so `cross_val_predict` fails and is caught (`oof_proba = None`), and validation threshold metrics stay unset.
- `predict_with_model` and exported CLI scripts run offline batch scoring rather than an HTTP serving daemon.

## Verification
- Modules: [workbench/ml/training.py](../../workbench/ml/training.py), [workbench/ml/evaluation.py](../../workbench/ml/evaluation.py), [workbench/ml/thresholds.py](../../workbench/ml/thresholds.py), [workbench/ml/inference.py](../../workbench/ml/inference.py), [workbench/ml/export.py](../../workbench/ml/export.py), [pages/ml.py](../../pages/ml.py), [pages/predict.py](../../pages/predict.py)
- Tests: [tests/test_ml_and_drift.py](../../tests/test_ml_and_drift.py), [tests/test_decision_threshold.py](../../tests/test_decision_threshold.py), [tests/test_workbench_ml_and_quality.py](../../tests/test_workbench_ml_and_quality.py), [tests/test_inference_script_generation.py](../../tests/test_inference_script_generation.py)
