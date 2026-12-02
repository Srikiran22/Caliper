"""Leak-free scikit-learn pipeline construction and model training."""

from __future__ import annotations

import datetime
from math import ceil
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.logsys import get_logger, timed_operation
from utils.ml.contracts import ML_MAX_TRAIN_CELLS, resolve_ml_limit
from utils.ml.evaluation import (
    evaluate_classification,
    evaluate_regression,
)
from utils.ml.features import _datetime_to_epoch, _non_finite_columns, extract_feature_schema
from utils.ml.importances import extract_feature_importances, extract_hyperparameters

logger = get_logger("ML")


def _validate_training_inputs(
    df: pd.DataFrame | None,
    target_col: str,
    feature_cols: list[str],
    problem_type: str,
) -> pd.DataFrame:
    """Validate training arguments and return rows with a non-missing target."""
    if problem_type not in {"Classification", "Regression"}:
        raise ValueError("Problem type must be either Classification or Regression.")
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")
    if not feature_cols:
        raise ValueError("Select at least one input feature.")
    if target_col in feature_cols:
        raise ValueError(
            f"Target column '{target_col}' cannot be included in feature columns (prevents target leakage)."
        )
    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Feature columns not found: {', '.join(missing_features)}")

    clean_df = df.dropna(subset=[target_col]).copy()
    if len(clean_df) < 4:
        raise ValueError("At least 4 rows with a non-missing target are required for model training and evaluation.")
    return clean_df


def _build_temporal_warning(df: pd.DataFrame | None, time_series_cv: bool) -> str | None:
    """Warn when datetime columns or DatetimeIndex are present without TimeSeriesSplit."""
    if df is None:
        return None
    has_temporal = isinstance(df.index, pd.DatetimeIndex) or any(
        pd.api.types.is_datetime64_any_dtype(df[col]) for col in df.columns
    )
    if has_temporal and not time_series_cv:
        return (
            "Temporal data detected: The dataset contains datetime features or a DatetimeIndex. "
            "Standard shuffled cross-validation assumes independent and identically distributed (I.I.D.) "
            "observations and may produce overly optimistic estimates due to temporal autocorrelation. "
            "Consider enabling TimeSeriesSplit."
        )
    return None


def _sort_chronologically(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows chronologically when TimeSeriesSplit is enabled."""
    datetime_cols = [col for col in clean_df.columns if pd.api.types.is_datetime64_any_dtype(clean_df[col])]
    if isinstance(clean_df.index, pd.DatetimeIndex):
        return clean_df.sort_index(kind="mergesort")
    if datetime_cols:
        return clean_df.sort_values(by=datetime_cols[0], kind="mergesort")
    return clean_df


def _prepare_target(
    clean_df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    test_size: float,
) -> pd.Series:
    """Validate and coerce the target series for classification or regression."""
    if problem_type == "Regression":
        y = pd.to_numeric(clean_df[target_col], errors="coerce")
        if y.isna().any():
            raise ValueError("Regression targets must contain only numeric values.")
        if not np.isfinite(y).all():
            raise ValueError(
                f"Regression target '{target_col}' contains infinity or overflow-sized values."
            )
        if ceil(len(clean_df) * test_size) < 2:
            raise ValueError("Regression needs at least two test rows. Increase the dataset size or test split.")
        return y

    raw_y = clean_df[target_col]
    try:
        num_y = pd.to_numeric(raw_y, errors="raise")
        y = num_y.astype(int) if (num_y % 1 == 0).all() else raw_y.astype(str)
    except Exception:
        y = raw_y.astype(str)

    class_counts = y.value_counts()
    if class_counts.size < 2:
        raise ValueError("Classification requires at least two target classes.")
    if class_counts.min() < 2:
        raise ValueError("Each classification target class needs at least two rows.")
    return y


def _enforce_encoded_cell_limit(
    clean_df: pd.DataFrame,
    X: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    """Block dense one-hot encoding matrices that exceed ML_MAX_TRAIN_CELLS."""
    estimated_encoded_columns = len(numeric_features) + sum(
        max(int(X[col].nunique(dropna=True)), 1) for col in categorical_features
    )
    max_cells = resolve_ml_limit("ML_MAX_TRAIN_CELLS", ML_MAX_TRAIN_CELLS)
    if len(clean_df) * estimated_encoded_columns > max_cells:
        high_card = [col for col in categorical_features if X[col].nunique(dropna=True) > 50]
        hint = f" (high-cardinality features: {', '.join(high_card)})" if high_card else ""
        raise ValueError(
            f"Training on {len(clean_df):,} rows with estimated {estimated_encoded_columns:,} "
            f"encoded features ({len(clean_df) * estimated_encoded_columns:,} cells) exceeds the "
            f"{max_cells:,}-cell safety limit{hint}. One-hot encoding would risk memory "
            "exhaustion. Sample the dataset, reduce features, or drop high-cardinality categories."
        )


def _split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
    test_size: float,
    random_state: int,
    time_series_cv: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, bool, str | None]:
    """Split features and target into train/test partitions with safe stratification fallback."""
    if time_series_cv:
        split_kwargs: dict[str, Any] = {"test_size": test_size, "shuffle": False}
    else:
        split_kwargs = {"test_size": test_size, "random_state": random_state}

    stratified_requested = False
    stratified_succeeded = False
    stratified_warning: str | None = None

    if problem_type == "Classification" and not time_series_cv:
        class_counts = y.value_counts()
        test_rows = ceil(len(X) * test_size)
        train_rows = len(X) - test_rows
        if class_counts.min() >= 2 and class_counts.size <= test_rows and class_counts.size <= train_rows:
            split_kwargs["stratify"] = y
            stratified_requested = True
        else:
            stratified_warning = (
                f"Stratification skipped: min class count={class_counts.min()} (needs >= 2), "
                f"classes={class_counts.size}, test_rows={test_rows}, train_rows={train_rows}."
            )

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)
        if stratified_requested:
            stratified_succeeded = True
    except ValueError as split_err:
        logger.warning("Stratified split failed (%s); falling back to unstratified split", split_err)
        split_kwargs.pop("stratify", None)
        stratified_warning = f"Stratification failed ({split_err}); used random unstratified split."
        X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)

    return X_train, X_test, y_train, y_test, stratified_succeeded, stratified_warning


def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build fold-isolated preprocessing for numeric and categorical predictors."""
    num_tf = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_tf = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)])

    transformers = []
    if numeric_features:
        transformers.append(("num", num_tf, numeric_features))
    if categorical_features:
        transformers.append(("cat", cat_tf, categorical_features))
    if not transformers:
        raise ValueError("No usable input features were found after type detection.")
    return ColumnTransformer(transformers=transformers)


def _build_estimator(problem_type: str, model_name: str, random_state: int) -> tuple[str, Any]:
    """Instantiate the configured scikit-learn classifier or regressor."""
    if problem_type == "Classification":
        classifiers = {
            "Random Forest": lambda: RandomForestClassifier(
                n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=random_state, class_weight="balanced"
            ),
            "Decision Tree": lambda: DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
            "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=random_state),
            "Logistic Regression": lambda: LogisticRegression(
                max_iter=1000, random_state=random_state, class_weight="balanced"
            ),
            "Default": lambda: LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced"),
        }
        factory = classifiers.get(model_name)
        if factory is None:
            raise ValueError(
                f"Unsupported classification model: '{model_name}'. "
                "Choose from Random Forest, Decision Tree, Gradient Boosting, or Logistic Regression."
            )
        return "classifier", factory()

    regressors = {
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=random_state
        ),
        "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=random_state),
        "Ridge Regression": lambda: Ridge(),
        "Linear Regression": lambda: LinearRegression(),
        "Default": lambda: LinearRegression(),
    }
    factory = regressors.get(model_name)
    if factory is None:
        raise ValueError(
            f"Unsupported regression model: '{model_name}'. "
            "Choose from Random Forest, Gradient Boosting, Ridge Regression, or Linear Regression."
        )
    return "regressor", factory()


def train_and_evaluate_model(
    df: pd.DataFrame | None,
    target_col: str,
    feature_cols: list[str],
    model_name: str,
    problem_type: Literal["Classification", "Regression"] | str,
    test_size: float = 0.2,
    random_state: int = 42,
    time_series_cv: bool = False,
) -> dict[str, Any]:
    """Train a leak-free scikit-learn pipeline and evaluate on holdout + training CV."""
    with timed_operation(
        logger,
        "model_training",
        problem_type=problem_type,
        algorithm=model_name,
        input_rows=len(df) if df is not None else 0,
        feature_count=len(feature_cols),
    ) as op_fields:
        clean_df = _validate_training_inputs(df, target_col, feature_cols, problem_type)
        temporal_warning = _build_temporal_warning(df, time_series_cv)
        if time_series_cv:
            clean_df = _sort_chronologically(clean_df)

        y = _prepare_target(clean_df, target_col, problem_type, test_size)
        X = clean_df[feature_cols].copy()
        _datetime_to_epoch(X)

        bad_features = _non_finite_columns(X, feature_cols)
        if bad_features:
            raise ValueError(
                "Feature columns contain infinity or overflow-sized values: "
                f"{', '.join(bad_features)}. Clean or clip these columns before training."
            )

        numeric_features = [col for col in feature_cols if pd.api.types.is_numeric_dtype(X[col])]
        categorical_features = [col for col in feature_cols if col not in numeric_features]
        _enforce_encoded_cell_limit(clean_df, X, numeric_features, categorical_features)

        X_train, X_test, y_train, y_test, stratified_succeeded, stratified_warning = _split_train_test(
            X, y, problem_type, test_size, random_state, time_series_cv
        )

        preprocessor = _build_preprocessor(numeric_features, categorical_features)
        step_name, estimator = _build_estimator(problem_type, model_name, random_state)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), (step_name, estimator)])

        if problem_type == "Classification":
            res = evaluate_classification(
                pipe,
                preprocessor,
                X_train,
                X_test,
                y_train,
                y_test,
                model_name=model_name,
                target_col=target_col,
                feature_cols=feature_cols,
                test_size=test_size,
                random_state=random_state,
                time_series_cv=time_series_cv,
                temporal_warning=temporal_warning,
                stratified_succeeded=stratified_succeeded,
                stratified_warning=stratified_warning,
            )
        else:
            y_train_num = pd.to_numeric(y_train, errors="raise")
            y_test_num = pd.to_numeric(y_test, errors="raise")
            res = evaluate_regression(
                pipe,
                preprocessor,
                X_train,
                X_test,
                y_train_num,
                y_test_num,
                model_name=model_name,
                target_col=target_col,
                feature_cols=feature_cols,
                test_size=test_size,
                random_state=random_state,
                time_series_cv=time_series_cv,
                temporal_warning=temporal_warning,
            )

        res.update(extract_feature_schema(clean_df, feature_cols, numeric_features, categorical_features))
        res.update(
            extract_feature_importances(
                pipe, numeric_features, categorical_features, feature_cols, res.get("problem_type")
            )
        )
        res["hyperparameters"] = extract_hyperparameters(pipe)
        res["created_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        op_fields["train_rows"] = res.get("train_rows")
        op_fields["test_rows"] = res.get("test_rows")
        op_fields["cv_folds"] = res.get("cv_folds")
        return res
