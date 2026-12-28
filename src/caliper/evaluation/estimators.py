"""Built-in estimator factories, leak-free preprocessing, and target inference."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from caliper.io.limits import ML_MAX_TRAIN_CELLS

_CLASSIFIER_FACTORIES: dict[str, Callable[[int], BaseEstimator]] = {
    "logistic_regression": lambda seed: LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced"),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        random_state=seed,
        class_weight="balanced",
    ),
    "gradient_boosting": lambda seed: GradientBoostingClassifier(random_state=seed),
    "decision_tree": lambda seed: DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
}

_REGRESSOR_FACTORIES: dict[str, Callable[[int], BaseEstimator]] = {
    "linear_regression": lambda _seed: LinearRegression(),
    "ridge": lambda _seed: Ridge(),
    "ridge_regression": lambda _seed: Ridge(),
    "random_forest": lambda seed: RandomForestRegressor(
        n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=seed
    ),
    "gradient_boosting": lambda seed: GradientBoostingRegressor(random_state=seed),
    "decision_tree": lambda seed: DecisionTreeRegressor(random_state=seed),
}

_MODEL_ALIASES: dict[str, str] = {
    "default": "default",
    "logistic regression": "logistic_regression",
    "logistic_regression": "logistic_regression",
    "logreg": "logistic_regression",
    "random forest": "random_forest",
    "random_forest": "random_forest",
    "rf": "random_forest",
    "gradient boosting": "gradient_boosting",
    "gradient_boosting": "gradient_boosting",
    "gb": "gradient_boosting",
    "decision tree": "decision_tree",
    "decision_tree": "decision_tree",
    "dt": "decision_tree",
    "linear regression": "linear_regression",
    "linear_regression": "linear_regression",
    "ols": "linear_regression",
    "ridge": "ridge",
    "ridge regression": "ridge_regression",
    "ridge_regression": "ridge_regression",
}


def canonical_model_key(model: str) -> str:
    """Normalize a user-provided estimator name into a canonical lookup key."""
    key = model.strip().lower().replace("-", " ")
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    underscore = key.replace(" ", "_")
    if underscore in _MODEL_ALIASES:
        return _MODEL_ALIASES[underscore]
    return underscore


def infer_problem_type(df: pd.DataFrame, target_col: str) -> str:
    """Infer Classification vs Regression cleanly from target column values."""
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in DataFrame.")
    target_series = df[target_col].dropna()
    if target_series.empty:
        raise ValueError(f"Target column {target_col!r} contains only null values.")
    if pd.api.types.is_bool_dtype(target_series) or not pd.api.types.is_numeric_dtype(target_series):
        return "Classification"
    numeric_values = pd.to_numeric(target_series, errors="coerce").dropna()
    if numeric_values.empty:
        return "Classification"
    integer_like = bool(np.isclose(numeric_values.to_numpy(), np.round(numeric_values.to_numpy())).all())
    unique_count = int(target_series.nunique())
    unique_ratio = unique_count / max(len(target_series), 1)
    if integer_like and unique_count <= 10 and unique_ratio <= 0.5:
        return "Classification"
    return "Regression"


def normalize_problem_type(df: pd.DataFrame, target_col: str, problem_type: str = "auto") -> str:
    """Resolve 'auto', 'classification', or 'regression' to canonical casing."""
    norm = problem_type.strip().lower()
    if norm == "auto":
        return infer_problem_type(df, target_col)
    if norm == "classification":
        return "Classification"
    if norm == "regression":
        return "Regression"
    raise ValueError(f"problem_type must be 'auto', 'classification', or 'regression'; got {problem_type!r}")


def prepare_target_series(df: pd.DataFrame, target_col: str, problem_type: str) -> pd.Series:
    """Validate and normalize target series for classification or regression."""
    if problem_type == "Regression":
        y = pd.to_numeric(df[target_col], errors="coerce")
        if y.isna().any():
            raise ValueError(f"Regression target {target_col!r} contains non-numeric or missing values.")
        if not np.isfinite(y.to_numpy(dtype=float)).all():
            raise ValueError(f"Regression target {target_col!r} contains infinity values.")
        return y.astype(float)

    raw_y = df[target_col]
    if pd.api.types.is_bool_dtype(raw_y):
        y = raw_y.astype(str)
    else:
        non_null_str = raw_y.dropna().astype(str).str.strip()
        has_leading_zero_code = bool(
            (pd.api.types.is_string_dtype(raw_y) or raw_y.dtype == object) and non_null_str.str.match(r"^0\d+$").any()
        )
        if has_leading_zero_code:
            y = raw_y.astype(str)
        else:
            try:
                num_y = pd.to_numeric(raw_y, errors="raise")
                y = num_y.astype(int) if bool((num_y % 1 == 0).all()) else raw_y.astype(str)
            except (ValueError, TypeError):
                y = raw_y.astype(str)

    if y.nunique() < 2:
        raise ValueError("Classification requires at least two distinct target classes.")
    return y


def datetime_to_epoch(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert datetime columns in a copy to float64 Unix epoch seconds."""
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            try:
                ts = pd.to_datetime(out[col], errors="coerce")
            except (ValueError, TypeError):
                ts = pd.to_datetime(out[col], errors="coerce", utc=True)
            if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            epoch = ts.astype("datetime64[s]").astype("int64").astype("float64")
            epoch.loc[ts.isna()] = np.nan
            out[col] = epoch
    return out


def non_finite_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """Return numeric-parseable columns containing +/-inf values."""
    bad: list[str] = []
    for col in columns:
        if col not in frame.columns:
            continue
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.dropna().to_numpy(dtype=float)
            if len(vals) > 0 and not np.isfinite(vals).all():
                bad.append(col)
    return bad


def enforce_encoded_cell_limit(
    n_rows: int,
    frame: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    max_cells: int | None = None,
) -> None:
    """Reject dense one-hot matrices whose estimated cell count exceeds ``max_cells``."""
    limit = ML_MAX_TRAIN_CELLS if max_cells is None else max_cells
    estimated_encoded_columns = len(numeric_features) + sum(
        max(int(frame[col].nunique(dropna=True)), 1) for col in categorical_features
    )
    estimated_cells = int(n_rows) * estimated_encoded_columns
    if estimated_cells > limit:
        high_card = [col for col in categorical_features if frame[col].nunique(dropna=True) > 50]
        hint = f" (high-cardinality features: {', '.join(high_card)})" if high_card else ""
        raise ValueError(
            f"Training on {n_rows:,} rows with estimated {estimated_encoded_columns:,} "
            f"encoded features ({estimated_cells:,} cells) exceeds the "
            f"{limit:,}-cell safety limit{hint}. One-hot encoding would risk memory "
            "exhaustion. Sample the dataset, reduce features, or drop high-cardinality categories."
        )


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build fold-isolated preprocessing for numeric and categorical predictors."""
    num_tf = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat_tf = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)])

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("num", num_tf, list(numeric_features)))
    if categorical_features:
        transformers.append(("cat", cat_tf, list(categorical_features)))
    if not transformers:
        raise ValueError("No usable input feature columns were found.")
    return ColumnTransformer(transformers=transformers)


def build_estimator_factory(
    model: str | BaseEstimator | Callable[[int], BaseEstimator] | Callable[[], BaseEstimator],
    *,
    problem_type: str,
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int = 42,
) -> tuple[Callable[[], Pipeline], str]:
    """Return a zero-arg Pipeline factory and canonical display name."""
    if isinstance(model, Pipeline):
        label = type(model[-1]).__name__
        return (lambda: clone(model)), label

    if isinstance(model, BaseEstimator):
        label = type(model).__name__
        return (
            lambda: Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("estimator", clone(model)),
                ]
            ),
            label,
        )

    if callable(model):
        sig = inspect.signature(model)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        takes_seed = has_var_pos or len(positional) >= 1
        if takes_seed:
            probe = model(seed)  # type: ignore[call-arg]
            zero_arg: Callable[[], Any] = partial(model, seed)  # type: ignore[call-arg]
        else:
            probe = model()  # type: ignore[call-arg]
            zero_arg = partial(model)
        if isinstance(probe, Pipeline):
            return zero_arg, type(probe[-1]).__name__
        label = type(probe).__name__
        return (
            lambda: Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("estimator", zero_arg()),
                ]
            ),
            label,
        )

    canon = canonical_model_key(model)
    if problem_type == "Classification":
        if canon == "default":
            canon = "logistic_regression"
        factory = _CLASSIFIER_FACTORIES.get(canon)
        if factory is None:
            allowed = ", ".join(sorted(_CLASSIFIER_FACTORIES))
            raise ValueError(f"Unsupported classification model {model!r}. Choose from: {allowed}")
    else:
        if canon == "default":
            canon = "ridge"
        factory = _REGRESSOR_FACTORIES.get(canon)
        if factory is None:
            allowed = ", ".join(sorted(_REGRESSOR_FACTORIES))
            raise ValueError(f"Unsupported regression model {model!r}. Choose from: {allowed}")

    return (
        lambda: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("estimator", factory(seed)),
            ]
        ),
        canon,
    )
