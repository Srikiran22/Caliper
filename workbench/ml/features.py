"""Feature detection, datetime normalization, and schema validation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from caliper.evaluation.estimators import datetime_to_epoch, non_finite_columns

_ID_COLUMN_NAMES = frozenset({"id", "uuid", "guid", "index", "row_id", "pk", "key"})
_ID_COLUMN_SUFFIXES = ("_id", "_uuid", "_guid", "_pk")


def _datetime_to_epoch(df: pd.DataFrame) -> None:
    """Convert datetime64 columns in-place to Unix epoch seconds (float64)."""
    converted = datetime_to_epoch(df)
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            df[column] = converted[column]


def _non_finite_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """Return numeric-parseable columns containing infinity or overflow values."""
    return non_finite_columns(frame, columns)


def detect_problem_type(df: pd.DataFrame | None, target_col: str | None) -> Literal["Classification", "Regression"]:
    """Heuristic classification-vs-regression choice for a target column.

    Non-numeric or boolean targets are always Classification. Integer-like
    numeric targets count as Classification when they look like repeated
    labels (<= 10 distinct values AND <= half the rows are distinct); a short
    but genuinely continuous series stays Regression even with few rows.
    """
    if df is None or not target_col or target_col not in df.columns:
        return "Classification"
    target_series = df[target_col].dropna()
    if target_series.empty:
        return "Regression"

    unique_count = target_series.nunique()
    if pd.api.types.is_bool_dtype(target_series) or not pd.api.types.is_numeric_dtype(target_series):
        return "Classification"

    numeric_values = pd.to_numeric(target_series, errors="coerce").dropna()
    integer_like = (
        not numeric_values.empty and np.isclose(numeric_values.to_numpy(), np.round(numeric_values.to_numpy())).all()
    )
    unique_ratio = unique_count / len(target_series)

    if integer_like and unique_count <= 10 and unique_ratio <= 0.5:
        return "Classification"
    return "Regression"


def is_likely_id_column(df: pd.DataFrame | None, col: str | None) -> bool:
    """Identify columns that are identifiers or near-unique keys unsuitable as predictors."""
    if df is None or not col or col not in df.columns:
        return False
    c_lower = str(col).lower().strip()
    if c_lower in _ID_COLUMN_NAMES or c_lower.endswith(_ID_COLUMN_SUFFIXES):
        return True
    series = df[col]
    if (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        non_null = series.dropna()
        n_rows = len(non_null)
        if n_rows >= 20 and (non_null.nunique() / max(n_rows, 1)) > 0.5:
            return True
    return False


def coerce_and_validate_inference_features(
    df: pd.DataFrame,
    bundle: Mapping[str, Any],
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Extract, coerce, and validate inference feature columns against the bundle schema."""
    features = feature_cols or bundle.get("feature_cols") or []
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required features: {', '.join(missing)}")
    if not features:
        raise ValueError("Model bundle has no recorded feature columns.")

    X = df[features].copy()
    datetime_trained = set(bundle.get("datetime_features") or bundle.get("datetime_cols") or [])
    for col, dtype_name in (bundle.get("feature_dtypes") or {}).items():
        if str(dtype_name).startswith("datetime64"):
            datetime_trained.add(col)

    for col in datetime_trained:
        if col in X.columns and not pd.api.types.is_datetime64_any_dtype(X[col]):
            parsed = pd.to_datetime(X[col], errors="coerce", format="mixed", utc=True)
            if parsed.isna().sum() > X[col].isna().sum():
                raise ValueError(
                    f"Feature '{col}' was trained as a datetime feature, but the input dataset contains "
                    "unparseable timestamp values."
                )
            X[col] = parsed

    _datetime_to_epoch(X)

    numeric_trained = bundle.get("numeric_features") or []
    for col in numeric_trained:
        if col in datetime_trained:
            continue
        if col in X.columns and not pd.api.types.is_numeric_dtype(X[col]):
            coerced = pd.to_numeric(X[col], errors="coerce")
            if (coerced.isna().sum() > X[col].isna().sum()) or (coerced.isna().all() and not X[col].isna().all()):
                raise ValueError(
                    f"Feature '{col}' was trained as a numeric feature, but the input dataset contains "
                    "non-numeric text values that cannot be parsed as numbers. Please provide numeric input."
                )
            X[col] = coerced

    bad_features = _non_finite_columns(X, features)
    if bad_features:
        raise ValueError(
            "Inference features contain infinity or overflow-sized values: "
            f"{', '.join(bad_features)}. Clean or clip these columns before prediction."
        )
    return X


def extract_feature_schema(
    clean_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Any]:
    """Capture feature dtypes, bounded category vocabularies, and nullability."""
    categories: dict[str, list[str]] = {}
    for col in categorical_features:
        unique_vals = clean_df[col].dropna().unique()
        if len(unique_vals) <= 500:
            categories[col] = [str(v) for v in unique_vals]

    return {
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "feature_dtypes": {col: str(clean_df[col].dtype) for col in feature_cols},
        "categories": categories,
        "nullable": {col: bool(clean_df[col].isna().any()) for col in feature_cols},
    }
