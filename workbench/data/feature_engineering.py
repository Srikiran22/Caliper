"""Domain feature engineering transformations and statistical feature screening.

Decoupled pure computational module for numerical scaling, categorical encoding,
power transforms, feature interactions, and mutual information dependency scoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import (
    MinMaxScaler,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)


def _prepare_valid_columns(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    res_df = df.copy()
    if df.empty or not columns:
        return res_df, []
    return res_df, [c for c in columns if c in res_df.columns]


def _impute_median(series: pd.Series) -> pd.Series:
    med = series.median()
    return series.fillna(0.0 if pd.isna(med) else med)


def _nullable_str_series(series: pd.Series) -> pd.Series:
    na_mask = series.isna()
    return series.astype(object).where(na_mask, series.astype(str)).where(~na_mask, np.nan)


def scale_features(
    df: pd.DataFrame,
    columns: list[str],
    method: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Scale continuous numeric columns ('standard', 'minmax', or 'robust')."""
    res_df, valid_cols = _prepare_valid_columns(df, columns)
    if not valid_cols:
        return res_df, []

    method_lower = method.lower()
    if "standard" in method_lower:
        scaler = StandardScaler()
    elif "minmax" in method_lower:
        scaler = MinMaxScaler()
    elif "robust" in method_lower:
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaling method '{method}'. Must be 'standard', 'minmax', or 'robust'.")

    # Impute missing/non-finite values with column median for scaler fitting; fallback to 0.0
    clean_vals = res_df[valid_cols].copy()
    for c in valid_cols:
        clean_vals[c] = _impute_median(clean_vals[c].replace([np.inf, -np.inf], np.nan))

    scaled_matrix = scaler.fit_transform(clean_vals.values)
    new_cols: list[str] = []
    for idx, col in enumerate(valid_cols):
        col_name = f"{col}_scaled"
        res_df[col_name] = scaled_matrix[:, idx]
        new_cols.append(col_name)

    return res_df, new_cols


def encode_features(
    df: pd.DataFrame,
    columns: list[str],
    method: str,
    max_categories: int = 15,
) -> tuple[pd.DataFrame, list[str]]:
    """Encode discrete categorical columns into numeric dummy or integer indicators.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    columns : list[str]
        Categorical columns to encode.
    method : str
        'onehot' / 'One-Hot Encoding (Dummies)' or 'ordinal' / 'Ordinal / Integer Encoding'.
    max_categories : int, default 15
        Maximum unique cardinality allowed per column for one-hot encoding before
        collapsing low-frequency tails into 'Other'.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        Transformed DataFrame copy and list of newly generated column names.
    """
    res_df, valid_cols = _prepare_valid_columns(df, columns)
    if not valid_cols:
        return res_df, []

    method_lower = method.lower()
    new_cols: list[str] = []

    if "one-hot" in method_lower or "onehot" in method_lower or "dummies" in method_lower:
        encoded_frames: list[pd.DataFrame] = []
        for col in valid_cols:
            col_series = _nullable_str_series(res_df[col])
            if col_series.dropna().nunique() > max_categories:
                top_cats = col_series.dropna().value_counts().nlargest(max_categories).index
                col_series = col_series.where(col_series.isna() | col_series.isin(top_cats), other="Other")
            dummies = pd.get_dummies(col_series, prefix=col, drop_first=True, dtype=int)
            new_cols.extend(dummies.columns.tolist())
            encoded_frames.append(dummies)

        if encoded_frames:
            res_df = pd.concat([res_df, *encoded_frames], axis=1)

    elif "ordinal" in method_lower or "integer" in method_lower:
        ord_input = pd.DataFrame(index=res_df.index)
        for col in valid_cols:
            ord_input[col] = _nullable_str_series(res_df[col])
        ord_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        ord_matrix = ord_enc.fit_transform(ord_input)
        for idx, col in enumerate(valid_cols):
            col_name = f"{col}_encoded"
            res_df[col_name] = ord_matrix[:, idx]
            new_cols.append(col_name)
    else:
        raise ValueError(f"Unsupported encoding method '{method}'. Must be 'onehot' or 'ordinal'.")

    return res_df, new_cols


def transform_power(
    df: pd.DataFrame,
    columns: list[str],
    method: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Stabilize variance across numeric columns using 'log1p', 'sqrt', or 'yeo-johnson'."""
    res_df, valid_cols = _prepare_valid_columns(df, columns)
    if not valid_cols:
        return res_df, []

    method_lower = method.lower()
    new_cols: list[str] = []

    for col in valid_cols:
        clean_series = _impute_median(res_df[col].replace([np.inf, -np.inf], np.nan))

        if "log" in method_lower or "log1p" in method_lower:
            col_name = f"{col}_log1p"
            min_val = clean_series.min()
            shift = abs(min_val) if min_val < 0 else 0.0
            res_df[col_name] = np.log1p(clean_series + shift)
            new_cols.append(col_name)

        elif "sqrt" in method_lower or "square root" in method_lower:
            col_name = f"{col}_sqrt"
            min_val = clean_series.min()
            shift = abs(min_val) if min_val < 0 else 0.0
            res_df[col_name] = np.sqrt(clean_series + shift)
            new_cols.append(col_name)

        elif "yeo" in method_lower or "power" in method_lower:
            col_name = f"{col}_yeojohnson"
            pt = PowerTransformer(method="yeo-johnson")
            res_df[col_name] = pt.fit_transform(clean_series.values.reshape(-1, 1)).ravel()
            new_cols.append(col_name)

        else:
            raise ValueError(f"Unsupported transform '{method}'. Must be 'log1p', 'sqrt', or 'yeo-johnson'.")

    return res_df, new_cols


def create_interaction_feature(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    operation: str,
) -> tuple[pd.DataFrame, str]:
    """Compute pairwise feature interactions ('multiplication'/*, 'ratio'/, 'difference'-, 'sum'+)."""
    if col_a not in df.columns or col_b not in df.columns:
        raise KeyError(f"Columns '{col_a}' and '{col_b}' must both exist in DataFrame.")

    res_df = df.copy()
    op_lower = operation.lower()

    if any(k in op_lower for k in ["mult", "*", "x", "product"]):
        new_col_name = f"{col_a}_x_{col_b}"
        res_df[new_col_name] = res_df[col_a] * res_df[col_b]

    elif any(k in op_lower for k in ["ratio", "/", "div"]):
        new_col_name = f"{col_a}_div_{col_b}"
        denom = res_df[col_b].replace(0, np.nan)
        res_df[new_col_name] = (res_df[col_a] / denom).fillna(0.0)

    elif any(k in op_lower for k in ["diff", "-", "minus", "sub"]):
        new_col_name = f"{col_a}_minus_{col_b}"
        res_df[new_col_name] = res_df[col_a] - res_df[col_b]

    elif any(k in op_lower for k in ["sum", "+", "plus", "add"]):
        new_col_name = f"{col_a}_plus_{col_b}"
        res_df[new_col_name] = res_df[col_a] + res_df[col_b]

    else:
        raise ValueError(f"Unsupported operation '{operation}'. Must be multiplication, ratio, difference, or sum.")

    return res_df, new_col_name


def compute_mutual_information(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    problem_type: str,
) -> pd.DataFrame:
    """Compute non-linear Mutual Information dependency scores ('classification' or 'regression')."""
    if df.empty or not feature_cols or target_col not in df.columns:
        return pd.DataFrame(columns=["Feature", "Mutual Information"])

    valid_features = [c for c in feature_cols if c in df.columns and c != target_col]
    if not valid_features:
        return pd.DataFrame(columns=["Feature", "Mutual Information"])

    clean_predictors = df[valid_features].copy()
    for c in valid_features:
        clean_predictors[c] = _impute_median(clean_predictors[c].replace([np.inf, -np.inf], np.nan))

    clean_target = df[target_col].dropna()
    valid_idx = clean_target.index.intersection(clean_predictors.index)
    if len(valid_idx) <= 3:
        return pd.DataFrame(columns=["Feature", "Mutual Information"])

    X = clean_predictors.loc[valid_idx]
    y = clean_target.loc[valid_idx]
    is_classification = "classif" in problem_type.lower()
    if is_classification:
        if not pd.api.types.is_numeric_dtype(y):
            y = pd.Series(pd.factorize(y)[0], index=valid_idx)
        class_counts = y.value_counts()
        if len(class_counts) < 2 or int(class_counts.min()) < 2:
            return pd.DataFrame(columns=["Feature", "Mutual Information"])
        n_neighbors = min(3, int(class_counts.min()) - 1)
        mi_scores = mutual_info_classif(X, y, n_neighbors=n_neighbors, random_state=42)
    else:
        n_neighbors = min(3, len(valid_idx) - 1)
        mi_scores = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=42)

    return (
        pd.DataFrame(
            {
                "Feature": valid_features,
                "Mutual Information": mi_scores,
            }
        )
        .sort_values(by="Mutual Information", ascending=False)
        .reset_index(drop=True)
    )
