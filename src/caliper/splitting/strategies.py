"""Group-aware and chronological dataset splitting utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold


def group_holdout_split(
    df: pd.DataFrame,
    *,
    group_col: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into entity-disjoint train and test partitions.

    Args:
        df: Source DataFrame.
        group_col: Entity identifier column whose distinct values must not cross partitions.
        test_size: Approximate fraction of groups assigned to the test partition.
        seed: Random state controlling deterministic group selection.

    Returns:
        Tuple ``(train_df, test_df)`` with reset integer indices.

    Raises:
        ValueError: If ``group_col`` is absent or contains fewer than 2 distinct groups.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column {group_col!r} not found in DataFrame.")
    if df[group_col].nunique(dropna=True) < 2:
        raise ValueError("At least 2 distinct groups are required for group_holdout_split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    return (
        df.iloc[train_idx].copy().reset_index(drop=True),
        df.iloc[test_idx].copy().reset_index(drop=True),
    )


def group_kfold_split(
    df: pd.DataFrame,
    *,
    group_col: str,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic non-overlapping group K-fold index pairs.

    Args:
        df: Source DataFrame.
        group_col: Entity identifier column.
        n_splits: Number of folds.

    Returns:
        List of ``(train_indices, val_indices)`` NumPy index arrays.

    Raises:
        ValueError: If ``group_col`` is missing from ``df``.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column {group_col!r} not found in DataFrame.")
    splitter = GroupKFold(n_splits=n_splits)
    return [(tr, val) for tr, val in splitter.split(df, groups=df[group_col])]


def stratified_group_kfold_split(
    df: pd.DataFrame,
    *,
    y: pd.Series | np.ndarray[Any, Any],
    group_col: str,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate class-balanced non-overlapping group K-fold index pairs.

    Note:
        Exact class balance per fold cannot be guaranteed when a small number of entity
        groups carry most positive observations.

    Args:
        df: Source DataFrame.
        y: Classification labels aligned with ``df``.
        group_col: Entity identifier column kept strictly disjoint across folds.
        n_splits: Number of folds.
        seed: Random seed controlling fold shuffling.

    Returns:
        List of ``(train_indices, val_indices)`` NumPy index arrays.

    Raises:
        ValueError: If ``group_col`` is missing from ``df``.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column {group_col!r} not found in DataFrame.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, val) for tr, val in splitter.split(df, y, groups=df[group_col])]


def time_holdout_split(
    df: pd.DataFrame,
    *,
    time_col: str,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort chronologically using a stable mergesort and partition past train vs future test.

    Args:
        df: Source DataFrame.
        time_col: Sortable timestamp or order column.
        test_size: Fraction in ``(0.0, 1.0)`` assigned to the future holdout tail.

    Returns:
        Tuple ``(train_df, test_df)`` ordered chronologically.

    Raises:
        ValueError: If ``time_col`` is missing or ``test_size`` is outside ``(0.0, 1.0)``.
    """
    if time_col not in df.columns:
        raise ValueError(f"Time column {time_col!r} not found in DataFrame.")
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be strictly between 0.0 and 1.0; got {test_size!r}")
    ordered = df.sort_values(by=time_col, kind="mergesort").reset_index(drop=True)
    split_at = int(round(len(ordered) * (1.0 - test_size)))
    split_at = max(1, min(len(ordered) - 1, split_at))
    return (
        ordered.iloc[:split_at].copy().reset_index(drop=True),
        ordered.iloc[split_at:].copy().reset_index(drop=True),
    )
