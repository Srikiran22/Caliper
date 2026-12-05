"""Shared input and parameter validation helpers for Caliper audit checks."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    return value


def _validate_unit_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ValueError(f"{name} must be a finite float between 0.0 and 1.0; got {value!r}")
    return float(value)


def _validate_split_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
) -> list[str]:
    """Validate that train/test splits are non-empty, have unique columns, and share columns."""
    if train_df is None or train_df.empty:
        raise ValueError("Training dataset is empty.")
    if test_df is None or test_df.empty:
        raise ValueError("Test dataset is empty.")
    if train_df.columns.has_duplicates:
        raise ValueError("Training dataset contains duplicate column names.")
    if test_df.columns.has_duplicates:
        raise ValueError("Test dataset contains duplicate column names.")

    test_col_set = set(test_df.columns)
    common_cols = [col for col in train_df.columns if col in test_col_set]
    if not common_cols:
        raise ValueError("Training and test datasets share no common columns.")

    if target_col is not None and (target_col not in train_df.columns or target_col not in test_df.columns):
        raise ValueError(f"Target column {target_col!r} not found in both train and test datasets.")

    return common_cols
