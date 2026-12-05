"""Leak-free splitting strategies for tabular validation."""

from __future__ import annotations

from caliper.splitting.crossfit import CrossFitResult, build_cv_splits, collect_oof_predictions
from caliper.splitting.strategies import (
    group_holdout_split,
    group_kfold_split,
    stratified_group_kfold_split,
    time_holdout_split,
)

__all__ = [
    "CrossFitResult",
    "build_cv_splits",
    "collect_oof_predictions",
    "group_holdout_split",
    "group_kfold_split",
    "stratified_group_kfold_split",
    "time_holdout_split",
]
