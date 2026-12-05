"""Binary decision threshold evaluation and scoring helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

_POSITIVE_LABEL_TOKENS = frozenset({"1", "true", "yes", "churn", "churned", "positive"})


def resolve_positive_class(classes: Sequence[Any], positive_class: Any | None = None) -> Any:
    """Resolve the positive class label from an ordered binary class sequence."""
    classes_list = list(classes)
    if positive_class is None:
        return classes_list[1]
    if positive_class in classes_list:
        return positive_class
    pos_str = str(positive_class)
    return next((cls for cls in classes_list if str(cls) == pos_str), classes_list[1])


def infer_default_positive_class(classes: Sequence[Any]) -> Any:
    """Infer a sensible default positive class label for binary classification."""
    classes_list = list(classes)
    candidates = [c for c in classes_list if str(c).strip().lower() in _POSITIVE_LABEL_TOKENS]
    return candidates[0] if candidates else classes_list[1]


def apply_binary_threshold(
    pipeline: Any,
    X: pd.DataFrame,
    classes: Sequence[Any],
    threshold: float = 0.50,
    positive_class: Any | None = None,
) -> np.ndarray:
    """Apply a probability cutoff for binary classification, falling back to predict()."""
    classes_list = list(classes)
    try:
        proba = pipeline.predict_proba(X)
        pos_class = resolve_positive_class(classes_list, positive_class)
        pos_idx = classes_list.index(pos_class)
        neg_idx = 1 - pos_idx
        pos_proba = proba[:, pos_idx]
        return np.asarray(np.where(pos_proba >= threshold, classes_list[pos_idx], classes_list[neg_idx]))
    except Exception:
        return np.asarray(pipeline.predict(X))


def evaluate_threshold_metrics(
    y_true: np.ndarray | pd.Series | list[Any],
    y_proba: np.ndarray,
    classes: list[Any] | np.ndarray,
    threshold: float = 0.50,
    positive_class: Any | None = None,
) -> dict[str, Any]:
    """Calculate classification metrics at an arbitrary decision threshold for binary targets."""
    classes_list = list(classes)
    if len(classes_list) != 2:
        raise ValueError("Decision threshold tuning is only supported for binary classification.")

    pos_class = resolve_positive_class(classes_list, positive_class)
    pos_idx = classes_list.index(pos_class)
    neg_idx = 1 - pos_idx

    pos_prob = y_proba[:, pos_idx] if y_proba.ndim > 1 else y_proba
    y_pred = np.where(pos_prob >= threshold, classes_list[pos_idx], classes_list[neg_idx])
    y_true_arr = np.asarray(y_true)
    y_true_pos = y_true_arr == pos_class
    y_pred_pos = y_pred == pos_class

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_pos, y_pred_pos)),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred, labels=classes_list).tolist(),
        "positive_class": pos_class,
        "positive_precision": float(precision_score(y_true_pos, y_pred_pos, zero_division=0)),
        "positive_recall": float(recall_score(y_true_pos, y_pred_pos, zero_division=0)),
        "positive_f1": float(f1_score(y_true_pos, y_pred_pos, zero_division=0)),
        "positive_support": int(y_true_pos.sum()),
        "decision_threshold": float(threshold),
    }
