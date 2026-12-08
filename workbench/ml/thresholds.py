"""Binary decision threshold evaluation and scoring helpers."""

from __future__ import annotations

import math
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

from caliper.evaluation import infer_default_positive_class, resolve_positive_class

__all__ = [
    "apply_binary_threshold",
    "evaluate_threshold_metrics",
    "infer_default_positive_class",
    "resolve_positive_class",
]


def _resolve_estimator_classes(pipeline: Any, classes: Sequence[Any]) -> list[Any]:
    classes_list = list(classes)
    est_classes_raw = getattr(pipeline, "classes_", None)
    if est_classes_raw is None:
        if len(classes_list) != 2:
            raise ValueError(f"Binary threshold application requires exactly 2 classes, got {len(classes_list)}.")
        return classes_list
    est_classes = list(est_classes_raw)
    if len(est_classes) != 2:
        raise ValueError(f"Binary threshold application requires exactly 2 estimator classes, got {len(est_classes)}.")
    if classes_list and (len(classes_list) != 2 or set(classes_list) != set(est_classes)):
        raise ValueError(f"Provided classes {classes_list!r} do not match estimator classes_ {est_classes!r}.")
    return est_classes


def apply_binary_threshold(
    pipeline: Any,
    X: pd.DataFrame,
    classes: Sequence[Any],
    threshold: float = 0.50,
    positive_class: Any | None = None,
) -> np.ndarray:
    """Apply a probability cutoff for binary classification, falling back only when predict_proba is unsupported."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError(f"Decision threshold must be a finite number, got {threshold!r}.")
    cutoff = float(threshold)
    if not (0.0 <= cutoff <= 1.0):
        raise ValueError(f"Decision threshold must be within [0.0, 1.0], got {threshold!r}.")

    target_classes = _resolve_estimator_classes(pipeline, classes)
    pos_class = resolve_positive_class(target_classes, positive_class)

    if not hasattr(pipeline, "predict_proba"):
        return np.asarray(pipeline.predict(X))
    try:
        proba = pipeline.predict_proba(X)
    except (AttributeError, NotImplementedError):
        return np.asarray(pipeline.predict(X))

    proba_arr = np.asarray(proba)
    if proba_arr.ndim != 2 or proba_arr.shape[1] != 2 or proba_arr.shape[0] != len(X):
        raise ValueError(f"Expected binary predict_proba output with shape ({len(X)}, 2), got {proba_arr.shape}.")

    pos_idx = target_classes.index(pos_class)
    neg_idx = 1 - pos_idx
    pos_proba = proba_arr[:, pos_idx]
    return np.asarray(np.where(pos_proba >= cutoff, target_classes[pos_idx], target_classes[neg_idx]))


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

    proba_arr = np.asarray(y_proba)
    if proba_arr.ndim == 2 and proba_arr.shape[1] != len(classes_list):
        raise ValueError(f"Expected y_proba with {len(classes_list)} columns, got shape {proba_arr.shape}.")
    pos_prob = proba_arr[:, pos_idx] if proba_arr.ndim > 1 else proba_arr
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
