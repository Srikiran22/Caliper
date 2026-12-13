"""Binary decision threshold selection strictly on out-of-fold probabilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

_POSITIVE_LABEL_TOKENS = frozenset({"1", "true", "yes", "churn", "churned", "positive"})


def validate_binary_threshold(threshold: Any) -> float:
    """Validate that a binary probability cutoff is a finite non-boolean number in [0.0, 1.0]."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError(f"Decision threshold must be a finite number, got {threshold!r}.")
    cutoff = float(threshold)
    if not (0.0 <= cutoff <= 1.0):
        raise ValueError(f"Decision threshold must be within [0.0, 1.0], got {threshold!r}.")
    return cutoff


def validate_probability_array(
    y_proba: Any,
    *,
    expected_len: int | None = None,
    n_classes: int | None = None,
    require_1d: bool = False,
) -> np.ndarray:
    """Validate probability shape, finiteness, and [0.0, 1.0] bounds without silent clipping."""
    try:
        arr = np.asarray(y_proba, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Predicted probabilities must be numeric: {exc}") from exc
    if require_1d and arr.ndim != 1:
        raise ValueError(f"Expected 1-D predicted probability array, got shape {arr.shape}.")
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1-D or 2-D predicted probability array, got shape {arr.shape}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"Expected {expected_len} probability rows, got {arr.shape[0]}.")
    if n_classes is not None and arr.ndim == 2 and arr.shape[1] != n_classes:
        raise ValueError(f"Expected y_proba with {n_classes} columns, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Predicted probabilities contain non-finite values.")
    if ((arr < 0.0) | (arr > 1.0)).any():
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")
    return arr


def infer_default_positive_class(classes: Sequence[Any]) -> Any:
    """Infer a sensible default positive class label for binary classification."""
    classes_list = list(classes)
    candidates = [c for c in classes_list if str(c).strip().lower() in _POSITIVE_LABEL_TOKENS]
    return candidates[0] if candidates else classes_list[-1]


def resolve_positive_class(classes: Sequence[Any], positive_class: Any | None = None) -> Any:
    """Resolve an explicit positive class label against fitted classes."""
    classes_list = list(classes)
    if positive_class is None:
        return infer_default_positive_class(classes_list)
    if positive_class in classes_list:
        return positive_class
    pos_str = str(positive_class)
    for cls in classes_list:
        if str(cls) == pos_str:
            return cls
    raise ValueError(f"positive_class {positive_class!r} not found in classes {classes_list!r}.")


def _score_binary_predictions(
    y_true_pos: np.ndarray,
    y_pred_pos: np.ndarray,
    metric: str,
) -> float:
    if metric == "f1":
        return float(f1_score(y_true_pos, y_pred_pos, zero_division=0))
    if metric == "f1_macro":
        return float(f1_score(y_true_pos, y_pred_pos, average="macro", zero_division=0))
    if metric == "mcc":
        return float(matthews_corrcoef(y_true_pos, y_pred_pos))
    if metric == "youden":
        tp = int((y_true_pos & y_pred_pos).sum())
        fn = int((y_true_pos & ~y_pred_pos).sum())
        tn = int((~y_true_pos & ~y_pred_pos).sum())
        fp = int((~y_true_pos & y_pred_pos).sum())
        tpr = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        return float(tpr + tnr - 1.0)
    raise ValueError(f"Unsupported threshold metric: {metric!r}")


def select_oof_threshold(
    y_oof_true: np.ndarray,
    oof_proba: np.ndarray | None,
    classes: Sequence[Any],
    *,
    metric: str = "f1",
    positive_class: Any | None = None,
) -> dict[str, Any]:
    """Select a frozen binary decision threshold using out-of-fold probabilities only."""
    classes_list = list(classes)
    if len(classes_list) != 2 or oof_proba is None or len(y_oof_true) == 0:
        return {
            "threshold": 0.50,
            "frozen": True,
            "selection_source": "default_0.50",
            "threshold_metric": metric,
            "oof_score": None,
            "candidates_evaluated": 0,
        }

    pos_class = resolve_positive_class(classes_list, positive_class)
    pos_idx = classes_list.index(pos_class)
    pos_probs = np.asarray(oof_proba[:, pos_idx], dtype=float)
    y_true_pos = np.asarray(y_oof_true) == pos_class

    grid = np.linspace(0.05, 0.95, 91)
    unique_probs = np.unique(np.round(pos_probs, 6))
    if len(unique_probs) > 100:
        quantiles = np.quantile(unique_probs, np.linspace(0.02, 0.98, 49))
        candidates = np.unique(np.concatenate([grid, quantiles, np.array([0.50])]))
    else:
        candidates = np.unique(np.concatenate([grid, unique_probs, np.array([0.50])]))
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]
    if len(candidates) == 0:
        candidates = np.array([0.50])

    best_thr = 0.50
    best_score = -float("inf")
    for thr in candidates:
        score = _score_binary_predictions(y_true_pos, pos_probs >= thr, metric)
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and abs(float(thr) - 0.50) < abs(best_thr - 0.50)
        ):
            best_score = score
            best_thr = float(thr)

    return {
        "threshold": round(best_thr, 6),
        "frozen": True,
        "selection_source": "oof_probabilities",
        "threshold_metric": metric,
        "oof_score": round(float(best_score), 6),
        "candidates_evaluated": int(len(candidates)),
    }


def evaluate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: Sequence[Any],
    *,
    threshold: float = 0.50,
    positive_class: Any | None = None,
) -> dict[str, Any]:
    """Compute full classification metrics on holdout predictions/probabilities."""
    classes_list = list(classes)
    y_true_arr = np.asarray(y_true)

    if len(classes_list) == 2 and y_proba is not None:
        pos_class = resolve_positive_class(classes_list, positive_class)
        pos_idx = classes_list.index(pos_class)
        neg_idx = 1 - pos_idx
        pos_probs = np.asarray(y_proba[:, pos_idx], dtype=float)
        y_eval_pred = np.where(pos_probs >= threshold, classes_list[pos_idx], classes_list[neg_idx])
    else:
        pos_class = resolve_positive_class(classes_list, positive_class) if len(classes_list) == 2 else None
        pos_probs = None
        y_eval_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_eval_pred))
    prec_w = float(precision_score(y_true_arr, y_eval_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true_arr, y_eval_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true_arr, y_eval_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_eval_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true_arr, y_eval_pred, labels=classes_list).tolist()

    metrics: dict[str, Any] = {
        "accuracy": round(acc, 6),
        "precision_weighted": round(prec_w, 6),
        "recall_weighted": round(rec_w, 6),
        "f1_weighted": round(f1_w, 6),
        "f1_macro": round(f1_macro, 6),
        "confusion_matrix": cm,
        "classes": [str(c) for c in classes_list],
        "decision_threshold": float(threshold) if len(classes_list) == 2 else None,
    }

    if len(classes_list) == 2 and pos_class is not None:
        y_true_pos = (y_true_arr == pos_class).astype(int)
        y_pred_pos = (y_eval_pred == pos_class).astype(int)
        pos_f1 = float(f1_score(y_true_pos, y_pred_pos, zero_division=0))
        mcc = float(matthews_corrcoef(y_true_pos, y_pred_pos)) if len(np.unique(y_true_pos)) > 1 else 0.0
        metrics.update(
            {
                "f1": round(pos_f1, 6),
                "positive_class": str(pos_class),
                "positive_precision": round(float(precision_score(y_true_pos, y_pred_pos, zero_division=0)), 6),
                "positive_recall": round(float(recall_score(y_true_pos, y_pred_pos, zero_division=0)), 6),
                "positive_f1": round(pos_f1, 6),
                "mcc": round(mcc, 6),
                "positive_support": int(y_true_pos.sum()),
                "positive_prevalence": round(float(y_true_pos.mean()), 6),
            }
        )
        if pos_probs is not None and len(np.unique(y_true_pos)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true_pos, pos_probs)), 6)
            metrics["pr_auc"] = round(float(average_precision_score(y_true_pos, pos_probs)), 6)
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
    else:
        metrics["f1"] = round(f1_macro, 6)
        metrics["mcc"] = round(float(matthews_corrcoef(y_true_arr, y_eval_pred)), 6)
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics
