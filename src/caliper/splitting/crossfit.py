"""Unified leak-free out-of-fold cross-fitting collector."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)


@dataclass(frozen=True)
class CrossFitResult:
    """Out-of-fold predictions and exact validated row indices from cross-fitting."""

    oof_indices: np.ndarray
    oof_predictions: np.ndarray
    oof_proba: np.ndarray | None
    calibrated_oof_proba: np.ndarray | None
    classes: list[Any]
    fold_assignments: np.ndarray
    fold_metrics: list[dict[str, Any]]
    n_total_rows: int
    n_folds_requested: int
    n_folds_completed: int
    skipped_folds: int
    calibration_applied: bool
    calibration_method: str | None
    calibration_skipped_reason: str | None
    min_fold_train_positives: int | None
    notes: list[str] = field(default_factory=list)

    @property
    def coverage_fraction(self) -> float:
        """Fraction of total training rows that received out-of-fold predictions."""
        if self.n_total_rows <= 0:
            return 0.0
        return float(len(self.oof_indices) / self.n_total_rows)


def build_cv_splits(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray[Any, Any] | None = None,
    *,
    strategy: str = "stratified",
    n_splits: int = 5,
    groups: pd.Series | np.ndarray[Any, Any] | Sequence[Any] | None = None,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[str]]:
    """Build deterministic CV ``(train_idx, val_idx)`` splits matching ``strategy``.

    Args:
        X: Training feature DataFrame.
        y: Target series/array (required for stratified variants).
        strategy: One of ``"stratified"``, ``"iid"``, ``"group"``, ``"stratified_group"``,
            or ``"time"`` / ``"expanding"``.
        n_splits: Requested fold count (capped cleanly if rows/groups are limited).
        groups: Entity identifiers required when using group strategies.
        seed: Random seed for reproducible shuffled CV strategies.

    Returns:
        Tuple ``(splits, notes)`` where ``splits`` is a list of index pairs and ``notes``
        records fallback warnings (for example insufficient groups or minority classes).

    Raises:
        ValueError: If group strategy lacks ``groups`` or ``strategy`` is unsupported.
    """
    n_rows = len(X)
    notes: list[str] = []
    normalized = strategy.strip().lower()

    if n_rows < 2 or n_splits < 2:
        notes.append("Too few rows or splits requested for cross-validation.")
        return [], notes

    if normalized in {"time", "expanding"}:
        effective_splits = min(n_splits, n_rows - 1)
        if effective_splits < 2:
            notes.append("Fewer than 2 TimeSeriesSplit folds could be formed.")
            return [], notes
        splitter = TimeSeriesSplit(n_splits=effective_splits)
        return [(np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in splitter.split(X)], notes

    if normalized in {"group", "stratified_group"}:
        if groups is None:
            raise ValueError(f"groups must be provided when strategy={strategy!r}.")
        groups_arr = np.asarray(groups)
        unique_groups = pd.Series(groups_arr).nunique(dropna=False)
        effective_splits = min(n_splits, int(unique_groups))
        if effective_splits < 2:
            notes.append("Fewer than 2 distinct groups available for grouped cross-validation.")
            return [], notes
        if y is not None and pd.Series(y).nunique(dropna=True) >= 2:
            min_class_groups = min(
                pd.Series(groups_arr[np.asarray(y) == cls]).nunique() for cls in pd.Series(y).dropna().unique()
            )
            if min_class_groups >= effective_splits:
                sgkf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
                return [
                    (np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in sgkf.split(X, y, groups_arr)
                ], notes
            notes.append("Used GroupKFold because some classes appear in fewer groups than CV folds.")
        gkf = GroupKFold(n_splits=effective_splits)
        return [
            (np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in gkf.split(X, y, groups_arr)
        ], notes

    if normalized == "stratified" and y is not None:
        counts = pd.Series(y).value_counts()
        min_count = int(counts.min()) if not counts.empty else 0
        effective_splits = min(n_splits, min_count)
        if effective_splits >= 2:
            skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            return [(np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in skf.split(X, y)], notes
        notes.append("Fell back to unstratified KFold because minimum class count < 2.")

    effective_splits = min(n_splits, n_rows)
    if effective_splits < 2:
        notes.append("Fewer than 2 KFold splits could be formed.")
        return [], notes
    kf = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    return [(np.asarray(tr, dtype=int), np.asarray(val, dtype=int)) for tr, val in kf.split(X)], notes


def _make_estimator(estimator_or_factory: Callable[[], Any] | BaseEstimator) -> Any:
    if callable(estimator_or_factory) and not isinstance(estimator_or_factory, BaseEstimator):
        return estimator_or_factory()
    return clone(estimator_or_factory)


def _align_proba_columns(
    fold_proba: np.ndarray,
    fold_classes: list[Any],
    expected_classes: list[Any],
) -> np.ndarray:
    if fold_classes == expected_classes:
        return np.asarray(fold_proba, dtype=float)
    col_order = [fold_classes.index(c) for c in expected_classes]
    return np.asarray(fold_proba[:, col_order], dtype=float)


def _positive_count(y_values: pd.Series, positive_class: Any) -> int:
    if positive_class is None:
        return 0
    return int((y_values.to_numpy() == positive_class).sum())


def _build_inner_calibration_cv(
    X_fold: pd.DataFrame,
    y_fold: pd.Series,
    *,
    strategy: str,
    groups_fold: np.ndarray | None,
    expected_classes: set[Any],
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    inner_splits, _ = build_cv_splits(
        X_fold,
        y_fold,
        strategy=strategy,
        n_splits=3,
        groups=groups_fold,
        seed=seed,
    )
    valid_inner = [
        (tr, val) for tr, val in inner_splits if set(y_fold.iloc[tr].unique()) == expected_classes and len(val) > 0
    ]
    return valid_inner if len(valid_inner) >= 2 else None


def collect_oof_predictions(
    estimator_or_factory: Callable[[], Any] | BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    problem_type: str = "Classification",
    classes: Sequence[Any] | None = None,
    strategy: str = "stratified",
    groups: pd.Series | np.ndarray[Any, Any] | Sequence[Any] | None = None,
    calibration_method: str | None = None,
    min_calibration_positives: int = 50,
    positive_class: Any | None = None,
    seed: int = 42,
) -> CrossFitResult:
    """Run leak-free outer CV and return out-of-fold predictions plus cross-fitted calibration.

    Rows never validated (such as the unvalidated initial block of ``TimeSeriesSplit`` or
    folds lacking full class coverage) are omitted from ``oof_indices`` rather than
    backfilled with fabricated predictions. For binary classification with calibration
    enabled, inner calibration folds reuse the declared split strategy (respecting
    ``groups`` or chronological ordering).

    Args:
        estimator_or_factory: Unfitted estimator instance (cloned per fold) or zero-arg factory.
        X: Training feature DataFrame.
        y: Training target Series.
        splits: Outer ``(train_idx, val_idx)`` fold pairs from :func:`build_cv_splits`.
        problem_type: ``"Classification"`` or ``"Regression"``.
        classes: Optional canonical class ordering for aligned probability matrices.
        strategy: Split strategy propagated to inner calibration cross-fitting.
        groups: Entity identifiers propagated to grouped inner calibration splits.
        calibration_method: ``"sigmoid"``, ``"isotonic"``, or ``None``.
        min_calibration_positives: Minimum minority/positive examples per fold before calibration skips.
        positive_class: Positive class label used when evaluating positive-count guards.
        seed: Random seed passed to cloned inner splitters.

    Returns:
        :class:`CrossFitResult` with validated ``oof_indices``, predictions, probabilities,
        and explicit fold/calibration skip diagnostics.
    """
    notes: list[str] = []
    if problem_type == "Classification":
        resolved_classes = (
            list(classes)
            if classes is not None
            else sorted(pd.Series(y).dropna().unique().tolist(), key=lambda v: (str(type(v)), str(v)))
        )
        try:
            if classes is None:
                resolved_classes = sorted(pd.Series(y).dropna().unique().tolist())
        except TypeError:
            pass
    else:
        resolved_classes = []

    expected_set = set(resolved_classes)
    groups_arr = np.asarray(groups) if groups is not None else None
    wants_calibration = (
        problem_type == "Classification"
        and len(resolved_classes) == 2
        and calibration_method in {"sigmoid", "isotonic"}
    )

    val_indices: list[np.ndarray] = []
    fold_ids: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    proba_chunks: list[np.ndarray] = []
    cal_proba_chunks: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    skipped_folds = 0
    proba_available = problem_type == "Classification"
    calibration_failed_reason: str | None = None
    min_fold_positives: int | None = None

    for fold_num, (train_idx_raw, val_idx_raw) in enumerate(splits):
        train_idx = np.asarray(train_idx_raw, dtype=int)
        val_idx = np.asarray(val_idx_raw, dtype=int)
        if len(train_idx) == 0 or len(val_idx) == 0:
            skipped_folds += 1
            continue

        X_tr = X.iloc[train_idx]
        y_tr = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        if problem_type == "Classification" and set(y_tr.unique()) != expected_set:
            skipped_folds += 1
            notes.append(f"Fold {fold_num} skipped: training partition lacked all target classes.")
            continue

        fold_est = _make_estimator(estimator_or_factory)
        fold_est.fit(X_tr, y_tr)
        fold_pred = np.asarray(fold_est.predict(X_val))

        fold_proba: np.ndarray | None = None
        if proba_available and hasattr(fold_est, "predict_proba"):
            try:
                raw_proba = fold_est.predict_proba(X_val)
                fold_classes = list(fold_est.classes_) if hasattr(fold_est, "classes_") else list(resolved_classes)
                fold_proba = _align_proba_columns(np.asarray(raw_proba), fold_classes, resolved_classes)
            except Exception as exc:
                proba_available = False
                calibration_failed_reason = f"predict_proba() failed during OOF collection: {exc}"
                notes.append(calibration_failed_reason)
                fold_proba = None
        elif proba_available:
            proba_available = False
            calibration_failed_reason = "Estimator does not implement predict_proba()."

        if problem_type == "Classification" and len(resolved_classes) == 2 and positive_class is not None:
            pos_ct = _positive_count(y_tr, positive_class)
            min_fold_positives = pos_ct if min_fold_positives is None else min(min_fold_positives, pos_ct)
            if wants_calibration and pos_ct < min_calibration_positives and calibration_failed_reason is None:
                calibration_failed_reason = (
                    f"Fold {fold_num} training positives ({pos_ct}) below "
                    f"min_calibration_positives={min_calibration_positives}."
                )

        if wants_calibration and proba_available and calibration_failed_reason is None:
            inner_groups = groups_arr[train_idx] if groups_arr is not None else None
            inner_cv = _build_inner_calibration_cv(
                X_tr,
                y_tr,
                strategy=strategy,
                groups_fold=inner_groups,
                expected_classes=expected_set,
                seed=seed + fold_num,
            )
            if inner_cv is None:
                calibration_failed_reason = f"Fold {fold_num} lacked enough inner cross-fitting splits with all classes for {calibration_method} calibration."
            else:
                try:
                    cal = CalibratedClassifierCV(
                        estimator=_make_estimator(estimator_or_factory),
                        method=str(calibration_method),
                        cv=inner_cv,
                    )
                    cal.fit(X_tr, y_tr)
                    cal_raw = cal.predict_proba(X_val)
                    cal_classes = list(cal.classes_) if hasattr(cal, "classes_") else list(resolved_classes)
                    cal_proba = _align_proba_columns(np.asarray(cal_raw), cal_classes, resolved_classes)
                    cal_proba_chunks.append(cal_proba)
                except Exception as exc:
                    calibration_failed_reason = f"Cross-fitted calibration failed: {exc}"
                    cal_proba_chunks.clear()

        val_indices.append(val_idx)
        fold_ids.append(np.full(len(val_idx), fold_num, dtype=int))
        pred_chunks.append(fold_pred)
        if fold_proba is not None:
            proba_chunks.append(fold_proba)

        fold_metrics.append(
            {
                "fold": fold_num,
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "val_positives": _positive_count(y_val, positive_class) if resolved_classes else None,
            }
        )

    if not val_indices:
        return CrossFitResult(
            oof_indices=np.asarray([], dtype=int),
            oof_predictions=np.asarray([]),
            oof_proba=None,
            calibrated_oof_proba=None,
            classes=resolved_classes,
            fold_assignments=np.asarray([], dtype=int),
            fold_metrics=fold_metrics,
            n_total_rows=len(X),
            n_folds_requested=len(splits),
            n_folds_completed=0,
            skipped_folds=skipped_folds,
            calibration_applied=False,
            calibration_method=calibration_method,
            calibration_skipped_reason=calibration_failed_reason or "No CV folds completed.",
            min_fold_train_positives=min_fold_positives,
            notes=notes,
        )

    oof_idx = np.concatenate(val_indices)
    oof_pred = np.concatenate(pred_chunks)
    fold_assign = np.concatenate(fold_ids)
    oof_proba = np.vstack(proba_chunks) if (proba_available and len(proba_chunks) == len(val_indices)) else None
    cal_applied = (
        wants_calibration
        and proba_available
        and calibration_failed_reason is None
        and len(cal_proba_chunks) == len(val_indices)
    )
    cal_oof_proba = np.vstack(cal_proba_chunks) if cal_applied else None

    if skipped_folds > 0:
        notes.append(f"Skipped {skipped_folds} fold(s) without modifying or fabricating predictions.")

    return CrossFitResult(
        oof_indices=oof_idx,
        oof_predictions=oof_pred,
        oof_proba=oof_proba,
        calibrated_oof_proba=cal_oof_proba,
        classes=resolved_classes,
        fold_assignments=fold_assign,
        fold_metrics=fold_metrics,
        n_total_rows=len(X),
        n_folds_requested=len(splits),
        n_folds_completed=len(val_indices),
        skipped_folds=skipped_folds,
        calibration_applied=cal_applied,
        calibration_method=calibration_method,
        calibration_skipped_reason=None if cal_applied else calibration_failed_reason,
        min_fold_train_positives=min_fold_positives,
        notes=notes,
    )
