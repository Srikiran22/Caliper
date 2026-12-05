"""Model evaluation, cross-validation, and dummy baseline comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from workbench.config.logging import get_logger
from workbench.ml.thresholds import evaluate_threshold_metrics, infer_default_positive_class

logger = get_logger("ML")

_CV_MAX_SAMPLE_ROWS = 10_000
_TREE_CV_SAMPLE_MODELS = frozenset({"Random Forest", "Gradient Boosting"})


def _sample_for_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    random_state: int,
    time_series_cv: bool,
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Subsample large training sets for tree-ensemble CV to bound interactive latency."""
    if len(X_train) > _CV_MAX_SAMPLE_ROWS and model_name in _TREE_CV_SAMPLE_MODELS:
        if time_series_cv:
            idx = np.linspace(0, len(X_train) - 1, _CV_MAX_SAMPLE_ROWS, dtype=int)
        else:
            idx = np.random.RandomState(random_state).choice(
                len(X_train), size=_CV_MAX_SAMPLE_ROWS, replace=False
            )
        return X_train.iloc[idx], y_train.iloc[idx], True
    return X_train, y_train, False


def _build_cv_splitter(
    cv_folds: int,
    time_series_cv: bool,
    random_state: int,
    min_class_train: int | None = None,
) -> TimeSeriesSplit | StratifiedKFold | KFold:
    """Create a cross-validation splitter respecting temporal order or class balance."""
    if time_series_cv:
        return TimeSeriesSplit(n_splits=cv_folds)
    if min_class_train is not None and min_class_train >= 2:
        return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    return KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)


def _run_cv_metrics(
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    model_name: str,
    random_state: int,
    time_series_cv: bool,
    cv_folds: int,
    scoring: dict[str, str],
    min_class_train: int | None = None,
) -> tuple[dict[str, np.ndarray] | None, Any, pd.DataFrame, pd.Series, bool]:
    """Execute fold-isolated cross-validation with shared sampling and error handling."""
    if cv_folds < 2:
        return None, None, X_train, y_train, False
    cv = _build_cv_splitter(cv_folds, time_series_cv, random_state, min_class_train)
    X_cv, y_cv, cv_sampled = _sample_for_cv(X_train, y_train, model_name, random_state, time_series_cv)
    cv_results = cross_validate(pipe, X_cv, y_cv, cv=cv, scoring=scoring)
    return cv_results, cv, X_cv, y_cv, cv_sampled


def _collect_expanding_oof_proba(
    pipe: Pipeline,
    X_cv: pd.DataFrame,
    y_cv: pd.Series,
    cv: TimeSeriesSplit,
    classes: list[Any],
) -> tuple[np.ndarray | None, pd.Series, str]:
    """Collect out-of-fold probabilities strictly across future TimeSeriesSplit validation windows."""
    val_indices: list[np.ndarray] = []
    proba_chunks: list[np.ndarray] = []
    skipped_folds = 0
    expected_classes = set(classes)

    for train_idx, val_idx in cv.split(X_cv):
        y_fold_train = y_cv.iloc[train_idx]
        if set(y_fold_train.unique()) != expected_classes:
            skipped_folds += 1
            continue
        fold_pipe = clone(pipe)
        fold_pipe.fit(X_cv.iloc[train_idx], y_fold_train)
        if not hasattr(fold_pipe, "predict_proba"):
            warning = (
                "Out-of-fold probabilities are unavailable because the estimator "
                "does not implement predict_proba."
            )
            logger.warning(warning)
            return None, y_cv, warning
        fold_proba = fold_pipe.predict_proba(X_cv.iloc[val_idx])
        fold_classes = list(fold_pipe.classes_) if hasattr(fold_pipe, "classes_") else list(classes)
        if fold_classes != classes:
            col_order = [fold_classes.index(c) for c in classes]
            fold_proba = fold_proba[:, col_order]
        val_indices.append(val_idx)
        proba_chunks.append(fold_proba)

    if not proba_chunks:
        warning = (
            "Out-of-fold validation probabilities are unavailable for TimeSeriesSplit: "
            f"all {skipped_folds} expanding-window fold(s) lacked all classes in the training prefix."
        )
        logger.warning(warning)
        return None, y_cv, warning

    concat_idx = np.concatenate(val_indices)
    oof_proba = np.vstack(proba_chunks)
    y_val_source = y_cv.iloc[concat_idx]
    note = (
        f"Expanding-window validation collected across {len(proba_chunks)} TimeSeriesSplit fold(s) "
        f"({len(y_val_source)}/{len(X_cv)} training rows; initial prefix has no prior validation fold)"
    )
    if skipped_folds > 0:
        note += f"; {skipped_folds} early fold(s) skipped due to missing class(es)."
        logger.warning(note)
    return oof_proba, y_val_source, note


def evaluate_classification(
    pipe: Pipeline,
    preprocessor: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    model_name: str,
    target_col: str,
    feature_cols: list[str],
    test_size: float,
    random_state: int,
    time_series_cv: bool,
    temporal_warning: str | None,
    stratified_succeeded: bool,
    stratified_warning: str | None,
) -> dict[str, Any]:
    """Fit a classification pipeline, score the holdout set, and run training-fold CV."""
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_test_proba = None
    if hasattr(pipe, "predict_proba"):
        try:
            y_test_proba = pipe.predict_proba(X_test)
        except Exception as exc:
            logger.warning("Could not predict probabilities: %s", exc)

    if hasattr(pipe, "classes_"):
        classes = pipe.classes_.tolist() if hasattr(pipe.classes_, "tolist") else list(pipe.classes_)
    else:
        try:
            classes = sorted(set(y_test).union(set(y_pred)))
        except TypeError:
            classes = sorted(set(y_test).union(set(y_pred)), key=str)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cr = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)

    pos_metrics: dict[str, Any] = {}
    pos_label = None
    if len(classes) == 2:
        pos_label = infer_default_positive_class(classes)
        pos_prec = precision_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
        pos_rec = recall_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
        pos_f1 = f1_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
        pos_metrics = {
            "positive_class": str(pos_label),
            "positive_precision": round(float(pos_prec), 4),
            "positive_recall": round(float(pos_rec), 4),
            "positive_f1": round(float(pos_f1), 4),
            "positive_support": int((np.asarray(y_test) == pos_label).sum()),
        }

    dummy_pipe = Pipeline(
        steps=[("preprocessor", clone(preprocessor)), ("dummy", DummyClassifier(strategy="most_frequent"))]
    )
    dummy_pipe.fit(X_train, y_train)
    dummy_pred = dummy_pipe.predict(X_test)
    base_acc = round(accuracy_score(y_test, dummy_pred), 4)
    base_f1_macro = round(f1_score(y_test, dummy_pred, average="macro", zero_division=0), 4)

    class_counts_train = pd.Series(y_train).value_counts()
    min_class_train = int(class_counts_train.min()) if len(class_counts_train) > 0 else 0
    if time_series_cv:
        cv_folds = min(5, max(0, len(X_train) - 1))
    elif min_class_train >= 2:
        cv_folds = min(5, min_class_train)
    else:
        cv_folds = min(5, len(X_train))

    cv_acc_mean, cv_acc_std, cv_f1_mean, cv_f1_std = None, None, None, None
    cv_sampled = False
    oof_proba = None
    oof_warning: str | None = None
    y_val_source = y_train
    cv = None
    X_cv = X_train
    y_cv = y_train

    if cv_folds >= 2:
        cv = _build_cv_splitter(cv_folds, time_series_cv, random_state, min_class_train)
        X_cv, y_cv, cv_sampled = _sample_for_cv(X_train, y_train, model_name, random_state, time_series_cv)
        try:
            cv_results = cross_validate(
                pipe,
                X_cv,
                y_cv,
                cv=cv,
                scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            )
            cv_acc = cv_results["test_accuracy"]
            cv_f1 = cv_results["test_f1_macro"]
            valid_acc = cv_acc[~np.isnan(cv_acc)]
            valid_f1 = cv_f1[~np.isnan(cv_f1)]
            if len(valid_acc) > 0 and len(valid_f1) > 0:
                cv_acc_mean = round(float(np.mean(valid_acc)), 4)
                cv_acc_std = round(float(np.std(valid_acc)), 4)
                cv_f1_mean = round(float(np.mean(valid_f1)), 4)
                cv_f1_std = round(float(np.std(valid_f1)), 4)
        except Exception as cv_err:
            logger.warning("Classification cross-validation failed: %s", cv_err)

        if len(classes) == 2:
            if isinstance(cv, TimeSeriesSplit):
                oof_proba, y_val_source, oof_warning = _collect_expanding_oof_proba(
                    pipe, X_cv, y_cv, cv, classes
                )
            else:
                try:
                    oof_proba = cross_val_predict(pipe, X_cv, y_cv, cv=cv, method="predict_proba")
                    y_val_source = y_cv
                except Exception as oof_err:
                    oof_warning = f"Out-of-fold probability estimation failed: {oof_err}"
                    logger.warning(oof_warning)
                    oof_proba = None
    elif len(classes) == 2:
        oof_warning = "Out-of-fold validation probabilities are unavailable because fewer than 2 CV folds could be formed."
        logger.warning(oof_warning)

    return {
        "problem_type": "Classification",
        "model_name": model_name,
        "pipeline": pipe,
        "target_col": target_col,
        "target_column": target_col,
        "feature_cols": list(feature_cols),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "f1_macro": round(f1_macro, 4),
        "cv_folds": cv_folds if cv_acc_mean is not None else None,
        "cv_strategy": "TimeSeriesSplit" if time_series_cv else ("StratifiedKFold" if min_class_train >= 2 else "KFold"),
        "cv_sampled": cv_sampled,
        "cv_scope": "train_population",
        "cv_accuracy_mean": cv_acc_mean,
        "cv_accuracy_std": cv_acc_std,
        "cv_f1_macro_mean": cv_f1_mean,
        "cv_f1_macro_std": cv_f1_std,
        "temporal_warning": temporal_warning,
        "oof_warning": oof_warning,
        "baseline_accuracy": base_acc,
        "baseline_f1_macro": base_f1_macro,
        "confusion_matrix": cm,
        "classes": classes,
        "classification_report": cr,
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_size_fraction": test_size,
        "random_state": random_state,
        "test_rows": len(X_test),
        "train_rows": len(X_train),
        "stratified_split": stratified_succeeded,
        "stratified_warning": stratified_warning,
        "decision_threshold": 0.50,
        "y_val": y_val_source.tolist(),
        "y_val_proba": oof_proba,
        "val_metrics": (
            evaluate_threshold_metrics(y_val_source, oof_proba, classes, threshold=0.50, positive_class=pos_label)
            if (oof_proba is not None and pos_label is not None)
            else None
        ),
        "y_test_proba": y_test_proba,
        **pos_metrics,
    }


def evaluate_regression(
    pipe: Pipeline,
    preprocessor: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    model_name: str,
    target_col: str,
    feature_cols: list[str],
    test_size: float,
    random_state: int,
    time_series_cv: bool,
    temporal_warning: str | None,
) -> dict[str, Any]:
    """Fit a regression pipeline, score the holdout set, and run training-fold CV."""
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    dummy_pipe = Pipeline(
        steps=[("preprocessor", clone(preprocessor)), ("dummy", DummyRegressor(strategy="mean"))]
    )
    dummy_pipe.fit(X_train, y_train)
    dummy_pred = dummy_pipe.predict(X_test)
    base_r2 = round(r2_score(y_test, dummy_pred), 4)
    base_rmse = round(float(np.sqrt(mean_squared_error(y_test, dummy_pred))), 4)
    base_mae = round(mean_absolute_error(y_test, dummy_pred), 4)

    cv_folds = min(5, max(0, len(X_train) - 1)) if time_series_cv else min(5, len(X_train))
    cv_r2_mean, cv_r2_std, cv_rmse_mean, cv_rmse_std = None, None, None, None
    cv_sampled = False
    try:
        y_train_num = pd.to_numeric(y_train, errors="coerce")
        cv_results, _, _, _, cv_sampled = _run_cv_metrics(
            pipe,
            X_train,
            y_train_num,
            model_name=model_name,
            random_state=random_state,
            time_series_cv=time_series_cv,
            cv_folds=cv_folds,
            scoring={"r2": "r2", "neg_mse": "neg_mean_squared_error"},
        )
        if cv_results is not None:
            cv_r2 = cv_results["test_r2"]
            cv_mse = -cv_results["test_neg_mse"]
            cv_r2_mean = round(float(np.mean(cv_r2)), 4)
            cv_r2_std = round(float(np.std(cv_r2)), 4)
            cv_rmse_mean = round(float(np.mean(np.sqrt(np.maximum(0, cv_mse)))), 4)
            cv_rmse_std = round(float(np.std(np.sqrt(np.maximum(0, cv_mse)))), 4)
    except Exception as cv_err:
        logger.warning("Regression cross-validation failed: %s", cv_err)

    return {
        "problem_type": "Regression",
        "model_name": model_name,
        "pipeline": pipe,
        "target_col": target_col,
        "feature_cols": list(feature_cols),
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "cv_folds": cv_folds if cv_r2_mean is not None else None,
        "cv_strategy": "TimeSeriesSplit" if time_series_cv else "KFold",
        "cv_sampled": cv_sampled,
        "cv_scope": "train_population",
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "temporal_warning": temporal_warning,
        "baseline_r2": base_r2,
        "baseline_rmse": base_rmse,
        "baseline_mae": base_mae,
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "residuals": (y_test - y_pred).tolist(),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_size_fraction": test_size,
        "random_state": random_state,
        "test_rows": len(X_test),
        "train_rows": len(X_train),
    }
