"""Classification evaluation, baseline comparison, calibration, and holdout gating."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from caliper.evaluation.calibration import evaluate_calibration_gate
from caliper.evaluation.slices import evaluate_slices
from caliper.evaluation.thresholds import (
    evaluate_classification_metrics,
    resolve_positive_class,
    select_oof_threshold,
)
from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus
from caliper.splitting.crossfit import build_cv_splits, collect_oof_predictions

_SUPPORTED_CLASSIFICATION_METRICS = frozenset({"f1", "f1_macro", "accuracy", "roc_auc", "pr_auc", "mcc"})


def _align_test_proba(model: Any, X_test: pd.DataFrame, classes: list[Any]) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    try:
        raw = np.asarray(model.predict_proba(X_test), dtype=float)
    except Exception:
        return None
    model_classes = list(model.classes_) if hasattr(model, "classes_") else classes
    if model_classes == classes:
        return raw
    order = [model_classes.index(c) for c in classes]
    return raw[:, order]


def _extract_primary_metric(metrics: dict[str, Any], metric_name: str) -> float | None:
    val = metrics.get(metric_name)
    if val is None:
        return None
    return float(val)


def _fit_calibrated_test_proba(
    estimator_factory: Callable[[], Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    *,
    classes: list[Any],
    pos_class: Any | None,
    cv_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    policy: EvaluationPolicy,
    cal_applied: bool,
    cal_skip_reason: str | None,
) -> tuple[np.ndarray | None, bool, str | None]:
    if not (cal_applied and len(classes) == 2 and pos_class is not None):
        return None, cal_applied, cal_skip_reason

    valid_train_splits = [
        (tr, val) for tr, val in cv_splits if set(y_train.iloc[tr].unique()) == set(classes) and len(val) > 0
    ]
    if len(valid_train_splits) < 2:
        return None, False, "Fewer than 2 complete training CV folds available for final calibration."

    try:
        cal_model = CalibratedClassifierCV(
            estimator=estimator_factory(),
            method=policy.calibration_method,
            cv=valid_train_splits,
        )
        cal_model.fit(X_train, y_train)
        return _align_test_proba(cal_model, X_test, classes), True, cal_skip_reason
    except Exception as exc:
        return None, False, f"Final calibrated fit failed: {exc}"


def _build_classification_gate_checks(
    holdout_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    primary_metric: str,
    policy: EvaluationPolicy,
    n_holdout: int,
) -> tuple[CheckResult, CheckResult, float]:
    candidate_primary = _extract_primary_metric(holdout_metrics, primary_metric)
    baseline_primary = _extract_primary_metric(baseline_metrics, primary_metric)
    if candidate_primary is None or baseline_primary is None:
        lift = 0.0
        lift_check = CheckResult(
            check_id="baseline_lift",
            status=CheckStatus.NOT_APPLICABLE,
            message=f"Primary metric '{primary_metric}' is unavailable for baseline lift comparison.",
            metric=None,
            threshold=policy.min_lift_over_baseline,
            check_version="1",
            sufficient_evidence=False,
            evidence={
                "metric": primary_metric,
                "candidate_score": None if candidate_primary is None else round(candidate_primary, 6),
                "baseline_score": None if baseline_primary is None else round(baseline_primary, 6),
            },
        )
    else:
        lift = float(candidate_primary - baseline_primary)
        lift_passed = lift > 0.0 if policy.min_lift_over_baseline == 0.0 else lift >= policy.min_lift_over_baseline

        lift_check = CheckResult(
            check_id="baseline_lift",
            status=CheckStatus.PASS if lift_passed else CheckStatus.FAIL,
            message=(
                f"Candidate {primary_metric}={candidate_primary:.4f} vs dummy={baseline_primary:.4f} "
                f"(lift={lift:+.4f}, required={'> 0.0' if policy.min_lift_over_baseline == 0.0 else f'>= {policy.min_lift_over_baseline:.4f}'})."
            ),
            metric=round(lift, 6),
            threshold=policy.min_lift_over_baseline,
            check_version="1",
            sufficient_evidence=True,
            evidence={
                "metric": primary_metric,
                "candidate_score": round(candidate_primary, 6),
                "baseline_score": round(baseline_primary, 6),
            },
        )

    perf_failures: list[str] = []
    threshold_val: float | None = None
    if policy.min_holdout_f1 is not None:
        threshold_val = policy.min_holdout_f1
        if float(holdout_metrics["f1"]) < policy.min_holdout_f1:
            perf_failures.append(f"f1={holdout_metrics['f1']:.4f} < min_holdout_f1={policy.min_holdout_f1:.4f}")
    if policy.min_holdout_metric is not None:
        threshold_val = policy.min_holdout_metric
        if candidate_primary is not None and candidate_primary < policy.min_holdout_metric:
            perf_failures.append(
                f"{primary_metric}={candidate_primary:.4f} < min_holdout_metric={policy.min_holdout_metric:.4f}"
            )
    perf_status: CheckStatus
    perf_message: str
    perf_metric: float | None
    perf_sufficient: bool
    if candidate_primary is None:
        perf_status = CheckStatus.FAIL if perf_failures else CheckStatus.NOT_APPLICABLE
        perf_message = "; ".join(perf_failures) if perf_failures else f"Holdout {primary_metric} is unavailable."
        perf_metric = None
        perf_sufficient = False
    else:
        perf_status = CheckStatus.FAIL if perf_failures else CheckStatus.PASS
        perf_message = (
            "; ".join(perf_failures)
            if perf_failures
            else f"Holdout {primary_metric}={candidate_primary:.4f} satisfies policy."
        )
        perf_metric = round(candidate_primary, 6)
        perf_sufficient = n_holdout > 0
    perf_check = CheckResult(
        check_id="holdout_performance",
        status=perf_status,
        message=perf_message,
        metric=perf_metric,
        threshold=threshold_val,
        check_version="1",
        sufficient_evidence=perf_sufficient,
        evidence={"metric": primary_metric, "n_holdout_rows": int(n_holdout)},
    )
    return perf_check, lift_check, lift


def evaluate_classification_task(
    estimator_factory: Callable[[], Pipeline],
    *,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    strategy: str,
    groups_train: np.ndarray | None,
    n_splits: int,
    seed: int,
    policy: EvaluationPolicy,
    slice_cols: Sequence[str] = (),
    groups_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run leak-free OOF cross-fitting, calibration, OOF threshold freezing, and holdout checks."""
    primary_metric = policy.metric or "f1_macro"
    if primary_metric not in _SUPPORTED_CLASSIFICATION_METRICS:
        raise ValueError(
            f"Metric {primary_metric!r} is not supported for Classification. "
            f"Choose from: {', '.join(sorted(_SUPPORTED_CLASSIFICATION_METRICS))}"
        )

    try:
        classes = sorted(pd.Series(y_train).dropna().unique().tolist())
    except TypeError:
        classes = sorted(pd.Series(y_train).dropna().unique().tolist(), key=str)

    pos_class = resolve_positive_class(classes, policy.positive_class) if len(classes) == 2 else None

    cv_splits, split_notes = build_cv_splits(
        X_train,
        y_train,
        strategy=strategy,
        n_splits=n_splits,
        groups=groups_train,
        seed=seed,
    )

    crossfit = collect_oof_predictions(
        estimator_factory,
        X_train,
        y_train,
        splits=cv_splits,
        problem_type="Classification",
        classes=classes,
        strategy=strategy,
        groups=groups_train,
        calibration_method=policy.calibration_method if policy.calibration_method != "none" else None,
        min_calibration_positives=policy.min_calibration_positives,
        positive_class=pos_class,
        seed=seed,
    )

    y_oof_true = y_train.iloc[crossfit.oof_indices].to_numpy() if len(crossfit.oof_indices) > 0 else np.asarray([])
    threshold_proba = crossfit.calibrated_oof_proba if crossfit.calibrated_oof_proba is not None else crossfit.oof_proba
    threshold_info = select_oof_threshold(
        y_oof_true,
        threshold_proba,
        classes,
        metric=policy.threshold_metric,
        positive_class=pos_class,
    )
    frozen_threshold = float(threshold_info["threshold"])

    # Fit final pipeline strictly on X_train, y_train.
    base_pipe = estimator_factory()
    base_pipe.fit(X_train, y_train)
    raw_test_pred = np.asarray(base_pipe.predict(X_test))
    raw_test_proba = _align_test_proba(base_pipe, X_test, classes)
    has_predict_proba = raw_test_proba is not None

    cal_test_proba, cal_applied, cal_skip_reason = _fit_calibrated_test_proba(
        estimator_factory,
        X_train,
        y_train,
        X_test,
        classes=classes,
        pos_class=pos_class,
        cv_splits=cv_splits,
        policy=policy,
        cal_applied=crossfit.calibration_applied,
        cal_skip_reason=crossfit.calibration_skipped_reason,
    )

    eval_test_proba = cal_test_proba if cal_test_proba is not None else raw_test_proba
    y_test_arr = y_test.to_numpy()
    holdout_metrics = evaluate_classification_metrics(
        y_test_arr,
        raw_test_pred,
        eval_test_proba,
        classes,
        threshold=frozen_threshold,
        positive_class=pos_class,
    )

    if len(classes) == 2 and pos_class is not None:
        train_pos = int((y_train.to_numpy() == pos_class).sum())
        holdout_pos = int((y_test_arr == pos_class).sum())
        holdout_metrics["train_positives"] = train_pos
        holdout_metrics["train_prevalence"] = round(float(train_pos / max(len(y_train), 1)), 6)
        holdout_metrics["holdout_positives"] = holdout_pos
        holdout_metrics["holdout_prevalence"] = round(float(holdout_pos / max(len(y_test_arr), 1)), 6)
    else:
        holdout_metrics["train_class_counts"] = {str(k): int(v) for k, v in y_train.value_counts().items()}
        holdout_metrics["holdout_class_counts"] = {str(k): int(v) for k, v in y_test.value_counts().items()}

    holdout_metrics["cv_folds_completed"] = crossfit.n_folds_completed
    holdout_metrics["cv_folds_skipped"] = crossfit.skipped_folds
    holdout_metrics["oof_coverage_fraction"] = round(crossfit.coverage_fraction, 6)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = np.asarray(dummy.predict(X_test))
    dummy_proba = _align_test_proba(dummy, X_test, classes)
    baseline_metrics = evaluate_classification_metrics(
        y_test_arr,
        dummy_pred,
        dummy_proba,
        classes,
        threshold=0.50,
        positive_class=pos_class,
    )

    perf_check, lift_check, lift = _build_classification_gate_checks(
        holdout_metrics,
        baseline_metrics,
        primary_metric=primary_metric,
        policy=policy,
        n_holdout=len(y_test_arr),
    )

    cal_check, cal_summary = evaluate_calibration_gate(
        problem_type="Classification",
        classes=classes,
        has_predict_proba=has_predict_proba,
        policy=policy,
        positive_class=pos_class,
        y_oof_true=y_oof_true,
        calibrated_oof_proba=crossfit.calibrated_oof_proba,
        y_test_true=y_test_arr,
        calibrated_test_proba=cal_test_proba,
        calibration_applied=cal_applied,
        calibration_skipped_reason=cal_skip_reason,
        min_fold_train_positives=crossfit.min_fold_train_positives,
        seed=seed,
    )

    # Holdout predicted labels after frozen threshold for slice evaluation.
    if len(classes) == 2 and eval_test_proba is not None and pos_class is not None:
        pos_idx = classes.index(pos_class)
        neg_idx = 1 - pos_idx
        slice_preds = np.where(eval_test_proba[:, pos_idx] >= frozen_threshold, classes[pos_idx], classes[neg_idx])
    else:
        slice_preds = raw_test_pred

    slice_check, slice_summary = evaluate_slices(
        X_test,
        y_test_arr,
        slice_preds,
        problem_type="Classification",
        policy=policy,
        positive_class=pos_class,
        slice_cols=slice_cols,
        groups=groups_test,
        seed=seed,
    )
    slice_notes = list(slice_summary.get("notes", []))

    return {
        "primary_metric": primary_metric,
        "metric_source": "policy" if policy.metric is not None else "default",
        "metrics": holdout_metrics,
        "baseline": {
            "strategy": "most_frequent",
            "metrics": baseline_metrics,
            "lift": round(lift, 6),
        },
        "threshold": threshold_info,
        "calibration": cal_summary,
        "slices": slice_summary,
        "checks": [perf_check, lift_check, cal_check, slice_check],
        "notes": [*split_notes, *crossfit.notes, *slice_notes],
    }
