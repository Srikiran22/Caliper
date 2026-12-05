"""Regression evaluation, dummy baseline, residual analysis, and holdout gating."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from caliper.evaluation.calibration import evaluate_calibration_gate
from caliper.evaluation.slices import evaluate_slices
from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus
from caliper.splitting.crossfit import build_cv_splits, collect_oof_predictions

_SUPPORTED_REGRESSION_METRICS = frozenset({"rmse", "mae", "r2"})


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(max(mse, 0.0)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0
    residuals = y_true - y_pred
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "r2": round(r2, 6),
        "residual_mean": round(float(np.mean(residuals)), 6),
        "residual_std": round(float(np.std(residuals)), 6),
        "residual_abs_p95": round(float(np.percentile(np.abs(residuals), 95)), 6),
    }


def evaluate_regression_task(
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
    """Run leak-free OOF CV, holdout regression scoring, baseline lift, and residual slices."""
    primary_metric = policy.metric or "rmse"
    if primary_metric not in _SUPPORTED_REGRESSION_METRICS:
        raise ValueError(
            f"Metric {primary_metric!r} is not supported for Regression. "
            f"Choose from: {', '.join(sorted(_SUPPORTED_REGRESSION_METRICS))}"
        )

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
        problem_type="Regression",
        strategy=strategy,
        groups=groups_train,
        seed=seed,
    )

    pipe = estimator_factory()
    pipe.fit(X_train, y_train)
    y_pred = np.asarray(pipe.predict(X_test), dtype=float)
    y_test_arr = y_test.to_numpy(dtype=float)

    holdout_metrics = _compute_regression_metrics(y_test_arr, y_pred)
    holdout_metrics["cv_folds_completed"] = crossfit.n_folds_completed
    holdout_metrics["cv_folds_skipped"] = crossfit.skipped_folds
    holdout_metrics["oof_coverage_fraction"] = round(crossfit.coverage_fraction, 6)
    if len(crossfit.oof_indices) > 0:
        oof_metrics = _compute_regression_metrics(
            y_train.iloc[crossfit.oof_indices].to_numpy(dtype=float),
            np.asarray(crossfit.oof_predictions, dtype=float),
        )
        holdout_metrics["oof_rmse"] = oof_metrics["rmse"]
        holdout_metrics["oof_mae"] = oof_metrics["mae"]
        holdout_metrics["oof_r2"] = oof_metrics["r2"]

    prep = pipe.named_steps.get("preprocessor")
    dummy: Any = (
        Pipeline(steps=[("preprocessor", clone(prep)), ("dummy", DummyRegressor(strategy="mean"))])
        if prep is not None
        else DummyRegressor(strategy="mean")
    )
    dummy.fit(X_train, y_train)
    dummy_pred = np.asarray(dummy.predict(X_test), dtype=float)
    baseline_metrics = _compute_regression_metrics(y_test_arr, dummy_pred)

    cand_val = float(holdout_metrics[primary_metric])
    base_val = float(baseline_metrics[primary_metric])
    lift = cand_val - base_val if primary_metric == "r2" else (base_val - cand_val) / max(base_val, 1e-9)

    lift_passed = lift > 0.0 if policy.min_lift_over_baseline == 0.0 else lift >= policy.min_lift_over_baseline
    lift_check = CheckResult(
        check_id="baseline_lift",
        status=CheckStatus.PASS if lift_passed else CheckStatus.FAIL,
        message=(
            f"Candidate {primary_metric}={cand_val:.4f} vs dummy_mean={base_val:.4f} "
            f"(relative_lift={lift:+.4f})."
        ),
        metric=round(lift, 6),
        threshold=policy.min_lift_over_baseline,
        check_version="1",
        sufficient_evidence=True,
        evidence={"metric": primary_metric, "candidate": cand_val, "baseline": base_val},
    )

    perf_failures: list[str] = []
    threshold_val: float | None = None
    if policy.max_holdout_rmse is not None:
        threshold_val = policy.max_holdout_rmse
        if float(holdout_metrics["rmse"]) > policy.max_holdout_rmse:
            perf_failures.append(f"rmse={holdout_metrics['rmse']:.4f} > max_holdout_rmse={policy.max_holdout_rmse:.4f}")
    if policy.max_holdout_mae is not None:
        threshold_val = policy.max_holdout_mae
        if float(holdout_metrics["mae"]) > policy.max_holdout_mae:
            perf_failures.append(f"mae={holdout_metrics['mae']:.4f} > max_holdout_mae={policy.max_holdout_mae:.4f}")
    if policy.min_holdout_r2 is not None:
        threshold_val = policy.min_holdout_r2
        if float(holdout_metrics["r2"]) < policy.min_holdout_r2:
            perf_failures.append(f"r2={holdout_metrics['r2']:.4f} < min_holdout_r2={policy.min_holdout_r2:.4f}")

    perf_check = CheckResult(
        check_id="holdout_performance",
        status=CheckStatus.FAIL if perf_failures else CheckStatus.PASS,
        message="; ".join(perf_failures) if perf_failures else f"Holdout {primary_metric}={cand_val:.4f} satisfies policy.",
        metric=round(cand_val, 6),
        threshold=threshold_val,
        check_version="1",
        sufficient_evidence=len(y_test_arr) > 0,
        evidence={"metric": primary_metric, "n_holdout_rows": int(len(y_test_arr))},
    )

    cal_check, cal_summary = evaluate_calibration_gate(
        problem_type="Regression",
        classes=[],
        has_predict_proba=False,
        policy=policy,
        positive_class=None,
        y_oof_true=None,
        calibrated_oof_proba=None,
        y_test_true=y_test_arr,
        calibrated_test_proba=None,
        calibration_applied=False,
        calibration_skipped_reason=None,
        min_fold_train_positives=None,
    )

    slice_check, slice_summary = evaluate_slices(
        X_test,
        y_test_arr,
        y_pred,
        problem_type="Regression",
        policy=policy,
        slice_cols=slice_cols,
        groups=groups_test,
        seed=seed,
    )

    return {
        "primary_metric": primary_metric,
        "metric_source": "policy" if policy.metric is not None else "default",
        "metrics": holdout_metrics,
        "baseline": {
            "strategy": "mean",
            "metrics": baseline_metrics,
            "lift": round(lift, 6),
        },
        "threshold": None,
        "calibration": cal_summary,
        "slices": slice_summary,
        "checks": [perf_check, lift_check, cal_check, slice_check],
        "notes": [*split_notes, *crossfit.notes],
    }
