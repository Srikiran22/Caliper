"""Binary probability calibration metrics, reliability bins, and policy gate checks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    *,
    positive_class: Any,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, log loss, ECE, MCE, and uniform-width reliability bin data."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute calibration metrics on empty arrays.")
    y_bin = (np.asarray(y_true) == positive_class).astype(int)
    probs = np.clip(np.asarray(y_prob_pos, dtype=float), 0.0, 1.0)
    if not np.isfinite(probs).all():
        raise ValueError("Predicted probabilities contain non-finite values.")

    brier = float(brier_score_loss(y_bin, probs))
    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    loss = float(log_loss(y_bin, np.column_stack([1.0 - clipped, clipped]), labels=[0, 1]))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability_bins: list[dict[str, Any]] = []
    n_total = len(y_bin)
    ece = 0.0
    mce = 0.0

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        mask = (probs >= low) & (probs <= high) if idx == n_bins - 1 else (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count == 0:
            reliability_bins.append(
                {
                    "bin_index": idx,
                    "lower": round(low, 6),
                    "upper": round(high, 6),
                    "count": 0,
                    "mean_predicted_prob": None,
                    "empirical_positive_rate": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_pred = float(probs[mask].mean())
        emp_rate = float(y_bin[mask].mean())
        gap = abs(emp_rate - mean_pred)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        reliability_bins.append(
            {
                "bin_index": idx,
                "lower": round(low, 6),
                "upper": round(high, 6),
                "count": count,
                "mean_predicted_prob": round(mean_pred, 6),
                "empirical_positive_rate": round(emp_rate, 6),
                "abs_gap": round(gap, 6),
            }
        )

    return {
        "n_rows": int(n_total),
        "n_positives": int(y_bin.sum()),
        "n_bins": int(n_bins),
        "binning": "uniform",
        "brier_score": round(brier, 6),
        "log_loss": round(loss, 6),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "reliability_bins": reliability_bins,
    }


def evaluate_calibration_gate(
    *,
    problem_type: str,
    classes: Sequence[Any],
    has_predict_proba: bool,
    policy: EvaluationPolicy,
    positive_class: Any | None,
    y_oof_true: np.ndarray | None,
    calibrated_oof_proba: np.ndarray | None,
    y_test_true: np.ndarray,
    calibrated_test_proba: np.ndarray | None,
    calibration_applied: bool,
    calibration_skipped_reason: str | None,
    min_fold_train_positives: int | None,
) -> tuple[CheckResult, dict[str, Any]]:
    """Build the calibration CheckResult and detailed reliability summary."""
    if problem_type != "Classification":
        result = CheckResult(
            check_id="calibration",
            status=CheckStatus.NOT_APPLICABLE,
            message="Calibration is not applicable to regression tasks.",
            check_version="1",
            sufficient_evidence=True,
            evidence={"problem_type": problem_type},
        )
        return result, {"status": "NOT_APPLICABLE", "reason": result.message}

    if len(classes) != 2:
        result = CheckResult(
            check_id="calibration",
            status=CheckStatus.NOT_APPLICABLE,
            message=f"Binary calibration check is not applicable for {len(classes)} classes.",
            check_version="1",
            sufficient_evidence=True,
            evidence={"n_classes": len(classes)},
        )
        return result, {"status": "NOT_APPLICABLE", "reason": result.message}

    if not has_predict_proba:
        result = CheckResult(
            check_id="calibration",
            status=CheckStatus.NOT_APPLICABLE,
            message="Estimator does not expose predict_proba(); probability calibration is not applicable.",
            check_version="1",
            sufficient_evidence=True,
            evidence={"has_predict_proba": False},
        )
        return result, {"status": "NOT_APPLICABLE", "reason": result.message}

    if policy.calibration_method == "none":
        result = CheckResult(
            check_id="calibration",
            status=CheckStatus.NOT_APPLICABLE,
            message="Probability calibration disabled by policy (calibration_method='none').",
            check_version="1",
            sufficient_evidence=True,
            evidence={"method": "none"},
        )
        return result, {"status": "NOT_APPLICABLE", "reason": result.message}

    if (
        not calibration_applied
        or calibrated_oof_proba is None
        or calibrated_test_proba is None
        or y_oof_true is None
        or positive_class is None
    ):
        reason = calibration_skipped_reason or (
            f"Insufficient positive examples per training fold ({min_fold_train_positives}) "
            f"for min_calibration_positives={policy.min_calibration_positives}."
        )
        result = CheckResult(
            check_id="calibration",
            status=CheckStatus.SKIPPED,
            message=f"Calibration skipped: {reason}",
            threshold=policy.max_ece,
            check_version="1",
            sufficient_evidence=False,
            evidence={
                "method": policy.calibration_method,
                "min_fold_train_positives": min_fold_train_positives,
                "min_calibration_positives": policy.min_calibration_positives,
            },
            details={"reason": reason},
        )
        return result, {"status": "SKIPPED", "reason": reason}

    pos_idx = list(classes).index(positive_class)
    oof_metrics = compute_calibration_metrics(
        y_oof_true,
        calibrated_oof_proba[:, pos_idx],
        positive_class=positive_class,
        n_bins=policy.calibration_bins,
    )
    holdout_metrics = compute_calibration_metrics(
        y_test_true,
        calibrated_test_proba[:, pos_idx],
        positive_class=positive_class,
        n_bins=policy.calibration_bins,
    )

    holdout_ece = float(holdout_metrics["ece"])
    passed = holdout_ece <= policy.max_ece
    status = CheckStatus.PASS if passed else CheckStatus.FAIL
    msg = (
        f"Cross-fitted {policy.calibration_method} calibration holdout ECE={holdout_ece:.4f} "
        f"(Brier={holdout_metrics['brier_score']:.4f}, log_loss={holdout_metrics['log_loss']:.4f}) "
        f"{'<=' if passed else '>'} max_ece={policy.max_ece:.4f}."
    )
    summary = {
        "status": status.value,
        "method": policy.calibration_method,
        "positive_class": str(positive_class),
        "oof": oof_metrics,
        "holdout": holdout_metrics,
    }
    result = CheckResult(
        check_id="calibration",
        status=status,
        message=msg,
        metric=holdout_ece,
        threshold=policy.max_ece,
        check_version="1",
        sufficient_evidence=True,
        evidence={
            "method": policy.calibration_method,
            "n_oof_rows": oof_metrics["n_rows"],
            "n_holdout_rows": holdout_metrics["n_rows"],
            "min_fold_train_positives": min_fold_train_positives,
            "n_bins": policy.calibration_bins,
        },
        details={
            "oof_ece": oof_metrics["ece"],
            "oof_brier_score": oof_metrics["brier_score"],
            "oof_log_loss": oof_metrics["log_loss"],
            "holdout_ece": holdout_ece,
            "holdout_brier_score": holdout_metrics["brier_score"],
            "holdout_log_loss": holdout_metrics["log_loss"],
        },
    )
    return result, summary
