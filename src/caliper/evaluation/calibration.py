"""Binary probability calibration metrics, reliability bins, and policy gate checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

from caliper.evaluation.thresholds import validate_probability_array
from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus


def _quantile_edges(probs: np.ndarray, n_bins: int) -> np.ndarray:
    """Build monotonic probability bin edges using equal-mass quantiles, handling ties cleanly."""
    raw_edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
    dedup = np.unique(raw_edges)
    if len(dedup) < 2:
        val = float(dedup[0])
        return np.array([val, val], dtype=float)
    dedup[0] = min(float(dedup[0]), float(probs.min()))
    dedup[-1] = max(float(dedup[-1]), float(probs.max()))
    return np.asarray(dedup, dtype=float)


def _bin_calibration_stats(
    y_bin: np.ndarray,
    probs: np.ndarray,
    edges: np.ndarray,
) -> tuple[float, float, list[dict[str, Any]], int, int, float, float]:
    """Compute (ece, mce, reliability_bins, non_empty_bins, sparse_bins, expected_null_noise, debiased_rms_ce)."""
    n_total = len(y_bin)
    num_bins = max(len(edges) - 1, 1)
    reliability_bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    non_empty = 0
    sparse = 0
    expected_null_noise = 0.0
    debiased_sq_sum = 0.0

    for idx in range(num_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        mask = (probs >= low) & (probs <= high) if idx == num_bins - 1 else (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count == 0:
            sparse += 1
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
        non_empty += 1
        if count < 5:
            sparse += 1
        mean_pred = float(probs[mask].mean())
        emp_rate = float(y_bin[mask].mean())
        gap = abs(emp_rate - mean_pred)
        weight = count / n_total
        ece += weight * gap
        mce = max(mce, gap)
        expected_null_noise += weight * math.sqrt((2.0 / math.pi) * max(mean_pred * (1.0 - mean_pred), 0.0) / count)
        binom_var = (emp_rate * (1.0 - emp_rate)) / (count - 1.0) if count > 1 else mean_pred * (1.0 - mean_pred)
        debiased_sq_sum += weight * ((gap * gap) - binom_var)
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
    debiased_rms_ce = math.sqrt(max(0.0, debiased_sq_sum))
    return ece, mce, reliability_bins, non_empty, sparse, expected_null_noise, debiased_rms_ce


def _calibration_null_and_ci(
    bins: list[dict[str, Any]],
    *,
    n_total: int,
    observed_ece: float,
    seed: int = 42,
    n_draws: int = 500,
) -> tuple[float, float, float, float]:
    """Return (null_ece_p95, calibration_null_pvalue, ece_ci_low, ece_ci_high) via parametric binomial draws."""
    non_empty = [b for b in bins if int(b["count"]) > 0]
    if not non_empty or n_total <= 0:
        return 0.0, 1.0, observed_ece, observed_ece
    counts = np.array([int(b["count"]) for b in non_empty], dtype=np.int64)
    p_pred = np.clip(np.array([float(b["mean_predicted_prob"]) for b in non_empty], dtype=float), 0.0, 1.0)
    p_emp = np.clip(np.array([float(b["empirical_positive_rate"]) for b in non_empty], dtype=float), 0.0, 1.0)
    weights = counts / float(n_total)

    rng = np.random.default_rng(seed)
    # Exact calibrated-null binomial draws: K*_b ~ Binomial(n_b, mean_pred_b)
    sim_null_k = rng.binomial(counts[None, :], p_pred[None, :], size=(n_draws, len(counts)))
    sim_null_ece = np.sum(weights[None, :] * np.abs((sim_null_k / counts[None, :]) - p_pred[None, :]), axis=1)
    null_ece_p95 = float(np.quantile(sim_null_ece, 0.95))
    cal_pvalue = float((1.0 + np.sum(sim_null_ece >= (observed_ece - 1e-12))) / (n_draws + 1.0))

    # Bias-centered parametric binomial CI around observed L1 ECE
    sim_obs_k = rng.binomial(counts[None, :], p_emp[None, :], size=(n_draws, len(counts)))
    sim_obs_ece = np.sum(weights[None, :] * np.abs((sim_obs_k / counts[None, :]) - p_pred[None, :]), axis=1)
    bias = float(np.mean(sim_obs_ece)) - observed_ece
    ci_low = max(0.0, float(np.quantile(sim_obs_ece, 0.025)) - bias)
    ci_high = max(ci_low, float(np.quantile(sim_obs_ece, 0.975)) - bias)
    return null_ece_p95, cal_pvalue, ci_low, ci_high


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    *,
    positive_class: Any,
    n_bins: int = 10,
    binning: str = "uniform",
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Brier score, log loss, uniform/quantile ECE, adaptive ECE, and MCE.

    Args:
        y_true: Observed binary class labels.
        y_prob_pos: Predicted probability assigned to ``positive_class`` in ``[0.0, 1.0]``.
        positive_class: Target label mapped to class ``1``.
        n_bins: Number of reliability bins.
        binning: Primary Expected Calibration Error binning scheme (``"uniform"`` or
            equal-mass ``"quantile"``). Both ``uniform_ece`` and ``adaptive_ece`` are reported.

    Returns:
        Dictionary containing ``brier``, ``log_loss``, ``ece``, ``uniform_ece``,
        ``adaptive_ece``, ``mce``, ``binning``, ``bins``, ``non_empty_bins``, and ``sparse_bins``.

    Raises:
        ValueError: If arrays are empty, ``binning`` is unsupported, or probabilities are non-finite.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1; got {n_bins!r}")
    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim != 1:
        raise ValueError(f"Expected 1-D y_true array, got shape {y_true_arr.shape}.")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute calibration metrics on empty arrays.")
    norm_binning = binning.strip().lower()
    if norm_binning not in {"uniform", "quantile"}:
        raise ValueError(f"binning must be 'uniform' or 'quantile'; got {binning!r}")
    y_bin = (y_true_arr == positive_class).astype(int)
    probs = validate_probability_array(y_prob_pos, expected_len=len(y_true_arr), require_1d=True)

    brier = float(brier_score_loss(y_bin, probs))
    clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    loss = float(log_loss(y_bin, np.column_stack([1.0 - clipped, clipped]), labels=[0, 1]))

    u_edges = np.linspace(0.0, 1.0, n_bins + 1)
    q_edges = _quantile_edges(probs, n_bins)
    u_ece, u_mce, u_bins, u_non_empty, u_sparse, u_noise, u_deb_rms = _bin_calibration_stats(y_bin, probs, u_edges)
    q_ece, q_mce, q_bins, q_non_empty, q_sparse, q_noise, q_deb_rms = _bin_calibration_stats(y_bin, probs, q_edges)

    if norm_binning == "quantile":
        ece, mce, bins, non_empty, sparse, null_noise, debiased_rms = (
            q_ece,
            q_mce,
            q_bins,
            q_non_empty,
            q_sparse,
            q_noise,
            q_deb_rms,
        )
    else:
        ece, mce, bins, non_empty, sparse, null_noise, debiased_rms = (
            u_ece,
            u_mce,
            u_bins,
            u_non_empty,
            u_sparse,
            u_noise,
            u_deb_rms,
        )

    finite_sample_reliable = bool(len(y_bin) >= 10 * n_bins and sparse < max(2, n_bins // 2) and null_noise <= 0.06)
    null_ece_p95, cal_null_pvalue, ece_ci_low, ece_ci_high = _calibration_null_and_ci(
        bins,
        n_total=len(y_bin),
        observed_ece=float(ece),
        seed=seed,
    )

    return {
        "n_rows": int(len(y_bin)),
        "n_positives": int(y_bin.sum()),
        "n_bins": int(n_bins),
        "binning": norm_binning,
        "brier_score": round(brier, 6),
        "log_loss": round(loss, 6),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "uniform_ece": round(float(u_ece), 6),
        "adaptive_ece": round(float(q_ece), 6),
        "debiased_rms_ce": round(float(debiased_rms), 6),
        "expected_null_ece_noise": round(float(null_noise), 6),
        "null_ece_p95": round(float(null_ece_p95), 6),
        "calibration_null_pvalue": round(float(cal_null_pvalue), 6),
        "ece_ci_low": round(float(ece_ci_low), 6),
        "ece_ci_high": round(float(ece_ci_high), 6),
        "finite_sample_reliable": finite_sample_reliable,
        "non_empty_bins": int(non_empty),
        "sparse_bins": int(sparse),
        "reliability_bins": bins,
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
    seed: int = 42,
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
        binning=policy.calibration_binning,
        seed=seed,
    )
    holdout_metrics = compute_calibration_metrics(
        y_test_true,
        calibrated_test_proba[:, pos_idx],
        positive_class=positive_class,
        n_bins=policy.calibration_bins,
        binning=policy.calibration_binning,
        seed=seed,
    )

    holdout_ece = float(holdout_metrics["ece"])
    holdout_noise_floor = float(holdout_metrics["expected_null_ece_noise"])
    holdout_null_p95 = float(holdout_metrics["null_ece_p95"])
    holdout_null_pvalue = float(holdout_metrics["calibration_null_pvalue"])
    holdout_pos = int(holdout_metrics["n_positives"])
    holdout_neg = int(holdout_metrics["n_rows"]) - holdout_pos
    insufficient_holdout = (
        holdout_pos < 5 or holdout_neg < 5 or (policy.max_ece > 0.0 and holdout_noise_floor >= policy.max_ece)
    )
    bin_note = (
        f" Note: {holdout_metrics['sparse_bins']}/{policy.calibration_bins} uniform bins have <5 samples; consider calibration_binning='quantile'."
        if policy.calibration_binning == "uniform"
        and int(holdout_metrics["sparse_bins"]) >= max(2, policy.calibration_bins // 2)
        else None
    )
    sufficient_evidence = not insufficient_holdout
    if insufficient_holdout:
        status = CheckStatus.SKIPPED
        insufficient_reason = (
            f"Holdout sample lacks statistical power for max_ece={policy.max_ece:.4f}: "
            f"expected finite-sample null ECE noise={holdout_noise_floor:.4f} "
            f"(n_holdout={holdout_metrics['n_rows']}, positives={holdout_pos}, bins={policy.calibration_bins})."
        )
        msg = f"Calibration gate inconclusive (SKIPPED): {insufficient_reason}"
        summary_status = "SKIPPED"
    elif holdout_ece <= policy.max_ece:
        status = CheckStatus.PASS
        summary_status = "PASS"
        msg = (
            f"Cross-fitted {policy.calibration_method} calibration holdout {policy.calibration_binning} ECE={holdout_ece:.4f} "
            f"(95% CI [{holdout_metrics['ece_ci_low']:.4f}, {holdout_metrics['ece_ci_high']:.4f}], "
            f"adaptive_ece={holdout_metrics['adaptive_ece']:.4f}, null_ece_p95={holdout_null_p95:.4f}, "
            f"Brier={holdout_metrics['brier_score']:.4f}, log_loss={holdout_metrics['log_loss']:.4f}) "
            f"<= max_ece={policy.max_ece:.4f}."
        )
    elif holdout_null_pvalue >= 0.05:
        status = CheckStatus.SKIPPED
        sufficient_evidence = False
        summary_status = "SKIPPED"
        msg = (
            f"Calibration gate inconclusive (SKIPPED): holdout {policy.calibration_binning} ECE={holdout_ece:.4f} "
            f"> max_ece={policy.max_ece:.4f}, but is indistinguishable from calibrated finite-sample noise "
            f"(calibration_null_pvalue={holdout_null_pvalue:.4f} >= 0.05, null_ece_p95={holdout_null_p95:.4f}, "
            f"debiased_rms_ce={holdout_metrics['debiased_rms_ce']:.4f})."
        )
    else:
        status = CheckStatus.FAIL
        summary_status = "FAIL"
        msg = (
            f"Cross-fitted {policy.calibration_method} calibration holdout {policy.calibration_binning} ECE={holdout_ece:.4f} "
            f"(95% CI [{holdout_metrics['ece_ci_low']:.4f}, {holdout_metrics['ece_ci_high']:.4f}], "
            f"adaptive_ece={holdout_metrics['adaptive_ece']:.4f}, null_ece_p95={holdout_null_p95:.4f}, "
            f"calibration_null_pvalue={holdout_null_pvalue:.4f} < 0.05, "
            f"Brier={holdout_metrics['brier_score']:.4f}, log_loss={holdout_metrics['log_loss']:.4f}) "
            f"> max_ece={policy.max_ece:.4f}."
        )
    summary: dict[str, Any] = {
        "status": summary_status,
        "method": policy.calibration_method,
        "binning": policy.calibration_binning,
        "positive_class": str(positive_class),
        "oof": oof_metrics,
        "holdout": holdout_metrics,
    }
    if bin_note:
        summary["note"] = bin_note.strip()
    details_payload: dict[str, Any] = {
        "binning": policy.calibration_binning,
        "oof_ece": oof_metrics["ece"],
        "oof_brier_score": oof_metrics["brier_score"],
        "oof_log_loss": oof_metrics["log_loss"],
        "holdout_ece": holdout_ece,
        "holdout_uniform_ece": holdout_metrics["uniform_ece"],
        "holdout_adaptive_ece": holdout_metrics["adaptive_ece"],
        "holdout_debiased_rms_ce": holdout_metrics["debiased_rms_ce"],
        "holdout_expected_null_ece_noise": holdout_noise_floor,
        "holdout_null_ece_p95": holdout_null_p95,
        "holdout_calibration_null_pvalue": holdout_null_pvalue,
        "holdout_ece_ci_low": holdout_metrics["ece_ci_low"],
        "holdout_ece_ci_high": holdout_metrics["ece_ci_high"],
        "holdout_finite_sample_reliable": holdout_metrics["finite_sample_reliable"],
        "holdout_non_empty_bins": holdout_metrics["non_empty_bins"],
        "holdout_sparse_bins": holdout_metrics["sparse_bins"],
        "holdout_brier_score": holdout_metrics["brier_score"],
        "holdout_log_loss": holdout_metrics["log_loss"],
    }
    if bin_note:
        details_payload["note"] = bin_note.strip()
    result = CheckResult(
        check_id="calibration",
        status=status,
        message=msg,
        metric=holdout_ece,
        threshold=policy.max_ece,
        check_version="1",
        sufficient_evidence=sufficient_evidence,
        evidence={
            "method": policy.calibration_method,
            "binning": policy.calibration_binning,
            "n_oof_rows": oof_metrics["n_rows"],
            "n_holdout_rows": holdout_metrics["n_rows"],
            "n_holdout_positives": holdout_pos,
            "expected_null_ece_noise": holdout_noise_floor,
            "null_ece_p95": holdout_null_p95,
            "calibration_null_pvalue": holdout_null_pvalue,
            "ece_ci_low": holdout_metrics["ece_ci_low"],
            "ece_ci_high": holdout_metrics["ece_ci_high"],
            "min_fold_train_positives": min_fold_train_positives,
            "n_bins": policy.calibration_bins,
        },
        details=details_payload,
    )
    return result, summary
