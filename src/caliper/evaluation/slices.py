"""Bounded worst-slice evaluation with bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus


@dataclass(frozen=True)
class _CandidateSlice:
    name: str
    feature: str
    depth: int
    pre_specified: bool
    mask: np.ndarray


def _column_slices(
    series: pd.Series,
    col_name: str,
    *,
    pre_specified: bool,
    max_per_col: int = 8,
) -> list[_CandidateSlice]:
    out: list[_CandidateSlice] = []
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        non_null = series.dropna()
        if non_null.nunique() < 4:
            for val in list(non_null.value_counts().index)[:max_per_col]:
                mask = (series == val).fillna(False).to_numpy(dtype=bool)
                out.append(
                    _CandidateSlice(
                        name=f"{col_name} == {val}",
                        feature=col_name,
                        depth=1,
                        pre_specified=pre_specified,
                        mask=mask,
                    )
                )
            return out
        try:
            bins = pd.qcut(series, q=4, duplicates="drop")
        except (ValueError, TypeError):
            return out
        for interval in bins.cat.categories[:max_per_col]:
            mask = (bins == interval).fillna(False).to_numpy(dtype=bool)
            out.append(
                _CandidateSlice(
                    name=f"{col_name} in {interval}",
                    feature=col_name,
                    depth=1,
                    pre_specified=pre_specified,
                    mask=mask,
                )
            )
        return out

    vc = series.astype(object).where(~series.isna(), "__MISSING__").value_counts()
    if not pre_specified and len(vc) > 20:
        return out
    for val in list(vc.index)[:max_per_col]:
        if val == "__MISSING__":
            mask = series.isna().to_numpy(dtype=bool)
            label = f"{col_name} is NULL"
        else:
            mask = (series.astype(object) == val).fillna(False).to_numpy(dtype=bool)
            label = f"{col_name} == {val!r}"
        out.append(
            _CandidateSlice(
                name=label,
                feature=col_name,
                depth=1,
                pre_specified=pre_specified,
                mask=mask,
            )
        )
    return out


def _generate_bounded_slices(
    X_eval: pd.DataFrame,
    *,
    slice_cols: Sequence[str],
    min_rows: int,
    max_slices: int,
) -> tuple[list[_CandidateSlice], int]:
    n_total = len(X_eval)
    declared = [c for c in slice_cols if c in X_eval.columns]
    declared_set = set(declared)
    other_cols = [c for c in X_eval.columns if c not in declared_set]

    depth1_all: list[_CandidateSlice] = []
    for col in declared:
        depth1_all.extend(_column_slices(X_eval[col], str(col), pre_specified=True))
    for col in other_cols[:10]:
        depth1_all.extend(_column_slices(X_eval[col], str(col), pre_specified=False))

    valid_d1: list[_CandidateSlice] = []
    skipped_small = 0
    seen_masks: set[bytes] = set()
    for sl in depth1_all:
        count = int(sl.mask.sum())
        if count < min_rows or count >= n_total:
            if 0 < count < min_rows:
                skipped_small += 1
            continue
        key = sl.mask.tobytes()
        if key in seen_masks:
            continue
        seen_masks.add(key)
        valid_d1.append(sl)

    # Prioritize pre-specified cohort slices first, then larger support slices.
    valid_d1.sort(key=lambda s: (0 if s.pre_specified else 1, -int(s.mask.sum()), s.name))

    selected: list[_CandidateSlice] = valid_d1[:max_slices]
    if len(selected) < max_slices and len(valid_d1) >= 2:
        top_for_d2 = valid_d1[: min(6, len(valid_d1))]
        for i in range(len(top_for_d2)):
            for j in range(i + 1, len(top_for_d2)):
                if len(selected) >= max_slices:
                    break
                a = top_for_d2[i]
                b = top_for_d2[j]
                if a.feature == b.feature:
                    continue
                comb_mask = a.mask & b.mask
                count = int(comb_mask.sum())
                if count < min_rows or count >= n_total:
                    if 0 < count < min_rows:
                        skipped_small += 1
                    continue
                key = comb_mask.tobytes()
                if key in seen_masks:
                    continue
                seen_masks.add(key)
                selected.append(
                    _CandidateSlice(
                        name=f"({a.name}) AND ({b.name})",
                        feature=f"{a.feature}+{b.feature}",
                        depth=2,
                        pre_specified=a.pre_specified and b.pre_specified,
                        mask=comb_mask,
                    )
                )
            if len(selected) >= max_slices:
                break

    return selected[:max_slices], skipped_small


def evaluate_slices(
    X_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    problem_type: str,
    policy: EvaluationPolicy,
    positive_class: Any | None = None,
    slice_cols: Sequence[str] = (),
    seed: int = 42,
) -> tuple[CheckResult, dict[str, Any]]:
    """Run bounded worst-slice evaluation (depth <= 2) with bootstrap CIs."""
    n_total = len(X_eval)
    min_required = max(policy.min_slice_rows, math.ceil(policy.min_slice_fraction * max(n_total, 1)))
    combined_slice_cols = list(dict.fromkeys([*policy.slice_cols, *slice_cols]))

    if n_total == 0:
        res = CheckResult(
            check_id="worst_slice",
            status=CheckStatus.SKIPPED,
            message="Worst-slice evaluation skipped: holdout set is empty.",
            threshold=policy.max_worst_slice_gap,
            check_version="1",
            sufficient_evidence=False,
            evidence={"n_holdout_rows": 0},
        )
        return res, {"status": "SKIPPED", "slices": [], "skipped_small_slices": 0}

    candidates, skipped_small = _generate_bounded_slices(
        X_eval,
        slice_cols=combined_slice_cols,
        min_rows=min_required,
        max_slices=policy.max_slices,
    )

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if problem_type == "Classification":
        row_scores = (y_true_arr == y_pred_arr).astype(float)
        overall_score = float(row_scores.mean())
        metric_name = "accuracy"
        pos_mask = (y_true_arr == positive_class).astype(float) if positive_class is not None else None
        residuals = None
    else:
        residuals = y_true_arr.astype(float) - y_pred_arr.astype(float)
        row_scores = np.abs(residuals)
        overall_score = float(row_scores.mean())
        metric_name = "normalized_mae_gap"
        pos_mask = None

    if not candidates:
        res = CheckResult(
            check_id="worst_slice",
            status=CheckStatus.SKIPPED,
            message=(
                f"Worst-slice evaluation skipped: no slice met minimum support of "
                f"{min_required} rows (min_slice_rows={policy.min_slice_rows}, "
                f"min_slice_fraction={policy.min_slice_fraction})."
            ),
            threshold=policy.max_worst_slice_gap,
            check_version="1",
            sufficient_evidence=False,
            evidence={
                "n_holdout_rows": n_total,
                "effective_min_slice_rows": min_required,
                "skipped_small_slices": skipped_small,
            },
        )
        return res, {
            "status": "SKIPPED",
            "metric": metric_name,
            "overall_score": round(overall_score, 6),
            "effective_min_slice_rows": min_required,
            "skipped_small_slices": skipped_small,
            "slices": [],
        }

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n_total, size=(policy.slice_bootstrap_samples, n_total))
    boot_overall = row_scores[boot_indices].mean(axis=1)

    evaluated: list[dict[str, Any]] = []
    for sl in candidates:
        support = int(sl.mask.sum())
        slice_vals = row_scores[sl.mask]
        slice_score = float(slice_vals.mean())

        if problem_type == "Classification":
            gap = overall_score - slice_score
        else:
            denom = max(overall_score, 1e-9)
            gap = (slice_score - overall_score) / denom

        mask_boot = sl.mask[boot_indices]
        counts_boot = mask_boot.sum(axis=1)
        valid_boot = counts_boot >= 3
        boot_gaps: list[float] = []
        if np.any(valid_boot):
            boot_scores = row_scores[boot_indices[valid_boot]]
            boot_mask_v = mask_boot[valid_boot]
            boot_slice_mean = (boot_scores * boot_mask_v).sum(axis=1) / counts_boot[valid_boot]
            if problem_type == "Classification":
                diffs = boot_overall[valid_boot] - boot_slice_mean
            else:
                diffs = (boot_slice_mean - boot_overall[valid_boot]) / np.maximum(boot_overall[valid_boot], 1e-9)
            boot_gaps = diffs.tolist()

        if len(boot_gaps) >= 5:
            ci_low = float(np.percentile(boot_gaps, 2.5))
            ci_high = float(np.percentile(boot_gaps, 97.5))
        else:
            ci_low = float(gap)
            ci_high = float(gap)

        ci_excludes_zero = bool(ci_low > 0.0)
        entry: dict[str, Any] = {
            "slice": sl.name,
            "depth": sl.depth,
            "pre_specified": sl.pre_specified,
            "support": support,
            "support_fraction": round(support / n_total, 6),
            "slice_score": round(slice_score, 6),
            "overall_score": round(overall_score, 6),
            "gap": round(float(gap), 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "ci_excludes_zero": ci_excludes_zero,
        }
        if pos_mask is not None:
            entry["prevalence"] = round(float(pos_mask[sl.mask].mean()), 6)
        if residuals is not None:
            sl_res = residuals[sl.mask]
            entry["mean_residual"] = round(float(sl_res.mean()), 6)
            entry["slice_rmse"] = round(float(np.sqrt(np.mean(sl_res ** 2))), 6)
        evaluated.append(entry)

    evaluated.sort(key=lambda item: (-float(item["gap"]), -int(item["support"]), str(item["slice"])))
    worst = evaluated[0]
    failing = [
        item for item in evaluated if item["gap"] > policy.max_worst_slice_gap and item["ci_excludes_zero"]
    ]

    if failing:
        worst_fail = failing[0]
        status = CheckStatus.FAIL
        msg = (
            f"Worst slice {worst_fail['slice']} (n={worst_fail['support']}) shows gap={worst_fail['gap']:.4f} "
            f"(95% CI [{worst_fail['ci_low']:.4f}, {worst_fail['ci_high']:.4f}]) > "
            f"max_worst_slice_gap={policy.max_worst_slice_gap:.4f}."
        )
        reported_worst = worst_fail
    elif worst["gap"] > policy.max_worst_slice_gap and not worst["ci_excludes_zero"]:
        status = CheckStatus.PASS
        msg = (
            f"Worst slice {worst['slice']} (n={worst['support']}) has point gap={worst['gap']:.4f}, "
            f"but 95% CI [{worst['ci_low']:.4f}, {worst['ci_high']:.4f}] includes 0 "
            f"(evaluated {len(evaluated)} slices)."
        )
        reported_worst = worst
    else:
        status = CheckStatus.PASS
        msg = (
            f"Worst slice {worst['slice']} (n={worst['support']}) gap={worst['gap']:.4f} "
            f"(95% CI [{worst['ci_low']:.4f}, {worst['ci_high']:.4f}]) <= "
            f"max_worst_slice_gap={policy.max_worst_slice_gap:.4f}."
        )
        reported_worst = worst

    result = CheckResult(
        check_id="worst_slice",
        status=status,
        message=msg,
        metric=float(reported_worst["gap"]),
        threshold=policy.max_worst_slice_gap,
        check_version="1",
        sufficient_evidence=True,
        evidence={
            "metric": metric_name,
            "n_holdout_rows": n_total,
            "slices_evaluated": len(evaluated),
            "skipped_small_slices": skipped_small,
            "effective_min_slice_rows": min_required,
            "bootstrap_samples": policy.slice_bootstrap_samples,
            "seed": seed,
        },
        details={
            "worst_slice": reported_worst,
            "failing_slices_count": len(failing),
        },
    )
    summary = {
        "status": status.value,
        "metric": metric_name,
        "overall_score": round(overall_score, 6),
        "effective_min_slice_rows": min_required,
        "skipped_small_slices": skipped_small,
        "slices_evaluated": len(evaluated),
        "worst_slice": reported_worst,
        "slices": evaluated,
    }
    return result, summary
