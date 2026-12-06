"""Bounded worst-slice evaluation with bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

from caliper.policy import EvaluationPolicy
from caliper.results import CheckResult, CheckStatus

_CLASSIFICATION_SLICE_METRICS = frozenset({"accuracy", "f1", "f1_macro", "recall", "precision", "balanced_accuracy"})
_Z_975 = 1.959963984540054
_MIN_SLICE_GROUPS = 4


def _score_classification_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    metric: str,
    positive_class: Any | None,
) -> float:
    """Compute a classification slice metric safely on arbitrary (possibly small) subsets."""
    if len(y_true) == 0:
        return 0.0
    if metric == "accuracy":
        return float(np.mean(y_true == y_pred))
    if metric == "balanced_accuracy":
        present = np.unique(y_true)
        recalls = [float(np.mean(y_pred[y_true == c] == c)) for c in present]
        return float(np.mean(recalls)) if recalls else 0.0
    if positive_class is not None and metric in {"recall", "precision", "f1"}:
        yt_pos = y_true == positive_class
        yp_pos = y_pred == positive_class
        tp = int(np.sum(yt_pos & yp_pos))
        if metric == "recall":
            fn = int(np.sum(yt_pos & ~yp_pos))
            return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        if metric == "precision":
            fp = int(np.sum(~yt_pos & yp_pos))
            return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        fp = int(np.sum(~yt_pos & yp_pos))
        fn = int(np.sum(yt_pos & ~yp_pos))
        denom = (2 * tp) + fp + fn
        return float((2 * tp) / denom) if denom > 0 else 0.0
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "recall":
        return float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "precision":
        return float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(balanced_accuracy_score(y_true, y_pred))


def _build_bootstrap_draws(
    n_total: int,
    n_boot: int,
    groups: pd.Series | np.ndarray[Any, Any] | Sequence[Any] | None,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], str, dict[str, Any] | None]:
    """Generate cluster-level bootstrap draws when groups are provided, else row-level."""
    if groups is not None and len(groups) == n_total:
        group_keys = [str(g) for g in groups]
        buckets: dict[str, list[int]] = {}
        for pos, g_key in enumerate(group_keys):
            buckets.setdefault(g_key, []).append(pos)
        cluster_sizes = np.array([len(idxs) for idxs in buckets.values()], dtype=float)
        n_clusters = len(cluster_sizes)
        sum_n = float(np.sum(cluster_sizes))
        sum_n2 = float(np.sum(cluster_sizes**2))
        g_eff = (sum_n * sum_n / sum_n2) if sum_n2 > 0.0 else 0.0
        cluster_diagnostics: dict[str, Any] = {
            "n_holdout_groups": int(n_clusters),
            "min_group_size": int(np.min(cluster_sizes)),
            "median_group_size": round(float(np.median(cluster_sizes)), 2),
            "max_group_size": int(np.max(cluster_sizes)),
            "effective_clusters": round(float(g_eff), 3),
            "inference_downgraded_or_skipped": bool(g_eff < _MIN_SLICE_GROUPS),
        }
        if n_clusters >= 2:
            cluster_arrays = [np.asarray(idxs, dtype=int) for idxs in buckets.values()]
            draws = [
                np.concatenate([cluster_arrays[c_idx] for c_idx in rng.integers(0, n_clusters, size=n_clusters)])
                for _ in range(n_boot)
            ]
            return draws, "group", cluster_diagnostics
        return [], "group", cluster_diagnostics
    row_matrix = rng.integers(0, n_total, size=(n_boot, n_total))
    return [row_matrix[i] for i in range(n_boot)], "row", None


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


def _score_subset_with_fast_path(
    y_true_arr: np.ndarray,
    y_pred_arr: np.ndarray,
    *,
    indices: np.ndarray | None,
    problem_type: str,
    metric_name: str,
    positive_class: Any | None,
    row_correct: np.ndarray,
) -> float:
    if problem_type == "Classification":
        if metric_name == "accuracy":
            vals = row_correct if indices is None else row_correct[indices]
            return float(vals.mean())
        yt = y_true_arr if indices is None else y_true_arr[indices]
        yp = y_pred_arr if indices is None else y_pred_arr[indices]
        return _score_classification_subset(
            yt,
            yp,
            metric=metric_name,
            positive_class=positive_class,
        )
    vals = row_correct if indices is None else row_correct[indices]
    return float(vals.mean())


def _has_sufficient_slice_support(
    sl: _CandidateSlice,
    *,
    problem_type: str,
    metric_name: str,
    y_true_arr: np.ndarray,
    positive_class: Any | None,
    min_required: int,
    group_keys_arr: np.ndarray | None,
) -> tuple[bool, str | None, int | None]:
    """Verify minimum positive/minority-class and cluster support before evaluating a slice."""
    n_slice_groups: int | None = None
    if group_keys_arr is not None:
        n_slice_groups = len(set(group_keys_arr[sl.mask].tolist()))
        if n_slice_groups < _MIN_SLICE_GROUPS:
            return False, "groups", n_slice_groups

    if problem_type == "Classification":
        y_sub = y_true_arr[sl.mask]
        if metric_name in {"recall", "f1"} and positive_class is not None:
            min_pos = min(8, max(3, min_required // 4))
            n_pos = int(np.sum(y_sub == positive_class))
            if n_pos < min_pos:
                return False, "positives", n_slice_groups
        elif metric_name in {"balanced_accuracy", "f1_macro"} and len(np.unique(y_true_arr)) >= 2:
            min_cls = min(5, max(2, min_required // 6))
            _, counts = np.unique(y_sub, return_counts=True)
            if len(counts) < 2 or int(np.min(counts)) < min_cls:
                return False, "minority_class", n_slice_groups
    return True, None, n_slice_groups


def _score_slice_candidate(
    sl: _CandidateSlice,
    *,
    n_total: int,
    problem_type: str,
    metric_name: str,
    overall_score: float,
    y_true_arr: np.ndarray,
    y_pred_arr: np.ndarray,
    positive_class: Any | None,
    row_correct: np.ndarray,
    pos_mask: np.ndarray | None,
    residuals: np.ndarray | None,
    boot_draws: list[np.ndarray],
    boot_overall: list[float],
    slice_n_groups: int | None,
) -> tuple[dict[str, Any], np.ndarray, float, float]:
    support = int(sl.mask.sum())
    if problem_type == "Classification":
        slice_score = _score_classification_subset(
            y_true_arr[sl.mask],
            y_pred_arr[sl.mask],
            metric=metric_name,
            positive_class=positive_class,
        )
        gap = overall_score - slice_score
    else:
        slice_score = float(row_correct[sl.mask].mean())
        gap = (slice_score - overall_score) / max(overall_score, 1e-9)

    boot_gap_arr = np.full(len(boot_draws), np.nan, dtype=float)
    for b_pos, (b_idx, b_overall) in enumerate(zip(boot_draws, boot_overall)):
        sub_rows = b_idx[sl.mask[b_idx]]
        if len(sub_rows) < 3:
            continue
        b_slice = _score_subset_with_fast_path(
            y_true_arr,
            y_pred_arr,
            indices=sub_rows,
            problem_type=problem_type,
            metric_name=metric_name,
            positive_class=positive_class,
            row_correct=row_correct,
        )
        boot_gap_arr[b_pos] = (
            (b_overall - b_slice) if problem_type == "Classification" else (b_slice - b_overall) / max(b_overall, 1e-9)
        )

    valid_gaps = boot_gap_arr[np.isfinite(boot_gap_arr)]
    if len(valid_gaps) >= 5:
        marginal_ci_low = float(np.percentile(valid_gaps, 2.5))
        marginal_ci_high = float(np.percentile(valid_gaps, 97.5))
        se_raw = float(np.std(valid_gaps, ddof=1))
    else:
        marginal_ci_low = float(gap)
        marginal_ci_high = float(gap)
        se_raw = 0.0

    # Apply small-cluster degrees-of-freedom inflation when cluster count in the slice is small.
    cluster_scale = 1.0
    if slice_n_groups is not None and slice_n_groups >= 2:
        t_crit = float(student_t.ppf(0.975, df=max(slice_n_groups - 1, 1)))
        cluster_scale = math.sqrt(slice_n_groups / (slice_n_groups - 1.0)) * (t_crit / _Z_975)

    ci_low = marginal_ci_low
    ci_high = marginal_ci_high
    if slice_n_groups is not None and se_raw > 0.0 and cluster_scale > 1.0:
        ci_low = float(gap - _Z_975 * se_raw * cluster_scale)
        ci_high = float(gap + _Z_975 * se_raw * cluster_scale)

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
        "marginal_ci_low": round(marginal_ci_low, 6),
        "marginal_ci_high": round(marginal_ci_high, 6),
        "ci_excludes_zero": bool(len(valid_gaps) >= 5 and ci_low > 0.0),
    }
    if slice_n_groups is not None:
        entry["slice_groups"] = int(slice_n_groups)
    if pos_mask is not None:
        entry["prevalence"] = round(float(pos_mask[sl.mask].mean()), 6)
    if residuals is not None:
        sl_res = residuals[sl.mask]
        entry["mean_residual"] = round(float(sl_res.mean()), 6)
        entry["slice_rmse"] = round(float(np.sqrt(np.mean(sl_res**2))), 6)
    return entry, boot_gap_arr, se_raw, cluster_scale


def _apply_simultaneous_slice_inference(
    scored: list[tuple[dict[str, Any], np.ndarray, float, float]],
) -> tuple[list[dict[str, Any]], float | None]:
    """Adjust slice CIs simultaneously across K > 1 slices via centered Studentized Westfall-Young max-T."""
    if len(scored) <= 1:
        entries = [item[0] for item in scored]
        for entry in entries:
            entry["fwer_adjusted"] = False
        return entries, None

    n_boot = len(scored[0][1])
    max_z = np.zeros(n_boot, dtype=float)
    any_valid = False
    for entry, boot_arr, se_raw, _ in scored:
        if se_raw <= 0.0:
            continue
        any_valid = True
        centered_z = np.abs(boot_arr - float(entry["gap"])) / se_raw
        centered_z = np.where(np.isfinite(centered_z), centered_z, 0.0)
        max_z = np.maximum(max_z, centered_z)

    if not any_valid:
        entries = [item[0] for item in scored]
        for entry in entries:
            entry["fwer_adjusted"] = False
        return entries, None

    c_sim = max(float(np.quantile(max_z, 0.95)), _Z_975)
    adjusted_entries: list[dict[str, Any]] = []
    for entry, boot_arr, se_raw, cluster_scale in scored:
        n_valid = int(np.isfinite(boot_arr).sum())
        gap_val = float(entry["gap"])
        if n_valid >= 5 and se_raw > 0.0:
            half_width = c_sim * se_raw * cluster_scale
            sim_low = float(gap_val - half_width)
            sim_high = float(gap_val + half_width)
            entry["ci_low"] = round(sim_low, 6)
            entry["ci_high"] = round(sim_high, 6)
            entry["ci_excludes_zero"] = bool(sim_low > 0.0)
        else:
            entry["ci_excludes_zero"] = False
        entry["fwer_adjusted"] = True
        adjusted_entries.append(entry)
    return adjusted_entries, round(c_sim, 4)


def _build_worst_slice_output(
    *,
    evaluated: list[dict[str, Any]],
    metric_name: str,
    overall_score: float,
    min_required: int,
    skipped_small: int,
    skipped_insufficient_support: int,
    n_total: int,
    bootstrap_unit: str,
    cluster_diagnostics: dict[str, Any] | None,
    simultaneous_critical_z: float | None,
    notes: list[str],
    policy: EvaluationPolicy,
    seed: int,
) -> tuple[CheckResult, dict[str, Any]]:
    evaluated.sort(key=lambda item: (-float(item["gap"]), -int(item["support"]), str(item["slice"])))
    worst = evaluated[0]
    failing = [item for item in evaluated if item["gap"] > policy.max_worst_slice_gap and item["ci_excludes_zero"]]
    ci_kind = "simultaneous max-T" if simultaneous_critical_z is not None else "95%"

    if failing:
        reported_worst = failing[0]
        status = CheckStatus.FAIL
        msg = (
            f"Worst slice {reported_worst['slice']} (n={reported_worst['support']}, {metric_name}={reported_worst['slice_score']:.4f}) "
            f"shows gap={reported_worst['gap']:.4f} "
            f"({ci_kind} {bootstrap_unit}-bootstrap CI [{reported_worst['ci_low']:.4f}, {reported_worst['ci_high']:.4f}]) > "
            f"max_worst_slice_gap={policy.max_worst_slice_gap:.4f}."
        )
    elif worst["gap"] > policy.max_worst_slice_gap and not worst["ci_excludes_zero"]:
        reported_worst = worst
        status = CheckStatus.PASS
        msg = (
            f"Worst slice {worst['slice']} (n={worst['support']}, {metric_name}={worst['slice_score']:.4f}) "
            f"has point gap={worst['gap']:.4f}, but {ci_kind} {bootstrap_unit}-bootstrap CI [{worst['ci_low']:.4f}, {worst['ci_high']:.4f}] includes 0 "
            f"(evaluated {len(evaluated)} slices)."
        )
    else:
        reported_worst = worst
        status = CheckStatus.PASS
        msg = (
            f"Worst slice {worst['slice']} (n={worst['support']}, {metric_name}={worst['slice_score']:.4f}) "
            f"gap={worst['gap']:.4f} "
            f"({ci_kind} {bootstrap_unit}-bootstrap CI [{worst['ci_low']:.4f}, {worst['ci_high']:.4f}]) <= "
            f"max_worst_slice_gap={policy.max_worst_slice_gap:.4f}."
        )

    evidence_payload: dict[str, Any] = {
        "metric": metric_name,
        "n_holdout_rows": n_total,
        "slices_evaluated": len(evaluated),
        "skipped_small_slices": skipped_small,
        "skipped_insufficient_support": skipped_insufficient_support,
        "effective_min_slice_rows": min_required,
        "bootstrap_samples": policy.slice_bootstrap_samples,
        "bootstrap_unit": bootstrap_unit,
        "fwer_adjusted": simultaneous_critical_z is not None,
        "seed": seed,
    }
    if simultaneous_critical_z is not None:
        evidence_payload["simultaneous_critical_z"] = simultaneous_critical_z
    if cluster_diagnostics is not None:
        evidence_payload["n_holdout_groups"] = cluster_diagnostics["n_holdout_groups"]
        evidence_payload["effective_clusters"] = cluster_diagnostics["effective_clusters"]
        evidence_payload["cluster_diagnostics"] = cluster_diagnostics

    details_payload: dict[str, Any] = {
        "worst_slice": reported_worst,
        "failing_slices_count": len(failing),
        "bootstrap_unit": bootstrap_unit,
        "fwer_adjusted": simultaneous_critical_z is not None,
    }
    if cluster_diagnostics is not None:
        details_payload["cluster_diagnostics"] = cluster_diagnostics
    if notes:
        details_payload["notes"] = notes

    result = CheckResult(
        check_id="worst_slice",
        status=status,
        message=msg,
        metric=float(reported_worst["gap"]),
        threshold=policy.max_worst_slice_gap,
        check_version="1",
        sufficient_evidence=True,
        evidence=evidence_payload,
        details=details_payload,
    )
    summary: dict[str, Any] = {
        "status": status.value,
        "metric": metric_name,
        "overall_score": round(overall_score, 6),
        "effective_min_slice_rows": min_required,
        "skipped_small_slices": skipped_small,
        "skipped_insufficient_support": skipped_insufficient_support,
        "slices_evaluated": len(evaluated),
        "bootstrap_unit": bootstrap_unit,
        "fwer_adjusted": simultaneous_critical_z is not None,
        "worst_slice": reported_worst,
        "slices": evaluated,
    }
    if simultaneous_critical_z is not None:
        summary["simultaneous_critical_z"] = simultaneous_critical_z
    if cluster_diagnostics is not None:
        summary["n_holdout_groups"] = cluster_diagnostics["n_holdout_groups"]
        summary["effective_clusters"] = cluster_diagnostics["effective_clusters"]
        summary["cluster_diagnostics"] = cluster_diagnostics
    if notes:
        summary["notes"] = notes
    return result, summary


def evaluate_slices(
    X_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    problem_type: str,
    policy: EvaluationPolicy,
    positive_class: Any | None = None,
    slice_cols: Sequence[str] = (),
    slice_metric: str | None = None,
    groups: pd.Series | np.ndarray[Any, Any] | Sequence[Any] | None = None,
    seed: int = 42,
) -> tuple[CheckResult, dict[str, Any]]:
    """Run bounded depth <= 2 worst-slice auditing with row or group-clustered bootstrap CIs.

    Evaluates single-feature and pairwise cohort slices meeting ``min_slice_rows`` and
    ``min_slice_fraction`` (capped at ``policy.max_slices``). Fails only when both the
    observed slice gap exceeds ``policy.max_worst_slice_gap`` and its bootstrap 95% CI
    excludes zero. Resamples entire clusters when ``groups`` contains >= 2 distinct groups.

    Args:
        X_eval: Holdout feature DataFrame.
        y_true: Holdout true labels or targets.
        y_pred: Holdout point predictions aligned to ``X_eval``.
        problem_type: ``"Classification"`` or ``"Regression"``.
        policy: :class:`~caliper.policy.EvaluationPolicy` containing slice bounds and bootstrap samples.
        positive_class: Positive label used for binary precision/recall/F1 slice metrics.
        slice_cols: Additional cohort columns prioritized alongside ``policy.slice_cols``.
        slice_metric: Explicit classification slice metric overriding ``policy.slice_metric``.
        groups: Holdout entity IDs triggering cluster/group bootstrap (``bootstrap_unit="group"``).
        seed: Deterministic bootstrap RNG seed.

    Returns:
        Tuple ``(check_result, summary_dict)`` for the ``worst_slice`` audit gate.
    """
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
    notes: list[str] = []
    if problem_type == "Classification":
        metric_name = (slice_metric or policy.slice_metric or "accuracy").strip().lower()
        if metric_name not in _CLASSIFICATION_SLICE_METRICS:
            allowed = ", ".join(sorted(_CLASSIFICATION_SLICE_METRICS))
            raise ValueError(f"Unsupported classification slice_metric {metric_name!r}. Choose from: {allowed}")
        row_correct = (y_true_arr == y_pred_arr).astype(float)
        overall_score = _score_classification_subset(
            y_true_arr,
            y_pred_arr,
            metric=metric_name,
            positive_class=positive_class,
        )
        pos_mask = (y_true_arr == positive_class).astype(float) if positive_class is not None else None
        if metric_name == "accuracy" and pos_mask is not None and len(pos_mask) > 0:
            prev = float(pos_mask.mean())
            if prev < 0.20 or prev > 0.80:
                notes.append(
                    f"Binary target prevalence is imbalanced ({prev:.1%}) while slice_metric='accuracy'; "
                    "consider slice_metric='recall', 'f1', or 'balanced_accuracy'."
                )
        residuals = None
    else:
        residuals = y_true_arr.astype(float) - y_pred_arr.astype(float)
        row_correct = np.abs(residuals)
        overall_score = float(row_correct.mean())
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
                "metric": metric_name,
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
            "notes": notes,
        }

    rng = np.random.default_rng(seed)
    boot_draws, bootstrap_unit, cluster_diagnostics = _build_bootstrap_draws(
        n_total,
        policy.slice_bootstrap_samples,
        groups,
        rng,
    )
    if cluster_diagnostics is not None and cluster_diagnostics["inference_downgraded_or_skipped"]:
        g_eff = cluster_diagnostics["effective_clusters"]
        n_grp = cluster_diagnostics["n_holdout_groups"]
        notes.append(
            f"Effective cluster count G_eff={g_eff:.2f} < {_MIN_SLICE_GROUPS} "
            f"(n_holdout_groups={n_grp}, sizes min/med/max="
            f"{cluster_diagnostics['min_group_size']}/"
            f"{cluster_diagnostics['median_group_size']}/"
            f"{cluster_diagnostics['max_group_size']}); cluster bootstrap skipped."
        )
        res = CheckResult(
            check_id="worst_slice",
            status=CheckStatus.SKIPPED,
            message=(
                f"Worst-slice evaluation skipped: effective cluster count G_eff={g_eff:.2f} "
                f"< {_MIN_SLICE_GROUPS} across {n_grp} holdout group(s)."
            ),
            threshold=policy.max_worst_slice_gap,
            check_version="1",
            sufficient_evidence=False,
            evidence={
                "metric": metric_name,
                "n_holdout_rows": n_total,
                "effective_min_slice_rows": min_required,
                "skipped_small_slices": skipped_small,
                "bootstrap_unit": bootstrap_unit,
                "n_holdout_groups": n_grp,
                "effective_clusters": g_eff,
                "cluster_diagnostics": cluster_diagnostics,
            },
            details={"cluster_diagnostics": cluster_diagnostics, "notes": notes},
        )
        return res, {
            "status": "SKIPPED",
            "metric": metric_name,
            "overall_score": round(overall_score, 6),
            "effective_min_slice_rows": min_required,
            "skipped_small_slices": skipped_small,
            "bootstrap_unit": bootstrap_unit,
            "n_holdout_groups": n_grp,
            "effective_clusters": g_eff,
            "cluster_diagnostics": cluster_diagnostics,
            "slices": [],
            "notes": notes,
        }
    group_keys_arr = (
        np.asarray([str(g) for g in groups], dtype=object) if bootstrap_unit == "group" and groups is not None else None
    )

    supported_slices: list[tuple[_CandidateSlice, int | None]] = []
    skipped_insufficient_support = 0
    for sl in candidates:
        ok, _, n_slice_grp = _has_sufficient_slice_support(
            sl,
            problem_type=problem_type,
            metric_name=metric_name,
            y_true_arr=y_true_arr,
            positive_class=positive_class,
            min_required=min_required,
            group_keys_arr=group_keys_arr,
        )
        if ok:
            supported_slices.append((sl, n_slice_grp))
        else:
            skipped_insufficient_support += 1

    if not supported_slices:
        reason_suffix = (
            f"clusters (>= {_MIN_SLICE_GROUPS} distinct groups)"
            if bootstrap_unit == "group"
            else f"{metric_name} class support"
        )
        notes.append(
            f"All {len(candidates)} candidate slices lacked sufficient {reason_suffix} for reliable inference."
        )
        res = CheckResult(
            check_id="worst_slice",
            status=CheckStatus.SKIPPED,
            message=(
                f"Worst-slice evaluation skipped: {len(candidates)} candidate slice(s) met min row support "
                f"but lacked sufficient {reason_suffix}."
            ),
            threshold=policy.max_worst_slice_gap,
            check_version="1",
            sufficient_evidence=False,
            evidence={
                "metric": metric_name,
                "n_holdout_rows": n_total,
                "effective_min_slice_rows": min_required,
                "skipped_small_slices": skipped_small,
                "skipped_insufficient_support": skipped_insufficient_support,
                "bootstrap_unit": bootstrap_unit,
            },
        )
        return res, {
            "status": "SKIPPED",
            "metric": metric_name,
            "overall_score": round(overall_score, 6),
            "effective_min_slice_rows": min_required,
            "skipped_small_slices": skipped_small,
            "skipped_insufficient_support": skipped_insufficient_support,
            "bootstrap_unit": bootstrap_unit,
            "slices": [],
            "notes": notes,
        }

    if skipped_insufficient_support > 0:
        notes.append(
            f"Skipped {skipped_insufficient_support} candidate slice(s) due to insufficient positive/minority class or cluster support."
        )

    boot_overall = [
        _score_subset_with_fast_path(
            y_true_arr,
            y_pred_arr,
            indices=idx,
            problem_type=problem_type,
            metric_name=metric_name,
            positive_class=positive_class,
            row_correct=row_correct,
        )
        for idx in boot_draws
    ]
    scored_raw = [
        _score_slice_candidate(
            sl,
            n_total=n_total,
            problem_type=problem_type,
            metric_name=metric_name,
            overall_score=overall_score,
            y_true_arr=y_true_arr,
            y_pred_arr=y_pred_arr,
            positive_class=positive_class,
            row_correct=row_correct,
            pos_mask=pos_mask,
            residuals=residuals,
            boot_draws=boot_draws,
            boot_overall=boot_overall,
            slice_n_groups=n_slice_grp,
        )
        for sl, n_slice_grp in supported_slices
    ]
    evaluated, simultaneous_critical_z = _apply_simultaneous_slice_inference(scored_raw)

    return _build_worst_slice_output(
        evaluated=evaluated,
        metric_name=metric_name,
        overall_score=overall_score,
        min_required=min_required,
        skipped_small=skipped_small,
        skipped_insufficient_support=skipped_insufficient_support,
        n_total=n_total,
        bootstrap_unit=bootstrap_unit,
        cluster_diagnostics=cluster_diagnostics,
        simultaneous_critical_z=simultaneous_critical_z,
        notes=notes,
        policy=policy,
        seed=seed,
    )
