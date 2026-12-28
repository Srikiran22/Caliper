"""Distribution drift runner, evidence-aware gating, and canonical JSON envelope."""

from __future__ import annotations

import datetime
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from caliper.audit.report import compute_decision, compute_exit_code
from caliper.drift.categorical import compute_tvd_and_novelty
from caliper.drift.numeric import (
    benjamini_hochberg_correction,
    compute_ks_against_profile,
    compute_ks_two_sample,
    compute_wasserstein_iqr,
    finite_numeric_array,
    is_numeric_series,
    numeric_iqr,
)
from caliper.drift.profile import (
    DriftProfile,
    build_reference_profile,
    load_reference_profile,
    sample_frame_bounded,
    save_reference_profile,
)
from caliper.evaluation.estimators import enforce_encoded_cell_limit
from caliper.fingerprint import (
    environment_metadata,
    input_metadata,
    policy_metadata,
    tool_metadata,
)
from caliper.io.readers import load_tabular_frame
from caliper.policy import DriftPolicy, load_drift_policy, resolve_policy_with_forbidden
from caliper.results import CheckResult, CheckStatus


def schema_diff(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return sorted (common, only_in_a, only_in_b) column names between two DataFrames."""
    cols_a = {str(c) for c in df_a.columns}
    cols_b = {str(c) for c in df_b.columns}
    return (
        sorted(cols_a & cols_b, key=str),
        sorted(cols_a - cols_b, key=str),
        sorted(cols_b - cols_a, key=str),
    )


def _run_domain_classifier_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    common_cols: list[str],
    *,
    policy: DriftPolicy,
    seed: int,
) -> CheckResult:
    if len(ref_df) < 20 or len(cur_df) < 20 or not common_cols:
        return CheckResult(
            check_id="multivariate_drift",
            status=CheckStatus.SKIPPED,
            message="Multivariate domain-classifier check skipped: need >= 20 rows in each split and >= 1 common feature.",
            check_version="1",
            sufficient_evidence=False,
            evidence={"ref_rows": len(ref_df), "current_rows": len(cur_df)},
        )

    X_comb = pd.concat([ref_df[common_cols], cur_df[common_cols]], axis=0, ignore_index=True)
    y_comb = np.concatenate([np.zeros(len(ref_df), dtype=int), np.ones(len(cur_df), dtype=int)])
    for col in common_cols:
        if pd.api.types.is_datetime64_any_dtype(ref_df[col]) or pd.api.types.is_datetime64_any_dtype(cur_df[col]):
            try:
                ts = pd.to_datetime(X_comb[col], errors="coerce", format="mixed", utc=True)
            except (ValueError, TypeError):
                ts = pd.to_datetime(X_comb[col], errors="coerce", utc=True)
            if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
                ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            epoch = ts.astype("datetime64[s]").astype("int64").astype("float64")
            epoch.loc[ts.isna()] = np.nan
            X_comb[col] = epoch

    raw_num_cols = [c for c in common_cols if is_numeric_series(X_comb[c])]
    raw_cat_cols = [c for c in common_cols if c not in raw_num_cols]

    num_cols: list[str] = []
    for col in raw_num_cols:
        arr = pd.to_numeric(X_comb[col], errors="coerce").to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        if np.isnan(arr).all():
            continue
        X_comb[col] = arr
        num_cols.append(col)

    cat_cols: list[str] = []
    for col in raw_cat_cols:
        na_mask = X_comb[col].isna()
        if bool(na_mask.all()):
            continue
        X_comb[col] = X_comb[col].astype(str).astype(object).where(~na_mask, np.nan)
        cat_cols.append(col)

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
        )
    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)]), cat_cols)
        )
    if not transformers:
        return CheckResult(
            check_id="multivariate_drift",
            status=CheckStatus.NOT_APPLICABLE,
            message="No usable common features for multivariate domain-classifier check.",
            check_version="1",
        )

    try:
        enforce_encoded_cell_limit(len(X_comb), X_comb, num_cols, cat_cols)
    except ValueError as exc:
        return CheckResult(
            check_id="multivariate_drift",
            status=CheckStatus.SKIPPED,
            message=f"Multivariate domain-classifier check skipped: {exc}",
            check_version="1",
            sufficient_evidence=False,
            evidence={"ref_rows": len(ref_df), "current_rows": len(cur_df)},
        )

    pipe = Pipeline(
        [
            ("prep", ColumnTransformer(transformers)),
            ("clf", RandomForestClassifier(n_estimators=50, max_depth=6, random_state=seed)),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(X_comb), dtype=float)
    for tr_idx, val_idx in skf.split(X_comb, y_comb):
        pipe.fit(X_comb.iloc[tr_idx], y_comb[tr_idx])
        oof_scores[val_idx] = pipe.predict_proba(X_comb.iloc[val_idx])[:, 1]

    auc = float(roc_auc_score(y_comb, oof_scores))
    pipe.fit(X_comb, y_comb)
    feat_names = list(pipe.named_steps["prep"].get_feature_names_out())
    importances = pipe.named_steps["clf"].feature_importances_
    top_feats = [
        {"feature": str(feat_names[i]), "importance": round(float(importances[i]), 6)}
        for i in np.argsort(importances)[::-1][:3]
    ]

    if auc >= 0.70:
        status = CheckStatus.FAIL if policy.fail_on_drift else CheckStatus.WARN
        msg = f"Multivariate domain classifier distinguishes reference vs current with ROC-AUC={auc:.4f} (>= 0.70)."
    else:
        status = CheckStatus.PASS
        msg = f"Multivariate domain classifier ROC-AUC={auc:.4f} (< 0.70)."

    return CheckResult(
        check_id="multivariate_drift",
        status=status,
        message=msg,
        metric=round(auc, 6),
        threshold=0.70,
        check_version="1",
        sufficient_evidence=True,
        evidence={"seed": seed, "n_features": len(common_cols)},
        details={"top_separating_features": top_feats},
    )


@dataclass(frozen=True)
class DriftReport:
    """Typed drift verdict and per-feature shift evidence returned by :func:`caliper.run_drift`.

    Attributes:
        results: Tuple of ``feature_drift``, ``unseen_categories``, ``schema_alignment``,
            and optional ``multivariate_drift`` :class:`~caliper.results.CheckResult` items.
        labels_available: Whether target labels were present on current inputs.
        performance_impact_note: Explicit note reminding callers whether accuracy impact is measurable.
        sample_sizes: Reference and current row counts before/after deterministic sampling.
        summary: Aggregate counts of flagged numeric, categorical, and schema columns.
        features: Per-column diagnostic dicts (``ks_stat``, ``ks_qvalue``, ``wasserstein_normalized``, ``tvd``).
        profile_saved_to: Destination path if a reference profile was persisted.
        decision: Aggregate verdict (``"APPROVED"``, ``"REJECTED"``, or ``"INCONCLUSIVE"``).
        passed: ``True`` iff exit code is ``0`` (warnings keep ``passed=True`` unless promoted).
        exit_code: Standardized CLI exit code (``0``, ``1``, or ``3``).
    """

    results: tuple[CheckResult, ...]
    labels_available: bool
    performance_impact_note: str
    sample_sizes: dict[str, Any]
    summary: dict[str, Any]
    features: list[dict[str, Any]]
    profile_saved_to: str | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    policy_info: dict[str, str | None] = field(default_factory=lambda: {"path": None, "sha256": None})
    decision: str = "APPROVED"
    passed: bool = True
    exit_code: int = 0
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        """Serialize drift report into Caliper's canonical JSON envelope."""
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "drift",
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "inputs": dict(self.inputs),
            "policy": dict(self.policy_info),
            "environment": environment_metadata(),
            "labels_available": self.labels_available,
            "performance_impact_note": self.performance_impact_note,
            "sample_sizes": dict(self.sample_sizes),
            "summary": dict(self.summary),
            "features": list(self.features),
            "checks": [r.to_dict() for r in self.results],
        }
        if self.profile_saved_to is not None:
            payload["profile_saved_to"] = self.profile_saved_to
        if include_timestamp:
            payload["generated_at"] = self.generated_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def _validate_unique_columns(df: pd.DataFrame, label: str) -> None:
    if df.columns.has_duplicates:
        dupes = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
        raise ValueError(f"{label} dataset contains duplicate column names: {', '.join(dupes)}")


def _align_drift_columns(
    ref_candidates: Sequence[str],
    cur_raw: pd.DataFrame,
    excluded: set[str],
    feature_cols: Sequence[str] | None,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    ref_pool = [str(c) for c in ref_candidates]
    if feature_cols is not None:
        requested = [str(c) for c in feature_cols]
        ref_set = set(ref_pool)
        ref_cols = [c for c in requested if c in ref_set]
        cur_cols = [c for c in requested if c in cur_raw.columns]
    else:
        ref_cols = [c for c in ref_pool if c not in excluded]
        cur_cols = [str(c) for c in cur_raw.columns if str(c) not in excluded]
    common_cols = sorted(set(ref_cols) & set(cur_cols))
    missing_in_current = sorted(set(ref_cols) - set(cur_cols))
    extra_in_current = sorted(set(cur_cols) - set(ref_cols))
    return ref_cols, cur_cols, common_cols, missing_in_current, extra_in_current


def _evaluate_numeric_feature_drift(
    col: str,
    prof_col: dict[str, Any],
    cur_s: pd.Series,
    ref_sampled: pd.DataFrame | None,
    *,
    n_ref_col: int,
    too_small: bool,
    drift_policy: DriftPolicy,
    reasons: list[str],
) -> tuple[dict[str, Any], tuple[float, float] | None]:
    cur_vals = finite_numeric_array(cur_s)
    if ref_sampled is not None:
        ref_vals = finite_numeric_array(ref_sampled[col])
        w_info = compute_wasserstein_iqr(ref_vals, cur_vals)
        ks_pair = compute_ks_two_sample(ref_vals, cur_vals) if not too_small else None
    else:
        q_grid = np.asarray(prof_col.get("quantile_grid", []), dtype=float)
        ref_iqr = prof_col.get("iqr")
        w_info = compute_wasserstein_iqr(
            q_grid,
            cur_vals,
            ref_iqr=float(ref_iqr) if ref_iqr is not None else None,
        )
        ks_pair = compute_ks_against_profile(q_grid, n_ref_col, cur_vals) if not too_small else None

    w_norm = w_info["wasserstein_normalized"]
    if w_norm is not None and float(w_norm) >= drift_policy.max_wasserstein_iqr:
        reasons.append(f"wasserstein_iqr={w_norm:.3f} >= {drift_policy.max_wasserstein_iqr:.3f}")

    iqr_cur = numeric_iqr(cur_vals)
    fields = {
        "mean_reference": prof_col.get("mean"),
        "mean_current": round(float(np.mean(cur_vals)), 6) if len(cur_vals) > 0 else None,
        "iqr_reference": w_info["reference_iqr"],
        "iqr_current": round(float(iqr_cur), 6) if iqr_cur is not None else None,
        "wasserstein_distance": w_info["wasserstein_distance"],
        "wasserstein_normalized": w_norm,
        "wasserstein_norm_status": w_info["wasserstein_norm_status"],
        "ks_stat": round(ks_pair[0], 6) if ks_pair is not None else None,
        "ks_pvalue": round(ks_pair[1], 6) if ks_pair is not None else None,
        "ks_qvalue": None,
    }
    return fields, ks_pair


def _missingness_two_proportion_pvalue(
    ref_miss_rate: float,
    n_ref_rows: int,
    cur_miss_rate: float,
    n_cur_rows: int,
) -> float | None:
    if n_ref_rows <= 0 or n_cur_rows <= 0:
        return None
    n1 = float(n_ref_rows)
    n2 = float(n_cur_rows)
    k1 = max(0.0, min(n1, ref_miss_rate * n1))
    k2 = max(0.0, min(n2, cur_miss_rate * n2))
    p_pool = (k1 + k2) / (n1 + n2)
    if p_pool <= 0.0 or p_pool >= 1.0:
        return 1.0
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se <= 0.0:
        return 1.0
    z = abs(cur_miss_rate - ref_miss_rate) / se
    return float(math.erfc(z / math.sqrt(2.0)))


def _evaluate_feature_record(
    col: str,
    prof_col: dict[str, Any],
    cur_s: pd.Series,
    ref_sampled: pd.DataFrame | None,
    *,
    ref_sample_rows: int,
    critical_set: set[str],
    drift_policy: DriftPolicy,
) -> tuple[
    dict[str, Any],
    tuple[float, float] | None,
    tuple[float, float] | None,
    float | None,
    tuple[float, bool, float | None] | None,
    bool,
    bool,
]:
    ref_dtype = str(prof_col["dtype"])
    cur_dtype = str(cur_s.dtype)
    dtype_match = ref_dtype == cur_dtype

    ref_miss = float(prof_col["missing_rate"])
    cur_miss = float(cur_s.isna().mean())
    miss_shift = round(cur_miss - ref_miss, 6)
    n_cur_rows = len(cur_s)

    reasons: list[str] = []
    if not dtype_match:
        reasons.append(f"dtype shifted {ref_dtype} -> {cur_dtype}")

    miss_too_small = min(ref_sample_rows, n_cur_rows) < drift_policy.min_samples_for_significance
    miss_pval = (
        _missingness_two_proportion_pvalue(ref_miss, ref_sample_rows, cur_miss, n_cur_rows)
        if not miss_too_small
        else None
    )

    is_num = prof_col["kind"] == "numeric" and is_numeric_series(cur_s)
    n_ref_col = int(prof_col.get("non_null_count", 0))
    n_cur_col = int(cur_s.notna().sum())
    too_small = min(n_ref_col, n_cur_col) < drift_policy.min_samples_for_significance

    rec: dict[str, Any] = {
        "feature": col,
        "kind": "numeric" if is_num else "categorical",
        "critical": col in critical_set,
        "dtype_reference": ref_dtype,
        "dtype_current": cur_dtype,
        "dtype_match": dtype_match,
        "ref_non_null": n_ref_col,
        "current_non_null": n_cur_col,
        "sufficient_for_significance": not too_small,
        "missing_rate_reference": round(ref_miss, 6),
        "missing_rate_current": round(cur_miss, 6),
        "missingness_shift": miss_shift,
        "missingness_pvalue": round(miss_pval, 6) if miss_pval is not None else None,
        "missingness_qvalue": None,
    }

    ks_pair: tuple[float, float] | None = None
    tvd_pair: tuple[float, float] | None = None
    unseen_entry: tuple[float, bool, float | None] | None = None
    if is_num:
        num_fields, ks_pair = _evaluate_numeric_feature_drift(
            col,
            prof_col,
            cur_s,
            ref_sampled,
            n_ref_col=n_ref_col,
            too_small=too_small,
            drift_policy=drift_policy,
            reasons=reasons,
        )
        rec.update(num_fields)
    elif prof_col["kind"] == "categorical":
        cat_info = (
            compute_tvd_and_novelty(ref_sampled[col], cur_s)
            if ref_sampled is not None
            else compute_tvd_and_novelty(
                prof_col.get("category_frequencies", {}),
                cur_s,
                ref_probs_already=True,
                ref_count=n_ref_col,
            )
        )
        tvd = cat_info["tvd"]
        tvd_pval = cat_info.get("tvd_pvalue")
        if tvd is not None and tvd_pval is not None and not too_small:
            tvd_pair = (float(tvd), float(tvd_pval))
        elif tvd is not None and float(tvd) >= drift_policy.max_tvd and not too_small:
            reasons.append(f"tvd={tvd:.3f} >= {drift_policy.max_tvd:.3f}")

        unseen_rate = float(cat_info["unseen_category_rate"])
        unseen_rows = int(cat_info.get("unseen_category_rows", 0))
        unseen_flagged = False
        unseen_pval: float | None = None
        if drift_policy.max_unseen_category_rate <= 0.0:
            if unseen_rate > 0.0:
                unseen_flagged = True
        elif not too_small:
            gt_mass = float(cat_info.get("ref_good_turing_unseen_mass", 0.0))
            null_unseen_rate = min(0.5, drift_policy.max_unseen_category_rate + gt_mass)
            unseen_pval = float(
                stats.binomtest(
                    unseen_rows,
                    n_cur_col,
                    null_unseen_rate,
                    alternative="greater",
                ).pvalue
            )
        cat_info["unseen_pvalue"] = round(unseen_pval, 6) if unseen_pval is not None else None
        cat_info["unseen_qvalue"] = None
        cat_info["tvd_qvalue"] = None
        if unseen_flagged:
            reasons.append(f"unseen_category_rate={unseen_rate:.4f} > {drift_policy.max_unseen_category_rate:.4f}")
        unseen_entry = (unseen_rate, unseen_flagged, unseen_pval)
        rec.update(cat_info)
    else:
        rec["kind"] = "type_mismatch"

    rec["reasons"] = reasons
    rec["drifted"] = bool(reasons)
    return rec, ks_pair, tvd_pair, miss_pval, unseen_entry, not dtype_match, too_small


def _apply_bh_fdr(
    feature_records: list[dict[str, Any]],
    ks_queue: list[tuple[int, float, float]],
    tvd_queue: list[tuple[int, float, float]],
    miss_queue: list[tuple[int, float, float]],
    unseen_queue: list[tuple[int, float, float]],
    drift_policy: DriftPolicy,
) -> None:
    """Apply joint Benjamini-Hochberg FDR control across all column-level hypothesis test families."""
    fdr_alpha = drift_policy.fdr_alpha
    pooled: list[tuple[str, int, float, float]] = []
    for idx_rec, ks_stat, pval in ks_queue:
        pooled.append(("ks", idx_rec, ks_stat, pval))
    for idx_rec, tvd_val, pval in tvd_queue:
        pooled.append(("tvd", idx_rec, tvd_val, pval))
    for idx_rec, miss_shift, pval in miss_queue:
        pooled.append(("miss", idx_rec, miss_shift, pval))
    for idx_rec, unseen_rate, pval in unseen_queue:
        pooled.append(("unseen", idx_rec, unseen_rate, pval))
    if not pooled:
        return

    adj_qvals = benjamini_hochberg_correction([item[3] for item in pooled])
    for (family, idx_rec, stat_val, _), q_val in zip(pooled, adj_qvals):
        rec = feature_records[idx_rec]
        if family == "ks":
            rec["ks_qvalue"] = round(q_val, 6)
            if q_val < fdr_alpha:
                rec["reasons"].append(f"ks_qvalue={q_val:.4f} < {fdr_alpha:.3f} (ks_stat={stat_val:.3f})")
                rec["drifted"] = True
        elif family == "tvd":
            rec["tvd_qvalue"] = round(q_val, 6)
            if stat_val >= drift_policy.max_tvd and q_val < fdr_alpha:
                rec["reasons"].append(f"tvd={stat_val:.3f} >= {drift_policy.max_tvd:.3f} (q={q_val:.4f})")
                rec["drifted"] = True
        elif family == "miss":
            rec["missingness_qvalue"] = round(q_val, 6)
            if abs(stat_val) >= drift_policy.max_missingness_shift and q_val < fdr_alpha:
                rec["reasons"].append(f"missingness shift {stat_val:+.3f} (q={q_val:.4f})")
                rec["drifted"] = True
        elif family == "unseen":
            rec["unseen_qvalue"] = round(q_val, 6)
            if stat_val > drift_policy.max_unseen_category_rate and q_val < fdr_alpha:
                rec["reasons"].append(
                    f"unseen_category_rate={stat_val:.4f} > {drift_policy.max_unseen_category_rate:.4f} (q={q_val:.4f})"
                )
                rec["drifted"] = True


def _build_feature_drift_check(
    *,
    common_cols: list[str],
    drifted_features: list[str],
    critical_drifted: list[str],
    small_sample_features: list[str],
    sample_note: str | None,
    ref_total_rows: int,
    cur_total_rows: int,
    drift_policy: DriftPolicy,
) -> CheckResult:
    if not common_cols:
        return CheckResult(
            check_id="feature_drift",
            status=CheckStatus.SKIPPED,
            message="Feature drift skipped: zero common non-excluded columns between reference and current data.",
            check_version="1",
            sufficient_evidence=False,
            evidence={"ref_rows": ref_total_rows, "current_rows": cur_total_rows},
        )
    if drifted_features:
        should_fail = drift_policy.fail_on_drift or bool(critical_drifted)
        crit_note = f"; critical feature(s) affected: {', '.join(critical_drifted)}" if critical_drifted else ""
        msg = (
            f"Detected distribution shift in {len(drifted_features)}/{len(common_cols)} feature(s): "
            f"{', '.join(drifted_features[:10])}{crit_note}."
        )
        if sample_note:
            msg += f" Note: {sample_note}."
        return CheckResult(
            check_id="feature_drift",
            status=CheckStatus.FAIL if should_fail else CheckStatus.WARN,
            message=msg,
            metric=len(drifted_features),
            threshold=0 if should_fail else None,
            check_version="1",
            sufficient_evidence=len(small_sample_features) < len(common_cols),
            evidence={
                "ref_rows": ref_total_rows,
                "current_rows": cur_total_rows,
                "features_tested": len(common_cols),
                "fdr_alpha": drift_policy.fdr_alpha,
                "fail_on_drift": drift_policy.fail_on_drift,
            },
            details={"drifted_features": drifted_features, "critical_drifted": critical_drifted},
        )
    status = CheckStatus.PASS if len(small_sample_features) < len(common_cols) else CheckStatus.SKIPPED
    msg = (
        f"No significant or practical drift detected across {len(common_cols)} feature(s)."
        if status == CheckStatus.PASS
        else f"All {len(common_cols)} feature(s) had fewer than {drift_policy.min_samples_for_significance} non-null rows for significance testing."
    )
    return CheckResult(
        check_id="feature_drift",
        status=status,
        message=msg,
        metric=0,
        check_version="1",
        sufficient_evidence=status == CheckStatus.PASS,
        evidence={
            "ref_rows": ref_total_rows,
            "current_rows": cur_total_rows,
            "features_tested": len(common_cols),
            "small_sample_features": small_sample_features,
        },
    )


def _build_unseen_category_check(
    categorical_unseen_rates: list[tuple[str, float, bool]],
    critical_set: set[str],
    drift_policy: DriftPolicy,
) -> CheckResult:
    if not categorical_unseen_rates:
        return CheckResult(
            check_id="unseen_categories",
            status=CheckStatus.NOT_APPLICABLE,
            message="Unseen-category check not applicable: no categorical features present.",
            check_version="1",
        )
    worst_cat_col, worst_unseen_rate, _ = max(categorical_unseen_rates, key=lambda x: x[1])
    offending_unseen = [c for c, _, flag in categorical_unseen_rates if flag]
    if offending_unseen:
        crit_unseen = sorted(set(offending_unseen) & critical_set)
        should_fail_unseen = drift_policy.fail_on_drift or bool(crit_unseen)
        return CheckResult(
            check_id="unseen_categories",
            status=CheckStatus.FAIL if should_fail_unseen else CheckStatus.WARN,
            message=(
                f"Unseen category rate reached {worst_unseen_rate:.4f} in '{worst_cat_col}' "
                f"(> max_unseen_category_rate={drift_policy.max_unseen_category_rate:.4f})."
            ),
            metric=round(worst_unseen_rate, 6),
            threshold=drift_policy.max_unseen_category_rate,
            check_version="1",
            sufficient_evidence=True,
            details={"offending_columns": offending_unseen},
        )
    return CheckResult(
        check_id="unseen_categories",
        status=CheckStatus.PASS,
        message=f"Max unseen category rate={worst_unseen_rate:.4f} <= {drift_policy.max_unseen_category_rate:.4f}.",
        metric=round(worst_unseen_rate, 6),
        threshold=drift_policy.max_unseen_category_rate,
        check_version="1",
        sufficient_evidence=True,
    )


def _build_schema_alignment_check(
    *,
    ref_cols: list[str],
    missing_in_current: list[str],
    extra_in_current: list[str],
    dtype_shifts: list[str],
    critical_set: set[str],
    drift_policy: DriftPolicy,
) -> CheckResult:
    if missing_in_current or dtype_shifts:
        crit_schema = sorted((set(missing_in_current) | set(dtype_shifts)) & critical_set)
        should_fail_schema = drift_policy.fail_on_drift or bool(crit_schema)
        return CheckResult(
            check_id="schema_alignment",
            status=CheckStatus.FAIL if should_fail_schema else CheckStatus.WARN,
            message=(
                f"Schema drift detected: missing_in_current={len(missing_in_current)}, "
                f"extra_in_current={len(extra_in_current)}, dtype_shifts={len(dtype_shifts)}."
            ),
            metric=len(missing_in_current) + len(dtype_shifts),
            check_version="1",
            sufficient_evidence=True,
            details={
                "missing_in_current": missing_in_current,
                "extra_in_current": extra_in_current,
                "dtype_shifts": dtype_shifts,
            },
        )
    return CheckResult(
        check_id="schema_alignment",
        status=CheckStatus.PASS,
        message=f"All {len(ref_cols)} reference column(s) present with matching dtypes (extra={len(extra_in_current)}).",
        metric=0,
        check_version="1",
        sufficient_evidence=True,
        details={"extra_in_current": extra_in_current},
    )


def _build_drift_checks(
    *,
    common_cols: list[str],
    ref_cols: list[str],
    missing_in_current: list[str],
    extra_in_current: list[str],
    dtype_shifts: list[str],
    drifted_features: list[str],
    critical_drifted: list[str],
    small_sample_features: list[str],
    categorical_unseen_rates: list[tuple[str, float, bool]],
    critical_set: set[str],
    sample_note: str | None,
    ref_total_rows: int,
    cur_total_rows: int,
    drift_policy: DriftPolicy,
    multivariate: bool,
    ref_sampled: pd.DataFrame | None,
    cur_sampled: pd.DataFrame,
    seed: int,
) -> tuple[CheckResult, CheckResult, CheckResult, CheckResult]:
    feat_check = _build_feature_drift_check(
        common_cols=common_cols,
        drifted_features=drifted_features,
        critical_drifted=critical_drifted,
        small_sample_features=small_sample_features,
        sample_note=sample_note,
        ref_total_rows=ref_total_rows,
        cur_total_rows=cur_total_rows,
        drift_policy=drift_policy,
    )
    unseen_check = _build_unseen_category_check(categorical_unseen_rates, critical_set, drift_policy)
    schema_check = _build_schema_alignment_check(
        ref_cols=ref_cols,
        missing_in_current=missing_in_current,
        extra_in_current=extra_in_current,
        dtype_shifts=dtype_shifts,
        critical_set=critical_set,
        drift_policy=drift_policy,
    )
    if multivariate and ref_sampled is not None:
        multi_check = _run_domain_classifier_drift(
            ref_sampled, cur_sampled, common_cols, policy=drift_policy, seed=seed
        )
    elif multivariate:
        multi_check = CheckResult(
            check_id="multivariate_drift",
            status=CheckStatus.SKIPPED,
            message="Multivariate domain-classifier drift requires raw reference data (--reference).",
            check_version="1",
            sufficient_evidence=False,
        )
    else:
        multi_check = CheckResult(
            check_id="multivariate_drift",
            status=CheckStatus.NOT_APPLICABLE,
            message="Multivariate domain-classifier check not enabled (pass --multivariate to run).",
            check_version="1",
        )
    return feat_check, unseen_check, schema_check, multi_check


def run_drift(
    *,
    reference: pd.DataFrame | Path | str | None = None,
    current: pd.DataFrame | Path | str,
    profile: DriftProfile | Path | str | None = None,
    feature_cols: Sequence[str] | None = None,
    target_col: str | None = None,
    id_col: str | None = None,
    exclude_cols: Sequence[str] | None = None,
    save_profile_path: Path | str | None = None,
    multivariate: bool = False,
    policy: DriftPolicy | Path | str | None = None,
    seed: int = 42,
    include_timestamp: bool = True,
) -> DriftReport:
    """Compare current data against a reference split or saved statistical :class:`DriftProfile`.

    Combines continuous two-sample KS tests (adjusted across columns via Benjamini-Hochberg
    FDR), reference-IQR-normalized Wasserstein-1 distance, categorical Total Variation
    Distance (TVD), unseen category rates, missingness shifts, schema alignment, and optional
    5-fold multivariate domain-classifier AUC. Emits ``WARN`` by default unless
    ``policy.fail_on_drift`` is ``True`` or a feature in ``policy.critical_features`` shifts.

    Args:
        reference: Reference dataset ``DataFrame`` or path (required unless ``profile`` is supplied).
        current: Current/evaluation dataset ``DataFrame`` or path.
        profile: Pre-computed :class:`DriftProfile` or JSON profile path.
        feature_cols: Explicit subset of features to monitor.
        target_col: Optional label column tracked for ground-truth impact notes (excluded from features).
        id_col: Optional row identifier excluded from drift screening.
        exclude_cols: Additional column names excluded from screening.
        save_profile_path: Optional JSON destination to persist a reference profile snapshot.
        multivariate: Enable opt-in 5-fold domain classifier separability audit (requires ``reference``).
        policy: :class:`~caliper.policy.DriftPolicy` or TOML policy path
            (when ``None``, auto-discovers ``./caliper.toml`` if present, else uses defaults).
        seed: Deterministic sampling/model seed.
        include_timestamp: Include UTC ``generated_at`` timestamp.

    Returns:
        Frozen :class:`DriftReport` with per-column evidence and summary checks.

    Raises:
        ValueError: If neither ``reference`` nor ``profile`` is supplied, or duplicate column names exist.
    """
    if reference is None and profile is None:
        raise ValueError(
            "Either reference data (--reference) or a saved reference profile (--profile) must be provided."
        )

    drift_policy, policy_path, forbidden_from_policy = resolve_policy_with_forbidden(
        policy, DriftPolicy, load_drift_policy
    )

    cur_raw, cur_path = load_tabular_frame(current)
    _validate_unique_columns(cur_raw, "Current")

    loaded_profile = (
        (profile if isinstance(profile, DriftProfile) else load_reference_profile(profile))
        if profile is not None
        else None
    )
    ref_raw: pd.DataFrame | None = None
    ref_path: Path | None = None
    if reference is not None:
        ref_raw, ref_path = load_tabular_frame(reference)
        _validate_unique_columns(ref_raw, "Reference")

    excluded = set(forbidden_from_policy) | set(exclude_cols or ())
    if id_col:
        excluded.add(id_col)
    if target_col:
        excluded.add(target_col)

    labels_available = bool(target_col and target_col in cur_raw.columns and cur_raw[target_col].notna().any())
    impact_note = (
        f"Ground-truth label column '{target_col}' is present in current data; check evaluation metrics alongside drift."
        if labels_available
        else "Performance impact is unknown without ground-truth labels on current data; drift measures distribution shift, not model error."
    )

    cur_sampled, cur_was_sampled = sample_frame_bounded(cur_raw, max_rows=drift_policy.max_sample_rows, seed=seed)
    if ref_raw is not None:
        if loaded_profile is not None:
            raise ValueError("Provide either reference data or a saved reference profile, not both.")
        ref_cols, _, common_cols, missing_in_current, extra_in_current = _align_drift_columns(
            list(ref_raw.columns), cur_raw, excluded, feature_cols
        )
        ref_sampled, ref_was_sampled = sample_frame_bounded(ref_raw, max_rows=drift_policy.max_sample_rows, seed=seed)
        ref_total_rows, ref_sample_rows = len(ref_raw), len(ref_sampled)
        active_profile = build_reference_profile(
            ref_raw,
            feature_cols=ref_cols,
            max_sample_rows=drift_policy.max_sample_rows,
            seed=seed,
            include_timestamp=include_timestamp,
        )
    else:
        assert loaded_profile is not None
        ref_cols, _, common_cols, missing_in_current, extra_in_current = _align_drift_columns(
            list(loaded_profile.columns), cur_raw, excluded, feature_cols
        )
        ref_sampled = None
        ref_was_sampled = loaded_profile.sample_rows < loaded_profile.dataset_rows
        ref_total_rows, ref_sample_rows = int(loaded_profile.dataset_rows), int(loaded_profile.sample_rows)
        active_profile = loaded_profile

    saved_profile_str = (
        str(save_reference_profile(active_profile, save_profile_path, include_timestamp=include_timestamp))
        if save_profile_path is not None
        else None
    )

    feature_records: list[dict[str, Any]] = []
    ks_queue: list[tuple[int, float, float]] = []
    tvd_queue: list[tuple[int, float, float]] = []
    miss_queue: list[tuple[int, float, float]] = []
    unseen_queue: list[tuple[int, float, float]] = []
    unseen_col_indices: list[int] = []
    dtype_shifts: list[str] = []
    small_sample_features: list[str] = []
    critical_set = set(drift_policy.critical_features)

    for col in common_cols:
        rec, ks_pair, tvd_pair, miss_pval, unseen_entry, has_dtype_shift, too_small = _evaluate_feature_record(
            col,
            active_profile.columns[col],
            cur_sampled[col],
            ref_sampled,
            ref_sample_rows=ref_sample_rows,
            critical_set=critical_set,
            drift_policy=drift_policy,
        )
        idx_rec = len(feature_records)
        if has_dtype_shift:
            dtype_shifts.append(col)
        if too_small:
            small_sample_features.append(col)
        if ks_pair is not None:
            ks_queue.append((idx_rec, ks_pair[0], ks_pair[1]))
        if tvd_pair is not None:
            tvd_queue.append((idx_rec, tvd_pair[0], tvd_pair[1]))
        if miss_pval is not None:
            miss_queue.append((idx_rec, float(rec["missingness_shift"]), miss_pval))
        if unseen_entry is not None:
            unseen_col_indices.append(idx_rec)
            if unseen_entry[2] is not None:
                unseen_queue.append((idx_rec, unseen_entry[0], unseen_entry[2]))
        feature_records.append(rec)

    _apply_bh_fdr(feature_records, ks_queue, tvd_queue, miss_queue, unseen_queue, drift_policy)
    categorical_unseen_rates: list[tuple[str, float, bool]] = [
        (
            feature_records[idx]["feature"],
            float(feature_records[idx]["unseen_category_rate"]),
            any(rs.startswith("unseen_category_rate=") for rs in feature_records[idx]["reasons"]),
        )
        for idx in unseen_col_indices
    ]
    drifted_features = [r["feature"] for r in feature_records if r["drifted"]]
    critical_drifted = sorted((set(drifted_features) | set(missing_in_current)) & critical_set)
    sample_note = (
        f"Sub-threshold sample size (< {drift_policy.min_samples_for_significance} non-null rows) skipped significance testing for: "
        f"{', '.join(small_sample_features[:10])}"
        if small_sample_features
        else None
    )

    checks = _build_drift_checks(
        common_cols=common_cols,
        ref_cols=ref_cols,
        missing_in_current=missing_in_current,
        extra_in_current=extra_in_current,
        dtype_shifts=dtype_shifts,
        drifted_features=drifted_features,
        critical_drifted=critical_drifted,
        small_sample_features=small_sample_features,
        categorical_unseen_rates=categorical_unseen_rates,
        critical_set=critical_set,
        sample_note=sample_note,
        ref_total_rows=ref_total_rows,
        cur_total_rows=len(cur_raw),
        drift_policy=drift_policy,
        multivariate=multivariate,
        ref_sampled=ref_sampled,
        cur_sampled=cur_sampled,
        seed=seed,
    )
    exit_code = compute_exit_code(checks)
    decision = compute_decision(checks, exit_code=exit_code)
    gen_ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if include_timestamp else None

    inputs_meta: dict[str, Any] = {"current": input_metadata(cur_raw, path=cur_path)}
    if ref_raw is not None:
        inputs_meta["reference"] = input_metadata(ref_raw, path=ref_path)
    elif profile is not None and not isinstance(profile, DriftProfile):
        inputs_meta["reference_profile"] = {
            "path": str(profile),
            "dataset_rows": ref_total_rows,
            "sample_rows": ref_sample_rows,
            "schema_fingerprint": active_profile.schema_digest,
        }

    return DriftReport(
        results=checks,
        labels_available=labels_available,
        performance_impact_note=impact_note,
        sample_sizes={
            "reference_rows": ref_total_rows,
            "reference_analyzed_rows": ref_sample_rows,
            "reference_sampled": ref_was_sampled,
            "current_rows": len(cur_raw),
            "current_analyzed_rows": len(cur_sampled),
            "current_sampled": cur_was_sampled,
            "min_samples_for_significance": drift_policy.min_samples_for_significance,
            "sample_size_note": sample_note,
        },
        summary={
            "common_features": len(common_cols),
            "drifted_features_count": len(drifted_features),
            "drifted_features": drifted_features,
            "missing_in_current": missing_in_current,
            "extra_in_current": extra_in_current,
            "dtype_shifts": dtype_shifts,
        },
        features=feature_records,
        profile_saved_to=saved_profile_str,
        inputs=inputs_meta,
        policy_info=policy_metadata(policy_path),
        decision=decision,
        passed=exit_code == 0,
        exit_code=exit_code,
        generated_at=gen_ts,
    )
