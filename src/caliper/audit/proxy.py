"""Target-proxy and missingness-indicator leakage screening (WARN by default)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import roc_auc_score

from caliper.audit.validation import _validate_split_frames
from caliper.results import CheckResult, CheckStatus

_MIN_PROXY_ROWS = 20
_MAX_SAMPLE_ROWS = 10_000


def _binary_auc_score(y_bin: np.ndarray[Any, Any], values: np.ndarray[Any, Any]) -> float:
    if len(np.unique(values)) < 2:
        return 0.5
    auc = float(roc_auc_score(y_bin, values))
    return max(auc, 1.0 - auc)


def check_target_proxy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    folds_col: str | None = None,
    auc_threshold: float = 0.95,
    r2_threshold: float = 0.90,
    mi_threshold: float = 0.60,
    min_rows: int = _MIN_PROXY_ROWS,
    seed: int = 42,
) -> CheckResult:
    """Screen training features for extreme univariate association or missingness-pattern leakage."""
    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)
    if target_col is None:
        return CheckResult(
            check_id="target_proxy",
            status=CheckStatus.SKIPPED,
            message="Target-proxy check skipped: no --target-col supplied.",
            metric=None,
            threshold=auc_threshold,
            sufficient_evidence=False,
            evidence={"train_rows": len(train_df), "test_rows": len(test_df)},
        )

    clean = train_df.dropna(subset=[target_col])
    if len(clean) < min_rows or clean[target_col].nunique(dropna=True) < 2:
        return CheckResult(
            check_id="target_proxy",
            status=CheckStatus.SKIPPED,
            message=(
                f"Target-proxy check skipped: need >= {min_rows} non-null training rows "
                f"with >= 2 target values (got {len(clean)})."
            ),
            metric=None,
            threshold=auc_threshold,
            sufficient_evidence=False,
            evidence={"train_rows": len(train_df), "non_null_target_rows": len(clean)},
        )

    if len(clean) > _MAX_SAMPLE_ROWS:
        clean = clean.sample(n=_MAX_SAMPLE_ROWS, random_state=seed)

    metadata_cols = {c for c in (target_col, id_col, group_col, time_col, folds_col) if c is not None}
    candidate_cols = (
        [c for c in feature_cols if c not in metadata_cols]
        if feature_cols is not None
        else [c for c in common_cols if c not in metadata_cols]
    )
    if not candidate_cols:
        return CheckResult(
            check_id="target_proxy",
            status=CheckStatus.SKIPPED,
            message="Target-proxy check skipped: no candidate feature columns to screen.",
            metric=None,
            threshold=auc_threshold,
            sufficient_evidence=False,
            evidence={"train_rows": len(clean), "candidate_features": 0},
        )

    y_raw = clean[target_col]
    is_regression = is_numeric_dtype(y_raw) and not is_bool_dtype(y_raw) and y_raw.nunique() > 10
    if is_regression:
        y_arr = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        y_bin = None
    else:
        codes, uniques = pd.factorize(y_raw)
        y_arr = codes.astype(int)
        y_bin = y_arr if len(uniques) == 2 else None

    flagged: dict[str, dict[str, Any]] = {}
    missingness_flagged: list[str] = []

    for col in candidate_cols:
        series = clean[col]
        # 1. Missingness indicator leakage check
        miss_mask = series.isna().to_numpy(dtype=int)
        if 0 < int(miss_mask.sum()) < len(miss_mask):
            if y_bin is not None:
                miss_auc = _binary_auc_score(y_bin, miss_mask)
                if miss_auc >= 0.90:
                    missingness_flagged.append(col)
                    flagged[col] = {"signal": "missingness_auc", "score": round(miss_auc, 4), "threshold": 0.90}
                    continue
            else:
                miss_mi = float(
                    (
                        mutual_info_regression(
                            miss_mask.reshape(-1, 1), y_arr, discrete_features=True, random_state=seed
                        )
                        if is_regression
                        else mutual_info_classif(
                            miss_mask.reshape(-1, 1), y_arr, discrete_features=True, random_state=seed
                        )
                    )[0]
                )
                if miss_mi >= mi_threshold:
                    missingness_flagged.append(col)
                    flagged[col] = {"signal": "missingness_mi", "score": round(miss_mi, 4), "threshold": mi_threshold}
                    continue

        # 2. Value association check
        non_null_mask = series.notna().to_numpy()
        if int(non_null_mask.sum()) < min_rows:
            continue
        sub_s = series[non_null_mask]
        sub_y = y_arr[non_null_mask]
        if len(np.unique(sub_y)) < 2:
            continue

        if is_numeric_dtype(sub_s) and not is_bool_dtype(sub_s):
            vals = pd.to_numeric(sub_s, errors="coerce").to_numpy(dtype=float)
            finite_mask = np.isfinite(vals)
            if int(finite_mask.sum()) < min_rows:
                continue
            vals = vals[finite_mask]
            sub_y_fin = sub_y[finite_mask]
            if len(np.unique(sub_y_fin)) < 2 or len(np.unique(vals)) < 2:
                continue
            if y_bin is not None:
                sub_y_bin = y_bin[non_null_mask][finite_mask]
                if len(np.unique(sub_y_bin)) == 2:
                    auc = _binary_auc_score(sub_y_bin, vals)
                    if auc >= auc_threshold:
                        flagged[col] = {"signal": "univariate_auc", "score": round(auc, 4), "threshold": auc_threshold}
            elif is_regression:
                corr = float(np.corrcoef(vals, sub_y_fin)[0, 1])
                r2 = corr * corr if np.isfinite(corr) else 0.0
                if r2 >= r2_threshold:
                    flagged[col] = {"signal": "univariate_r2", "score": round(r2, 4), "threshold": r2_threshold}
            else:
                mi = float(mutual_info_classif(vals.reshape(-1, 1), sub_y_fin, random_state=seed)[0])
                if mi >= mi_threshold:
                    flagged[col] = {"signal": "mutual_info", "score": round(mi, 4), "threshold": mi_threshold}
        else:
            codes_x, _ = pd.factorize(sub_s.astype(str))
            if len(np.unique(codes_x)) < 2:
                continue
            mi_fn = mutual_info_regression if is_regression else mutual_info_classif
            mi = float(mi_fn(codes_x.reshape(-1, 1), sub_y, discrete_features=True, random_state=seed)[0])
            if mi >= mi_threshold:
                flagged[col] = {"signal": "categorical_mi", "score": round(mi, 4), "threshold": mi_threshold}

    if flagged:
        top_entry = max(
            flagged.values(),
            key=lambda entry: (entry["score"] / max(float(entry["threshold"]), 1e-9), entry["score"]),
        )
        max_score = float(top_entry["score"])
        reported_threshold = float(top_entry["threshold"])
    else:
        max_score = 0.0
        reported_threshold = r2_threshold if is_regression else (auc_threshold if y_bin is not None else mi_threshold)
    flagged_names = sorted(flagged.keys())
    status = CheckStatus.WARN if flagged_names else CheckStatus.PASS
    message = (
        f"Screened {len(candidate_cols)} feature(s); {len(flagged_names)} high-association proxy/missingness "
        f"signal(s) flagged: {', '.join(flagged_names[:5])}."
        if flagged_names
        else f"No extreme target-proxy or missingness-leakage signals across {len(candidate_cols)} feature(s)."
    )
    proxy_details: dict[str, Any] = {
        "flagged_features": flagged_names,
        "affected_count": len(flagged_names),
        "missingness_flagged_features": sorted(missingness_flagged),
        "top_scores": {k: flagged[k] for k in flagged_names[:10]},
        "n_rows": len(clean),
    }
    if flagged_names:
        proxy_details["recommended_action"] = (
            f"Verify that flagged feature(s) ({', '.join(flagged_names[:5])}) are known strictly at prediction time; "
            "add post-outcome signals to [features].forbidden_columns."
        )
    return CheckResult(
        check_id="target_proxy",
        status=status,
        message=message,
        metric=round(max_score, 4),
        threshold=reported_threshold,
        sufficient_evidence=True,
        evidence={
            "train_rows_screened": len(clean),
            "features_screened": len(candidate_cols),
            "seed": seed,
        },
        details=proxy_details,
    )
