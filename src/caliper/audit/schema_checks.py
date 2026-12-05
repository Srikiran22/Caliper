"""Schema alignment, dtype consistency, missingness shift, and unseen category checks."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from caliper.audit.validation import _validate_split_frames, _validate_unit_float
from caliper.results import CheckResult, CheckStatus


def check_schema_novelty(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    folds_col: str | None = None,
    max_unseen_category_rate: float = 0.05,
    max_missingness_shift: float = 0.10,
) -> CheckResult:
    """Detect schema differences, dtype changes, missingness shifts, and unseen categories."""
    max_unseen_category_rate = _validate_unit_float(max_unseen_category_rate, "max_unseen_category_rate")
    max_missingness_shift = _validate_unit_float(max_missingness_shift, "max_missingness_shift")
    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)

    ignored = {c for c in (target_col, id_col, folds_col) if c is not None}
    entity_or_time_cols = {c for c in (id_col, group_col, time_col, folds_col) if c is not None}
    missing_in_test = sorted(set(train_df.columns) - set(test_df.columns) - ignored)
    extra_in_test = sorted(set(test_df.columns) - set(train_df.columns) - ignored)

    dtype_changes: dict[str, dict[str, str]] = {}
    missingness_shifts: dict[str, float] = {}
    unseen_category_rates: dict[str, float] = {}

    for col in common_cols:
        if col in ignored:
            continue
        s_tr = train_df[col]
        s_te = test_df[col]
        if str(s_tr.dtype) != str(s_te.dtype):
            # Ignore benign int64 vs float64 when both are non-bool numeric? Report exact dtype shift unless both string/object?
            tr_num = is_numeric_dtype(s_tr) and not is_bool_dtype(s_tr)
            te_num = is_numeric_dtype(s_te) and not is_bool_dtype(s_te)
            if tr_num != te_num or is_bool_dtype(s_tr) != is_bool_dtype(s_te):
                dtype_changes[col] = {"train": str(s_tr.dtype), "test": str(s_te.dtype)}

        miss_tr = float(s_tr.isna().mean())
        miss_te = float(s_te.isna().mean())
        delta_miss = abs(miss_te - miss_tr)
        if delta_miss >= max_missingness_shift:
            missingness_shifts[col] = round(delta_miss, 4)

        if (
            col not in entity_or_time_cols
            and not (is_numeric_dtype(s_tr) or is_bool_dtype(s_tr))
            and not (is_numeric_dtype(s_te) or is_bool_dtype(s_te))
        ):
            te_non_null = s_te.dropna()
            if not te_non_null.empty:
                tr_cats = set(s_tr.dropna().astype(str).tolist())
                te_vals = te_non_null.astype(str).tolist()
                unseen = sum(1 for v in te_vals if v not in tr_cats)
                rate = unseen / len(te_vals)
                if rate > max_unseen_category_rate:
                    unseen_category_rates[col] = round(rate, 4)

    max_unseen_rate = max(unseen_category_rates.values(), default=0.0)
    has_findings = bool(
        missing_in_test or extra_in_test or dtype_changes or missingness_shifts or unseen_category_rates
    )
    status = CheckStatus.WARN if has_findings else CheckStatus.PASS
    message = (
        f"Schema/novelty drift detected: missing={len(missing_in_test)}, extra={len(extra_in_test)}, "
        f"dtype_changes={len(dtype_changes)}, missingness_shifts={len(missingness_shifts)}, "
        f"unseen_category_cols={len(unseen_category_rates)}."
        if has_findings
        else "Train and test schemas, missingness rates, and categories are aligned."
    )
    details: dict[str, Any] = {
        "missing_in_test": missing_in_test,
        "extra_in_test": extra_in_test,
        "dtype_changes": dtype_changes,
        "missingness_shifts": missingness_shifts,
        "unseen_category_rates": unseen_category_rates,
        "max_unseen_category_rate": round(max_unseen_rate, 4),
    }
    if has_findings:
        details["recommended_action"] = (
            "Align train/test schema, dtypes, and missingness handling inside a Pipeline before scoring or promoting the split."
        )
    return CheckResult(
        check_id="schema_novelty",
        status=status,
        message=message,
        metric=round(max_unseen_rate, 4),
        threshold=max_unseen_category_rate,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "common_cols": len(common_cols),
        },
        details=details,
    )
