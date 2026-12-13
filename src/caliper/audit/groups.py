"""Group leakage checks across holdout splits and CV folds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from caliper.audit.validation import _validate_non_negative_int, _validate_split_frames, _validate_unit_float
from caliper.results import CheckResult, CheckStatus

_DEFAULT_MAX_NULL_RATE = 0.50


def _canonical_group_key(val: Any) -> str:
    """Canonicalize group identifiers across int/float/str dtypes."""
    if isinstance(val, (bool, np.bool_)):
        return f"bool:{bool(val)}"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return str(fval)
    return str(val)


def _check_per_fold_group_leakage(
    train_df: pd.DataFrame,
    *,
    group_col: str,
    folds_col: str,
) -> tuple[set[str], list[str]]:
    """Detect groups appearing in more than one CV fold within train_df."""
    if folds_col not in train_df.columns:
        raise ValueError(f"Folds column {folds_col!r} not found in training dataset.")

    subset = train_df[[group_col, folds_col]].dropna()
    if subset.empty:
        return set(), []

    group_folds: dict[str, set[str]] = {}
    for g_raw, f_raw in subset.itertuples(index=False, name=None):
        g_key = _canonical_group_key(g_raw)
        f_key = _canonical_group_key(f_raw)
        group_folds.setdefault(g_key, set()).add(f_key)

    leaking_groups: set[str] = set()
    leaking_folds: set[str] = set()
    for g_key, fold_set in group_folds.items():
        if len(fold_set) > 1:
            leaking_groups.add(g_key)
            leaking_folds.update(fold_set)
    return leaking_groups, sorted(leaking_folds)


def _skipped_group_check(
    message: str,
    *,
    threshold: int,
    evidence: dict[str, Any],
    details: dict[str, Any] | None = None,
) -> CheckResult:
    kwargs: dict[str, Any] = {"details": details} if details is not None else {}
    return CheckResult(
        check_id="group_leakage",
        status=CheckStatus.SKIPPED,
        message=message,
        metric=None,
        threshold=threshold,
        sufficient_evidence=False,
        evidence=evidence,
        **kwargs,
    )


def _format_group_message(
    *,
    failed: bool,
    high_nulls: bool,
    group_col: str,
    folds_col: str | None,
    shared_count: int,
    fold_shared_count: int,
    leaking_folds: list[str],
    leaked_test_rows: int,
    test_rows: int,
    max_shared_groups: int,
    train_null_rate: float,
    test_null_rate: float,
) -> tuple[CheckStatus, str]:
    if failed:
        if fold_shared_count > max_shared_groups and shared_count <= max_shared_groups:
            msg = (
                f"Detected {fold_shared_count} group(s) leaking across CV folds in '{folds_col}' "
                f"(folds={leaking_folds[:10]}; max allowed {max_shared_groups})."
            )
        else:
            msg = (
                f"Detected {shared_count} shared group(s) across train and test splits in '{group_col}' "
                f"affecting {leaked_test_rows}/{test_rows} test row(s) (max allowed {max_shared_groups})."
            )
        return CheckStatus.FAIL, msg
    if high_nulls:
        return (
            CheckStatus.WARN,
            f"High null rate in group column '{group_col}' "
            f"(train={train_null_rate:.1%}, test={test_null_rate:.1%}); "
            f"{shared_count} shared non-null groups found.",
        )
    return CheckStatus.PASS, f"No disallowed group leakage in '{group_col}' ({shared_count} shared groups)."


def check_group_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str | None = None,
    folds_col: str | None = None,
    max_shared_groups: int = 0,
    max_null_rate: float = _DEFAULT_MAX_NULL_RATE,
) -> CheckResult:
    """Detect entity identifiers shared across train/test splits or across CV folds.

    Emits ``SKIPPED`` when ``group_col`` is unset or entirely null, ``WARN`` when null
    rates exceed ``max_null_rate``, and ``FAIL`` when shared entities exceed
    ``max_shared_groups``. Cannot detect opaque bijective group ID renames or un-normalized
    whitespace/case permutations in identifiers.

    Args:
        train_df: Training partition DataFrame.
        test_df: Test partition DataFrame.
        group_col: Entity/group identifier column name.
        folds_col: Optional CV fold column inside ``train_df`` checked for cross-fold group leakage.
        max_shared_groups: Maximum permitted shared entities across partitions/folds.
        max_null_rate: Null-fraction threshold triggering a low-evidence warning.

    Returns:
        :class:`~caliper.results.CheckResult` with ``check_id="group_leakage"``.
    """
    max_shared_groups = _validate_non_negative_int(max_shared_groups, "max_shared_groups")
    max_null_rate = _validate_unit_float(max_null_rate, "max_null_rate")

    _validate_split_frames(train_df, test_df)

    if group_col is None:
        return _skipped_group_check(
            "Group leakage check skipped: no --group-col supplied.",
            threshold=max_shared_groups,
            evidence={"train_rows": len(train_df), "test_rows": len(test_df), "group_col": None},
        )

    if group_col not in train_df.columns or group_col not in test_df.columns:
        raise ValueError(f"Group column {group_col!r} not found in both train and test datasets.")

    train_series = train_df[group_col]
    test_series = test_df[group_col]
    train_null_rows = int(train_series.isna().sum())
    test_null_rows = int(test_series.isna().sum())
    train_null_rate = round(train_null_rows / len(train_df), 4)
    test_null_rate = round(test_null_rows / len(test_df), 4)

    train_non_null = train_series.dropna()
    test_non_null = test_series.dropna()
    if train_non_null.empty or test_non_null.empty:
        return _skipped_group_check(
            f"Group leakage check skipped: '{group_col}' has no non-null values in "
            f"{'train' if train_non_null.empty else 'test'} split.",
            threshold=max_shared_groups,
            evidence={
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "train_non_null_rows": int(len(train_non_null)),
                "test_non_null_rows": int(len(test_non_null)),
            },
            details={
                "group_col": group_col,
                "train_null_rows": train_null_rows,
                "test_null_rows": test_null_rows,
                "train_null_rate": train_null_rate,
                "test_null_rate": test_null_rate,
            },
        )

    train_is_num = is_numeric_dtype(train_non_null) and not is_bool_dtype(train_non_null)
    test_is_num = is_numeric_dtype(test_non_null) and not is_bool_dtype(test_non_null)
    dtype_mismatch = (train_is_num != test_is_num) or (is_bool_dtype(train_non_null) != is_bool_dtype(test_non_null))

    train_groups = {_canonical_group_key(v) for v in train_non_null.tolist()}
    test_keys = [_canonical_group_key(v) for v in test_non_null.tolist()]
    test_groups = set(test_keys)
    shared_groups = train_groups & test_groups
    shared_count = len(shared_groups)
    leaked_test_rows = sum(1 for k in test_keys if k in shared_groups) if shared_count > 0 else 0
    test_rows = len(test_df)

    fold_shared_groups: set[str] = set()
    leaking_folds: list[str] = []
    if folds_col is not None:
        fold_shared_groups, leaking_folds = _check_per_fold_group_leakage(
            train_df, group_col=group_col, folds_col=folds_col
        )
    fold_shared_count = len(fold_shared_groups)

    total_leaked_groups = len(shared_groups | fold_shared_groups)
    failed = shared_count > max_shared_groups or fold_shared_count > max_shared_groups
    high_nulls = train_null_rate > max_null_rate or test_null_rate > max_null_rate

    status, message = _format_group_message(
        failed=failed,
        high_nulls=high_nulls,
        group_col=group_col,
        folds_col=folds_col,
        shared_count=shared_count,
        fold_shared_count=fold_shared_count,
        leaking_folds=leaking_folds,
        leaked_test_rows=leaked_test_rows,
        test_rows=test_rows,
        max_shared_groups=max_shared_groups,
        train_null_rate=train_null_rate,
        test_null_rate=test_null_rate,
    )

    leaked_rate = round(leaked_test_rows / test_rows, 4)
    group_details: dict[str, Any] = {
        "group_col": group_col,
        "folds_col": folds_col,
        "shared_groups": shared_count,
        "fold_shared_groups": fold_shared_count,
        "leaking_folds": leaking_folds[:10],
        "sample_fold_shared_groups": sorted(fold_shared_groups)[:10],
        "leaked_test_rows": leaked_test_rows,
        "affected_rows": leaked_test_rows,
        "affected_rate": leaked_rate,
        "test_rows": test_rows,
        "leaked_row_rate": leaked_rate,
        "sample_shared_groups": sorted(shared_groups)[:10],
        "dtype_mismatch": dtype_mismatch,
        "train_dtype": str(train_series.dtype),
        "test_dtype": str(test_series.dtype),
        "train_null_rows": train_null_rows,
        "test_null_rows": test_null_rows,
        "train_null_rate": train_null_rate,
        "test_null_rate": test_null_rate,
    }
    if failed:
        fold_hint = (
            f" (and align CV folds '{folds_col}')" if fold_shared_count > max_shared_groups and folds_col else ""
        )
        group_details["recommended_action"] = (
            f"Re-split using GroupShuffleSplit or StratifiedGroupKFold on '{group_col}'{fold_hint} "
            "so no entity appears in multiple partitions."
        )
    elif high_nulls:
        group_details["recommended_action"] = (
            f"Backfill or resolve missing '{group_col}' identifiers (train null rate {train_null_rate:.1%}, test {test_null_rate:.1%}) "
            "before relying on group isolation."
        )

    return CheckResult(
        check_id="group_leakage",
        status=status,
        message=message,
        metric=total_leaked_groups,
        threshold=max_shared_groups,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": test_rows,
            "train_groups": len(train_groups),
            "test_groups": len(test_groups),
            "folds_checked": folds_col,
        },
        details=group_details,
    )
