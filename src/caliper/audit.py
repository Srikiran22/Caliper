"""Core train/test leakage audit checks for Caliper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from caliper.policy import AuditPolicy
from caliper.results import CheckResult, CheckStatus

_NAN_SENTINEL = object()


def _canonical_row(row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Normalize NaN/NA/None values into a hashable sentinel for exact row matching."""
    normalized: list[Any] = []
    for val in row:
        try:
            is_na = bool(pd.isna(val))
        except (TypeError, ValueError):
            is_na = False
        if is_na:
            normalized.append(_NAN_SENTINEL)
        elif isinstance(val, (dict, list, set)):
            normalized.append(repr(val))
        else:
            normalized.append(val)
    return tuple(normalized)


def _validate_split_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
) -> list[str]:
    """Validate that train/test splits are non-empty and share comparable columns."""
    if train_df is None or train_df.empty:
        raise ValueError("Training dataset is empty.")
    if test_df is None or test_df.empty:
        raise ValueError("Test dataset is empty.")

    test_col_set = set(test_df.columns)
    common_cols = [col for col in train_df.columns if col in test_col_set]
    if not common_cols:
        raise ValueError("Training and test datasets share no common columns.")

    if target_col is not None and (target_col not in train_df.columns or target_col not in test_df.columns):
        raise ValueError(f"Target column {target_col!r} not found in both train and test datasets.")

    return common_cols


def check_exact_duplicate_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    target_col: str | None = None,
    max_overlap_rate: float = 0.0,
) -> CheckResult:
    """Detect exact duplicate rows shared between train and test splits."""
    if max_overlap_rate < 0.0 or max_overlap_rate > 1.0:
        raise ValueError(f"max_overlap_rate must be between 0.0 and 1.0; got {max_overlap_rate!r}")

    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)

    if feature_cols is not None:
        compare_cols = list(feature_cols)
        missing_train = [c for c in compare_cols if c not in train_df.columns]
        missing_test = [c for c in compare_cols if c not in test_df.columns]
        if missing_train or missing_test:
            raise ValueError(
                f"Feature columns missing in split(s): train={missing_train}, test={missing_test}"
            )
    else:
        non_target_cols = [c for c in common_cols if c != target_col]
        compare_cols = non_target_cols if non_target_cols else common_cols

    if not compare_cols:
        raise ValueError("No comparable columns available for duplicate overlap check.")

    train_keys = {
        _canonical_row(row) for row in train_df[compare_cols].itertuples(index=False, name=None)
    }
    overlap_rows = sum(
        1
        for row in test_df[compare_cols].itertuples(index=False, name=None)
        if _canonical_row(row) in train_keys
    )
    test_rows = len(test_df)
    overlap_rate = overlap_rows / test_rows

    failed = overlap_rows > 0 if max_overlap_rate == 0.0 else overlap_rate > max_overlap_rate

    status = CheckStatus.FAIL if failed else CheckStatus.PASS
    metric_val = round(overlap_rate, 6)
    message = (
        f"Found {overlap_rows}/{test_rows} exact duplicate test row(s) matching training rows "
        f"({overlap_rate:.2%} overlap, max allowed {max_overlap_rate:.2%})."
        if failed
        else f"Zero disallowed duplicate overlap ({overlap_rows}/{test_rows} matching rows)."
    )
    return CheckResult(
        check_id="exact_duplicate_overlap",
        status=status,
        message=message,
        metric=metric_val,
        threshold=max_overlap_rate,
        details={
            "overlap_rows": overlap_rows,
            "test_rows": test_rows,
            "train_rows": len(train_df),
            "columns_checked": len(compare_cols),
        },
    )


def check_group_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str | None = None,
    max_shared_groups: int = 0,
) -> CheckResult:
    """Detect shared group identifiers across train and test splits."""
    if max_shared_groups < 0:
        raise ValueError(f"max_shared_groups must be >= 0; got {max_shared_groups!r}")

    _validate_split_frames(train_df, test_df)

    if group_col is None:
        return CheckResult(
            check_id="group_leakage",
            status=CheckStatus.SKIPPED,
            message="Group leakage check skipped: no --group-col supplied.",
            metric=None,
            threshold=max_shared_groups,
        )

    if group_col not in train_df.columns or group_col not in test_df.columns:
        raise ValueError(f"Group column {group_col!r} not found in both train and test datasets.")

    train_groups = set(train_df[group_col].dropna().tolist())
    test_groups = set(test_df[group_col].dropna().tolist())
    shared_groups = train_groups & test_groups
    shared_count = len(shared_groups)
    leaked_test_rows = int(test_df[group_col].isin(shared_groups).sum()) if shared_count > 0 else 0
    test_rows = len(test_df)

    failed = shared_count > max_shared_groups
    status = CheckStatus.FAIL if failed else CheckStatus.PASS
    message = (
        f"Detected {shared_count} shared group(s) across train and test splits in '{group_col}' "
        f"affecting {leaked_test_rows}/{test_rows} test row(s) (max allowed {max_shared_groups})."
        if failed
        else f"No disallowed group leakage in '{group_col}' ({shared_count} shared groups)."
    )
    return CheckResult(
        check_id="group_leakage",
        status=status,
        message=message,
        metric=shared_count,
        threshold=max_shared_groups,
        details={
            "group_col": group_col,
            "shared_groups": shared_count,
            "leaked_test_rows": leaked_test_rows,
            "test_rows": test_rows,
            "leaked_row_rate": round(leaked_test_rows / test_rows, 4),
            "sample_shared_groups": sorted(map(str, shared_groups))[:10],
        },
    )


def check_temporal_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    time_col: str | None = None,
    max_future_leak_rows: int = 0,
) -> CheckResult:
    """Detect training rows strictly newer than the earliest test observation."""
    if max_future_leak_rows < 0:
        raise ValueError(f"max_future_leak_rows must be >= 0; got {max_future_leak_rows!r}")

    _validate_split_frames(train_df, test_df)

    if time_col is None:
        return CheckResult(
            check_id="temporal_leakage",
            status=CheckStatus.SKIPPED,
            message="Temporal leakage check skipped: no --time-col supplied.",
            metric=None,
            threshold=max_future_leak_rows,
        )

    if time_col not in train_df.columns or time_col not in test_df.columns:
        raise ValueError(f"Time column {time_col!r} not found in both train and test datasets.")

    train_raw = train_df[time_col].dropna()
    test_raw = test_df[time_col].dropna()
    if train_raw.empty or test_raw.empty:
        raise ValueError(f"Time column {time_col!r} contains no non-null values in train or test.")

    if is_numeric_dtype(train_raw) and is_numeric_dtype(test_raw):
        train_times = pd.to_numeric(train_raw, errors="coerce")
        test_times = pd.to_numeric(test_raw, errors="coerce")
    else:
        train_times = pd.to_datetime(train_raw, errors="coerce", format="mixed")
        test_times = pd.to_datetime(test_raw, errors="coerce", format="mixed")

    if train_times.isna().any() or test_times.isna().any():
        raise ValueError(f"Time column {time_col!r} contains unparseable timestamps or numeric order values.")

    test_cutoff = test_times.min()
    future_rows = int((train_times > test_cutoff).sum())
    failed = future_rows > max_future_leak_rows
    status = CheckStatus.FAIL if failed else CheckStatus.PASS
    message = (
        f"Detected {future_rows} training row(s) after earliest test timestamp {test_cutoff} in '{time_col}' "
        f"(max allowed {max_future_leak_rows})."
        if failed
        else f"No disallowed temporal leakage in '{time_col}' ({future_rows} future training rows)."
    )
    return CheckResult(
        check_id="temporal_leakage",
        status=status,
        message=message,
        metric=future_rows,
        threshold=max_future_leak_rows,
        details={
            "time_col": time_col,
            "future_train_rows": future_rows,
            "train_max": str(train_times.max()),
            "test_min": str(test_cutoff),
        },
    )


def run_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str | None = None,
    target_col: str | None = None,
    time_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    max_overlap_rate: float | None = None,
    max_shared_groups: int | None = None,
    max_future_leak_rows: int | None = None,
    policy: AuditPolicy | None = None,
) -> list[CheckResult]:
    """Execute Caliper leakage audit gates on a train/test split."""
    active_policy = policy or AuditPolicy()
    eff_overlap_rate = active_policy.max_duplicate_overlap_rate if max_overlap_rate is None else max_overlap_rate
    eff_shared_groups = active_policy.max_shared_groups if max_shared_groups is None else max_shared_groups
    eff_future_rows = active_policy.max_future_leak_rows if max_future_leak_rows is None else max_future_leak_rows
    return [
        check_exact_duplicate_overlap(
            train_df,
            test_df,
            feature_cols=feature_cols,
            target_col=target_col,
            max_overlap_rate=eff_overlap_rate,
        ),
        check_group_leakage(
            train_df,
            test_df,
            group_col=group_col,
            max_shared_groups=eff_shared_groups,
        ),
        check_temporal_leakage(
            train_df,
            test_df,
            time_col=time_col,
            max_future_leak_rows=eff_future_rows,
        ),
    ]


def compute_exit_code(results: Sequence[CheckResult]) -> int:
    """Return 1 if any check failed, else 0."""
    return 1 if any(r.status == CheckStatus.FAIL for r in results) else 0


def audit_to_dict(
    results: Sequence[CheckResult],
    *,
    train_rows: int,
    test_rows: int,
) -> dict[str, Any]:
    """Build the canonical JSON-serializable audit summary payload."""
    exit_code = compute_exit_code(results)
    return {
        "passed": exit_code == 0,
        "exit_code": exit_code,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "checks": [r.to_dict() for r in results],
    }
