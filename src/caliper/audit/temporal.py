"""Temporal ordering, duration embargo, and label-window leakage checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from caliper.audit.validation import _validate_non_negative_int, _validate_split_frames, _validate_unit_float
from caliper.policy import parse_min_time_gap
from caliper.results import CheckResult, CheckStatus

_DEFAULT_MAX_NULL_RATE = 0.50


def _parse_single_temporal_series(raw: pd.Series, col_name: str) -> tuple[pd.Series, bool, bool]:
    """Parse one non-null temporal series, returning (series, is_numeric, is_tz_aware)."""
    if is_bool_dtype(raw):
        raise ValueError(f"Time column {col_name!r} cannot be boolean dtype.")
    if is_numeric_dtype(raw):
        parsed = pd.to_numeric(raw, errors="coerce")
        if parsed.isna().any():
            raise ValueError(f"Time column {col_name!r} contains unparseable numeric values.")
        if not np.isfinite(parsed.to_numpy(dtype=float)).all():
            raise ValueError(f"Time column {col_name!r} contains non-finite (+/-inf) values.")
        return parsed, True, False

    parsed = pd.to_datetime(raw, errors="coerce", format="mixed")
    if parsed.isna().any():
        raise ValueError(f"Time column {col_name!r} contains unparseable timestamps.")
    if parsed.dtype == object or getattr(parsed.dt, "tz", None) is not None:
        parsed = pd.to_datetime(raw, errors="coerce", format="mixed", utc=True)
        if parsed.isna().any():
            raise ValueError(f"Time column {col_name!r} contains unparseable timestamps.")
        return parsed, False, True
    return parsed, False, False


def _parse_temporal_pair(
    train_raw: pd.Series,
    test_raw: pd.Series,
    col_name: str,
) -> tuple[pd.Series, pd.Series, bool, bool]:
    """Parse matching numeric or datetime columns consistently across train and test."""
    tr_parsed, tr_num, tr_tz = _parse_single_temporal_series(train_raw, col_name)
    te_parsed, te_num, te_tz = _parse_single_temporal_series(test_raw, col_name)
    if tr_num != te_num:
        raise ValueError(
            f"Time column {col_name!r} has incompatible dtypes across splits ({train_raw.dtype} vs {test_raw.dtype})."
        )
    if tr_num:
        return tr_parsed, te_parsed, True, False

    tz_normalized = False
    if tr_tz != te_tz:
        tr_parsed = pd.to_datetime(train_raw, errors="coerce", format="mixed", utc=True)
        te_parsed = pd.to_datetime(test_raw, errors="coerce", format="mixed", utc=True)
        tz_normalized = True
    elif tr_tz:
        tz_normalized = True
    return tr_parsed, te_parsed, False, tz_normalized


def _normalize_same_tz(series: pd.Series, reference_tz_aware: bool) -> pd.Series:
    if reference_tz_aware:
        return pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    return series


def _pair_violation_count_and_train_mask(
    df: pd.DataFrame,
    time_col: str,
    prediction_time_col: str,
) -> tuple[int, np.ndarray]:
    """Return (violation_count, positional_bool_mask) where time_col > prediction_time_col row-by-row."""
    pair_mask = df[time_col].notna() & df[prediction_time_col].notna()
    viol_pos_mask = np.zeros(len(df), dtype=bool)
    if not bool(pair_mask.any()):
        return 0, viol_pos_mask
    t_sub, p_sub, _, _ = _parse_temporal_pair(
        df.loc[pair_mask, time_col],
        df.loc[pair_mask, prediction_time_col],
        prediction_time_col,
    )
    pair_viol = t_sub.to_numpy() > p_sub.to_numpy()
    pair_positions = np.flatnonzero(pair_mask.to_numpy())
    viol_pos_mask[pair_positions[pair_viol]] = True
    return int(pair_viol.sum()), viol_pos_mask


def _format_temporal_message(
    *,
    status: CheckStatus,
    time_col: str,
    test_cutoff: Any,
    total_violations: int,
    affected_rows: int,
    n_train: int,
    affected_rate: float,
    strictly_future_rows: int,
    boundary_tie_rows: int,
    embargo_violation_rows: int,
    label_window_leak_rows: int,
    pred_order_violations: int,
    test_prediction_order_violations: int,
    max_future_leak_rows: int,
    train_null_rate: float,
    test_null_rate: float,
    high_null_columns: list[str] | None = None,
) -> str:
    if status == CheckStatus.FAIL:
        if affected_rows == 0 and test_prediction_order_violations > 0:
            return (
                f"Detected {total_violations} test prediction-order violation(s) where '{time_col}' follows prediction time "
                f"(test_pred_order={test_prediction_order_violations}, pred_order={pred_order_violations}; max allowed {max_future_leak_rows})."
            )
        return (
            f"Detected {total_violations} temporal violation(s) against test cutoff {test_cutoff} in '{time_col}' "
            f"(affecting {affected_rows}/{n_train} train row(s) [{affected_rate:.2%}]; "
            f"future={strictly_future_rows}, ties={boundary_tie_rows}, embargo={embargo_violation_rows}, "
            f"label_window={label_window_leak_rows}, pred_order={pred_order_violations}; max allowed {max_future_leak_rows})."
        )
    if status == CheckStatus.WARN:
        aux_note = f"; auxiliary nulls: {', '.join(high_null_columns)}" if high_null_columns else ""
        return (
            f"High null rate in temporal column(s) for '{time_col}' "
            f"(train={train_null_rate:.1%}, test={test_null_rate:.1%}{aux_note}); "
            f"{total_violations} non-null violations found."
        )
    return f"No disallowed temporal leakage in '{time_col}' ({total_violations} violations)."


def check_temporal_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    time_col: str | None = None,
    prediction_time_col: str | None = None,
    label_end_col: str | None = None,
    min_time_gap: str | float | int | None = None,
    max_future_leak_rows: int = 0,
    allow_boundary_ties: bool = False,
    max_null_rate: float = _DEFAULT_MAX_NULL_RATE,
) -> CheckResult:
    """Detect lookahead, boundary ties, duration embargo violations, and delayed label-window overlap.

    Verifies that training observations (and optional ``prediction_time_col`` /
    ``label_end_col`` windows) finish strictly before the earliest test observation (plus any
    configured ``min_time_gap`` embargo). Emits ``SKIPPED`` when ``time_col`` is ``None``
    or entirely null, and rejects boolean or non-finite timestamps.

    Args:
        train_df: Training partition DataFrame.
        test_df: Test partition DataFrame.
        time_col: Event/observation timestamp or monotonic order column.
        prediction_time_col: Optional prediction timestamp column checked against observation/label windows.
        label_end_col: Optional training label-window completion timestamp checked against test start.
        min_time_gap: Required embargo gap (e.g. ``"7d"``, ``"24h"``, or numeric units).
        max_future_leak_rows: Maximum tolerated offending rows before failing.
        allow_boundary_ties: Allow training timestamps equal to earliest test timestamp when no gap is set.
        max_null_rate: Null-fraction ceiling triggering low-evidence warnings.

    Returns:
        :class:`~caliper.results.CheckResult` with ``check_id="temporal_leakage"``.
    """
    max_future_leak_rows = _validate_non_negative_int(max_future_leak_rows, "max_future_leak_rows")
    max_null_rate = _validate_unit_float(max_null_rate, "max_null_rate")
    parsed_gap = parse_min_time_gap(min_time_gap)

    _validate_split_frames(train_df, test_df)

    if time_col is None:
        return CheckResult(
            check_id="temporal_leakage",
            status=CheckStatus.SKIPPED,
            message="Temporal leakage check skipped: no --time-col supplied.",
            metric=None,
            threshold=max_future_leak_rows,
            sufficient_evidence=False,
            evidence={"train_rows": len(train_df), "test_rows": len(test_df), "time_col": None},
        )

    if time_col not in train_df.columns or time_col not in test_df.columns:
        raise ValueError(f"Time column {time_col!r} not found in both train and test datasets.")

    train_series = train_df[time_col]
    test_series = test_df[time_col]
    train_null_rows = int(train_series.isna().sum())
    test_null_rows = int(test_series.isna().sum())
    train_null_rate = round(train_null_rows / len(train_df), 4)
    test_null_rate = round(test_null_rows / len(test_df), 4)

    train_raw = train_series.dropna()
    test_raw = test_series.dropna()
    if train_raw.empty or test_raw.empty:
        return CheckResult(
            check_id="temporal_leakage",
            status=CheckStatus.SKIPPED,
            message=(
                f"Temporal leakage check skipped: '{time_col}' has no non-null values in "
                f"{'train' if train_raw.empty else 'test'} split."
            ),
            metric=None,
            threshold=max_future_leak_rows,
            sufficient_evidence=False,
            evidence={
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "train_non_null_rows": int(len(train_raw)),
                "test_non_null_rows": int(len(test_raw)),
            },
            details={
                "time_col": time_col,
                "train_null_rows": train_null_rows,
                "test_null_rows": test_null_rows,
                "train_null_rate": train_null_rate,
                "test_null_rate": test_null_rate,
            },
        )

    train_times, test_times, is_numeric, tz_normalized = _parse_temporal_pair(train_raw, test_raw, time_col)

    gap_delta: Any
    if parsed_gap is None:
        gap_delta = 0.0 if is_numeric else pd.Timedelta(0)
    elif is_numeric:
        if isinstance(parsed_gap, pd.Timedelta):
            raise ValueError(
                f"min_time_gap={min_time_gap!r} is a duration string, but time_col {time_col!r} is numeric."
            )
        gap_delta = float(parsed_gap)
    else:
        gap_delta = parsed_gap if isinstance(parsed_gap, pd.Timedelta) else pd.Timedelta(seconds=float(parsed_gap))

    # Parse and timezone-align all optional temporal columns BEFORE computing test_cutoff and masks.
    te_pred: pd.Series | None = None
    te_pred_raw: pd.Series | None = None
    pred_is_tz_aware = False
    train_prediction_order_violations = 0
    test_prediction_order_violations = 0
    tr_pred_pos_mask = np.zeros(len(train_df), dtype=bool)
    pred_train_null_rows: int | None = None
    pred_test_null_rows: int | None = None
    pred_train_null_rate: float | None = None
    pred_test_null_rate: float | None = None
    pred_train_evaluated_rows: int | None = None
    pred_test_evaluated_rows: int | None = None
    high_null_columns: list[str] = []

    if prediction_time_col is not None:
        if prediction_time_col not in train_df.columns or prediction_time_col not in test_df.columns:
            raise ValueError(
                f"Prediction time column {prediction_time_col!r} not found in both train and test datasets."
            )
        pred_train_null_rows = int(train_df[prediction_time_col].isna().sum())
        pred_test_null_rows = int(test_df[prediction_time_col].isna().sum())
        pred_train_null_rate = round(pred_train_null_rows / len(train_df), 4)
        pred_test_null_rate = round(pred_test_null_rows / len(test_df), 4)
        tr_pred_raw = train_df[prediction_time_col].dropna()
        te_pred_raw = test_df[prediction_time_col].dropna()
        if tr_pred_raw.empty or te_pred_raw.empty:
            empty_split = "train" if tr_pred_raw.empty else "test"
            return CheckResult(
                check_id="temporal_leakage",
                status=CheckStatus.SKIPPED,
                message=(
                    f"Temporal leakage check skipped: supplied prediction_time_col '{prediction_time_col}' "
                    f"has no non-null values in {empty_split} split."
                ),
                metric=None,
                threshold=max_future_leak_rows,
                sufficient_evidence=False,
                evidence={
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                    "prediction_time_col": prediction_time_col,
                    "prediction_time_train_non_null_rows": int(len(tr_pred_raw)),
                    "prediction_time_test_non_null_rows": int(len(te_pred_raw)),
                },
                details={
                    "time_col": time_col,
                    "prediction_time_col": prediction_time_col,
                    "prediction_time_train_null_rows": pred_train_null_rows,
                    "prediction_time_test_null_rows": pred_test_null_rows,
                    "prediction_time_train_null_rate": pred_train_null_rate,
                    "prediction_time_test_null_rate": pred_test_null_rate,
                },
            )
        _, te_pred, pred_is_numeric, pred_is_tz_aware = _parse_temporal_pair(
            tr_pred_raw, te_pred_raw, prediction_time_col
        )
        if pred_is_numeric != is_numeric:
            raise ValueError(f"{prediction_time_col!r} dtype must match {time_col!r}.")
        pred_train_evaluated_rows = int((train_df[time_col].notna() & train_df[prediction_time_col].notna()).sum())
        pred_test_evaluated_rows = int((test_df[time_col].notna() & test_df[prediction_time_col].notna()).sum())
        train_prediction_order_violations, tr_pred_pos_mask = _pair_violation_count_and_train_mask(
            train_df, time_col, prediction_time_col
        )
        test_prediction_order_violations, _ = _pair_violation_count_and_train_mask(
            test_df, time_col, prediction_time_col
        )
        if pred_train_null_rate > max_null_rate or pred_test_null_rate > max_null_rate:
            high_null_columns.append(
                f"{prediction_time_col}(train={pred_train_null_rate:.1%}, test={pred_test_null_rate:.1%})"
            )

    tr_label: pd.Series | None = None
    tr_label_raw: pd.Series | None = None
    label_is_tz_aware = False
    label_end_train_null_rows: int | None = None
    label_end_train_null_rate: float | None = None
    label_end_evaluated_rows: int | None = None
    if label_end_col is not None:
        if label_end_col not in train_df.columns:
            raise ValueError(f"Label end column {label_end_col!r} not found in training dataset.")
        label_end_train_null_rows = int(train_df[label_end_col].isna().sum())
        label_end_train_null_rate = round(label_end_train_null_rows / len(train_df), 4)
        tr_label_raw = train_df[label_end_col].dropna()
        if tr_label_raw.empty:
            return CheckResult(
                check_id="temporal_leakage",
                status=CheckStatus.SKIPPED,
                message=(
                    f"Temporal leakage check skipped: supplied label_end_col '{label_end_col}' "
                    "has no non-null values in train split."
                ),
                metric=None,
                threshold=max_future_leak_rows,
                sufficient_evidence=False,
                evidence={
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                    "label_end_col": label_end_col,
                    "label_end_train_non_null_rows": 0,
                },
                details={
                    "time_col": time_col,
                    "label_end_col": label_end_col,
                    "label_end_train_null_rows": label_end_train_null_rows,
                    "label_end_train_null_rate": label_end_train_null_rate,
                },
            )
        tr_label, label_is_numeric, label_is_tz_aware = _parse_single_temporal_series(tr_label_raw, label_end_col)
        if label_is_numeric != is_numeric:
            raise ValueError(f"{label_end_col!r} dtype must match {time_col!r}.")
        label_end_evaluated_rows = int(len(tr_label_raw))
        if label_end_train_null_rate > max_null_rate:
            high_null_columns.append(f"{label_end_col}(train={label_end_train_null_rate:.1%})")

    if not is_numeric and (tz_normalized or pred_is_tz_aware or label_is_tz_aware):
        tz_normalized = True
        train_times = _normalize_same_tz(train_raw, True)
        test_times = _normalize_same_tz(test_raw, True)
        if te_pred_raw is not None:
            te_pred = _normalize_same_tz(te_pred_raw, True)
        if tr_label_raw is not None:
            tr_label = _normalize_same_tz(tr_label_raw, True)

    pred_order_violations = train_prediction_order_violations + test_prediction_order_violations
    test_cutoff = test_times.min()
    if te_pred is not None:
        test_cutoff = min(test_cutoff, te_pred.min())

    train_non_null_positions = np.flatnonzero(train_series.notna().to_numpy())
    strictly_future_mask = train_times > test_cutoff
    boundary_tie_mask = train_times == test_cutoff
    strictly_future_rows = int(strictly_future_mask.sum())
    boundary_tie_rows = int(boundary_tie_mask.sum())

    base_leak_mask = strictly_future_mask if allow_boundary_ties else (strictly_future_mask | boundary_tie_mask)

    embargo_cutoff = test_cutoff - gap_delta
    has_positive_gap = (gap_delta > 0.0) if is_numeric else (gap_delta > pd.Timedelta(0))
    if has_positive_gap:
        embargo_mask = (train_times >= embargo_cutoff) if not allow_boundary_ties else (train_times > embargo_cutoff)
        embargo_violation_rows = int((embargo_mask & ~base_leak_mask).sum())
    else:
        embargo_mask = base_leak_mask
        embargo_violation_rows = 0

    train_violating_pos_mask = np.zeros(len(train_df), dtype=bool)
    train_violating_pos_mask[train_non_null_positions[(base_leak_mask | embargo_mask).to_numpy()]] = True
    train_violating_pos_mask |= tr_pred_pos_mask

    label_window_leak_rows = 0
    label_end_max_str: str | None = None
    if tr_label is not None and label_end_col is not None:
        label_end_max_str = str(tr_label.max())
        label_window_leak_mask = (tr_label > embargo_cutoff) if allow_boundary_ties else (tr_label >= embargo_cutoff)
        label_window_leak_rows = int(label_window_leak_mask.sum())
        label_non_null_positions = np.flatnonzero(train_df[label_end_col].notna().to_numpy())
        train_violating_pos_mask[label_non_null_positions[label_window_leak_mask.to_numpy()]] = True

    violating_positions = np.flatnonzero(train_violating_pos_mask)
    affected_rows = int(len(violating_positions))
    total_violations = affected_rows + test_prediction_order_violations
    affected_rate = round(affected_rows / len(train_df), 4)
    sample_violating_indices = sorted(str(train_df.index[pos]) for pos in violating_positions)[:10]
    failed = total_violations > max_future_leak_rows
    high_nulls = train_null_rate > max_null_rate or test_null_rate > max_null_rate or bool(high_null_columns)

    status = CheckStatus.FAIL if failed else (CheckStatus.WARN if high_nulls else CheckStatus.PASS)
    message = _format_temporal_message(
        status=status,
        time_col=time_col,
        test_cutoff=test_cutoff,
        total_violations=total_violations,
        affected_rows=affected_rows,
        n_train=len(train_df),
        affected_rate=affected_rate,
        strictly_future_rows=strictly_future_rows,
        boundary_tie_rows=boundary_tie_rows,
        embargo_violation_rows=embargo_violation_rows,
        label_window_leak_rows=label_window_leak_rows,
        pred_order_violations=pred_order_violations,
        test_prediction_order_violations=test_prediction_order_violations,
        max_future_leak_rows=max_future_leak_rows,
        train_null_rate=train_null_rate,
        test_null_rate=test_null_rate,
        high_null_columns=high_null_columns,
    )

    temporal_details: dict[str, Any] = {
        "time_col": time_col,
        "prediction_time_col": prediction_time_col,
        "label_end_col": label_end_col,
        "min_time_gap": None if min_time_gap is None else str(min_time_gap),
        "future_train_rows": affected_rows,
        "affected_rows": affected_rows,
        "affected_rate": affected_rate,
        "sample_violating_row_indices": sample_violating_indices,
        "strictly_future_rows": strictly_future_rows,
        "boundary_tie_rows": boundary_tie_rows,
        "embargo_violation_rows": embargo_violation_rows,
        "label_window_leak_rows": label_window_leak_rows,
        "pred_order_violations": pred_order_violations,
        "test_pred_order_violations": test_prediction_order_violations,
        "allow_boundary_ties": allow_boundary_ties,
        "tz_normalized_utc": tz_normalized,
        "train_min": str(train_times.min()),
        "train_max": str(train_times.max()),
        "test_min": str(test_cutoff),
        "test_max": str(test_times.max()),
        "embargo_cutoff": str(embargo_cutoff),
        "label_end_max": label_end_max_str,
        "train_null_rows": train_null_rows,
        "test_null_rows": test_null_rows,
        "train_null_rate": train_null_rate,
        "test_null_rate": test_null_rate,
        "time_train_evaluated_rows": int(len(train_raw)),
        "time_test_evaluated_rows": int(len(test_raw)),
        "prediction_time_train_null_rows": pred_train_null_rows,
        "prediction_time_test_null_rows": pred_test_null_rows,
        "prediction_time_train_null_rate": pred_train_null_rate,
        "prediction_time_test_null_rate": pred_test_null_rate,
        "prediction_time_train_evaluated_rows": pred_train_evaluated_rows,
        "prediction_time_test_evaluated_rows": pred_test_evaluated_rows,
        "label_end_train_null_rows": label_end_train_null_rows,
        "label_end_train_null_rate": label_end_train_null_rate,
        "label_end_evaluated_rows": label_end_evaluated_rows,
    }
    if failed:
        temporal_details["recommended_action"] = (
            f"Split chronologically on '{time_col}' so all training events (and any '{label_end_col or time_col}' windows) "
            f"finish strictly before test cutoff {test_cutoff}."
        )
    elif high_nulls:
        temporal_details["recommended_action"] = (
            f"Impute or drop rows with missing '{time_col}' timestamps (train null rate {train_null_rate:.1%}, test {test_null_rate:.1%}) "
            "before certifying chronological separation."
        )

    return CheckResult(
        check_id="temporal_leakage",
        status=status,
        message=message,
        metric=total_violations,
        threshold=max_future_leak_rows,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_non_null_rows": int(len(train_raw)),
            "test_non_null_rows": int(len(test_raw)),
            "allow_boundary_ties": allow_boundary_ties,
            "min_time_gap": None if min_time_gap is None else str(min_time_gap),
        },
        details=temporal_details,
    )
