"""Audit orchestration runner and Python API entrypoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from caliper.audit.contract import check_feature_contract
from caliper.audit.duplicates import check_conflicting_labels, check_exact_duplicate_overlap
from caliper.audit.groups import check_group_leakage
from caliper.audit.proxy import check_target_proxy
from caliper.audit.report import AuditReport, compute_decision, compute_exit_code
from caliper.audit.schema_checks import check_schema_novelty
from caliper.audit.temporal import check_temporal_leakage
from caliper.fingerprint import _utc_timestamp, input_metadata, policy_metadata
from caliper.io.readers import read_tabular
from caliper.policy import AuditPolicy, load_policy, resolve_policy_path
from caliper.results import CheckResult, CheckStatus


def _apply_policy_promotions(
    results: list[CheckResult],
    promote_warnings: Sequence[str],
) -> list[CheckResult]:
    promoted_set = set(promote_warnings)
    if not promoted_set:
        return results
    out: list[CheckResult] = []
    for res in results:
        if res.status == CheckStatus.WARN and res.check_id in promoted_set:
            updated_details = dict(res.details)
            updated_details["promoted_from_warn"] = True
            out.append(
                replace(
                    res,
                    status=CheckStatus.FAIL,
                    message=f"{res.message} [promoted to FAIL by policy]",
                    details=updated_details,
                )
            )
        else:
            out.append(res)
    return out


def run_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str | None = None,
    target_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    folds_col: str | None = None,
    prediction_time_col: str | None = None,
    label_end_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    forbidden_columns: Sequence[str] | None = None,
    max_overlap_rate: float | None = None,
    max_conflicting_label_rows: int | None = None,
    max_shared_groups: int | None = None,
    max_future_leak_rows: int | None = None,
    min_time_gap: str | float | int | None = None,
    normalize_strings: bool = False,
    policy: AuditPolicy | None = None,
) -> list[CheckResult]:
    """Execute Caliper leakage audit checks directly on in-memory DataFrames.

    Runs duplicate overlap, group leakage, temporal lookahead/window, conflicting-label,
    feature-contract, target-proxy, and schema-novelty checks, then applies
    ``policy.promote_warnings``.

    Args:
        train_df: Training partition DataFrame.
        test_df: Evaluation/holdout partition DataFrame.
        group_col: Entity identifier column that must not cross train/test or CV folds.
        target_col: Label column excluded from feature duplicate checks.
        time_col: Event/observation timestamp column checked for chronological leakage.
        id_col: Row key excluded from exact feature deduplication.
        folds_col: Pre-assigned CV fold identifier column checked for cross-fold group leakage.
        prediction_time_col: Prediction timestamp column checked against observation/label windows.
        label_end_col: Delayed label-window end timestamp checked against test start.
        feature_cols: Explicit feature subset; defaults to shared non-ID/non-target columns.
        forbidden_columns: Additional post-outcome column names prohibited in both partitions.
        max_overlap_rate: Override for ``policy.max_duplicate_overlap_rate``.
        max_conflicting_label_rows: Override for ``policy.max_conflicting_label_rows``.
        max_shared_groups: Override for ``policy.max_shared_groups``.
        max_future_leak_rows: Override for ``policy.max_future_leak_rows``.
        min_time_gap: Override embargo duration (e.g. ``"7d"``) or numeric gap.
        normalize_strings: Strip leading and trailing whitespace from string cells during duplicate hashing.
        policy: Optional :class:`~caliper.policy.AuditPolicy` thresholds.

    Returns:
        Ordered list of :class:`~caliper.results.CheckResult` instances.
    """
    active_policy = policy or AuditPolicy()
    eff_overlap_rate = active_policy.max_duplicate_overlap_rate if max_overlap_rate is None else max_overlap_rate
    eff_conflicting = (
        active_policy.max_conflicting_label_rows if max_conflicting_label_rows is None else max_conflicting_label_rows
    )
    eff_shared_groups = active_policy.max_shared_groups if max_shared_groups is None else max_shared_groups
    eff_future_rows = active_policy.max_future_leak_rows if max_future_leak_rows is None else max_future_leak_rows
    eff_time_gap = active_policy.min_time_gap if min_time_gap is None else min_time_gap
    eff_forbidden = (
        tuple(dict.fromkeys([*active_policy.forbidden_columns, *forbidden_columns]))
        if forbidden_columns is not None
        else active_policy.forbidden_columns
    )

    results = [
        check_exact_duplicate_overlap(
            train_df,
            test_df,
            feature_cols=feature_cols,
            target_col=target_col,
            id_col=id_col,
            max_overlap_rate=eff_overlap_rate,
            normalize_strings=normalize_strings,
        ),
        check_group_leakage(
            train_df,
            test_df,
            group_col=group_col,
            folds_col=folds_col,
            max_shared_groups=eff_shared_groups,
            max_null_rate=active_policy.max_null_rate,
        ),
        check_temporal_leakage(
            train_df,
            test_df,
            time_col=time_col,
            prediction_time_col=prediction_time_col,
            label_end_col=label_end_col,
            min_time_gap=eff_time_gap,
            max_future_leak_rows=eff_future_rows,
            allow_boundary_ties=active_policy.allow_boundary_ties,
            max_null_rate=active_policy.max_null_rate,
        ),
        check_conflicting_labels(
            train_df,
            test_df,
            target_col=target_col,
            feature_cols=feature_cols,
            id_col=id_col,
            max_conflicting_label_rows=eff_conflicting,
            normalize_strings=normalize_strings,
        ),
        check_feature_contract(
            train_df,
            test_df,
            target_col=target_col,
            group_col=group_col,
            time_col=time_col,
            id_col=id_col,
            folds_col=folds_col,
            feature_cols=feature_cols,
            forbidden_columns=eff_forbidden,
        ),
        check_target_proxy(
            train_df,
            test_df,
            target_col=target_col,
            feature_cols=feature_cols,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            folds_col=folds_col,
        ),
        check_schema_novelty(
            train_df,
            test_df,
            target_col=target_col,
            id_col=id_col,
            group_col=group_col,
            time_col=time_col,
            folds_col=folds_col,
        ),
    ]
    return _apply_policy_promotions(results, active_policy.promote_warnings)


def _coerce_split_input(source: pd.DataFrame | Path | str, role: str) -> tuple[pd.DataFrame, Path | None]:
    if isinstance(source, pd.DataFrame):
        return source, None
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"{role} dataset file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path for {role}, got directory: {path}")
    return read_tabular(path), path


def audit_splits(
    train: pd.DataFrame | Path | str,
    test: pd.DataFrame | Path | str,
    *,
    group_col: str | None = None,
    target_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    folds_col: str | None = None,
    prediction_time_col: str | None = None,
    label_end_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    forbidden_columns: Sequence[str] | None = None,
    max_overlap_rate: float | None = None,
    max_conflicting_label_rows: int | None = None,
    max_shared_groups: int | None = None,
    max_future_leak_rows: int | None = None,
    min_time_gap: str | float | int | None = None,
    normalize_strings: bool = False,
    policy: AuditPolicy | Path | str | None = None,
    include_timestamp: bool = True,
) -> AuditReport:
    """Run all Caliper leakage audit gates and return a typed :class:`AuditReport`.

    Accepts either in-memory ``pandas.DataFrame`` objects or filesystem paths loaded through
    :func:`caliper.io.read_tabular`. Aliased as ``caliper.audit``.

    Args:
        train: Training DataFrame or dataset file path.
        test: Test/holdout DataFrame or dataset file path.
        group_col: Entity column checked for overlap across train/test and ``folds_col``.
        target_col: Target column excluded from duplicate feature comparison and used by label/proxy checks.
        time_col: Monotonic event timestamp column checked for chronological lookahead.
        id_col: Row identifier excluded from duplicate feature comparison.
        folds_col: Cross-validation fold column checked for group overlap across folds.
        prediction_time_col: Prediction timestamp checked against observation/label end times.
        label_end_col: Delayed label observation cutoff timestamp checked against test start.
        feature_cols: Explicit columns treated as features.
        forbidden_columns: Post-outcome column names prohibited in feature sets.
        max_overlap_rate: Override for ``policy.max_duplicate_overlap_rate``.
        max_conflicting_label_rows: Override for ``policy.max_conflicting_label_rows``.
        max_shared_groups: Override for ``policy.max_shared_groups``.
        max_future_leak_rows: Override for ``policy.max_future_leak_rows``.
        min_time_gap: Required embargo gap (e.g. ``"7d"``) between train end and test start.
        normalize_strings: Normalize string whitespace/casing before hashing feature rows.
        policy: :class:`~caliper.policy.AuditPolicy` instance or path to a ``caliper.toml`` file
            (when ``None``, auto-discovers ``./caliper.toml`` if present, else uses defaults).
        include_timestamp: Include UTC ``generated_at`` ISO timestamp in report serialization.

    Returns:
        Frozen :class:`AuditReport` containing ``checks``, ``decision``, ``passed``, and ``exit_code``.

    Example:
        ```python
        import caliper
        report = caliper.audit(train_df, test_df, group_col="patient_id", target_col="label")
        assert report.passed, report.to_json()
        ```
    """
    train_df, train_path = _coerce_split_input(train, "Training")
    test_df, test_path = _coerce_split_input(test, "Test")

    policy_path: Path | None = None
    if isinstance(policy, AuditPolicy):
        active_policy = policy
    else:
        policy_path = resolve_policy_path(Path(policy) if isinstance(policy, (Path, str)) else None)
        active_policy = load_policy(policy_path)

    results = tuple(
        run_audit(
            train_df,
            test_df,
            group_col=group_col,
            target_col=target_col,
            time_col=time_col,
            id_col=id_col,
            folds_col=folds_col,
            prediction_time_col=prediction_time_col,
            label_end_col=label_end_col,
            feature_cols=feature_cols,
            forbidden_columns=forbidden_columns,
            max_overlap_rate=max_overlap_rate,
            max_conflicting_label_rows=max_conflicting_label_rows,
            max_shared_groups=max_shared_groups,
            max_future_leak_rows=max_future_leak_rows,
            min_time_gap=min_time_gap,
            normalize_strings=normalize_strings,
            policy=active_policy,
        )
    )
    exit_code = compute_exit_code(results)
    decision = compute_decision(results, exit_code=exit_code)
    inputs = {
        "train": input_metadata(train_df, path=train_path),
        "test": input_metadata(test_df, path=test_path),
    }
    return AuditReport(
        results=results,
        train_rows=len(train_df),
        test_rows=len(test_df),
        inputs=inputs,
        policy_info=policy_metadata(policy_path),
        decision=decision,
        passed=exit_code == 0,
        exit_code=exit_code,
        generated_at=_utc_timestamp() if include_timestamp else None,
    )
