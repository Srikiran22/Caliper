"""Unified leak-free evaluation runner and canonical JSON report container."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from caliper.audit.report import compute_decision, compute_exit_code
from caliper.evaluation.classification import evaluate_classification_task
from caliper.evaluation.estimators import (
    build_estimator_factory,
    datetime_to_epoch,
    non_finite_columns,
    normalize_problem_type,
    prepare_target_series,
)
from caliper.evaluation.regression import evaluate_regression_task
from caliper.fingerprint import (
    environment_metadata,
    input_metadata,
    policy_metadata,
    tool_metadata,
)
from caliper.io.readers import read_tabular
from caliper.policy import EvaluationPolicy, load_evaluation_policy, load_policy
from caliper.results import CheckResult

_ALLOWED_STRATEGIES = frozenset({"stratified", "iid", "group", "time"})


def _load_frame(data: pd.DataFrame | Path | str) -> tuple[pd.DataFrame, Path | None]:
    if isinstance(data, pd.DataFrame):
        return data.copy(), None
    path = Path(data)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path, got directory: {path}")
    with path.open("rb") as handle:
        return read_tabular(handle, filename=path.name), path


def _resolve_features(
    df: pd.DataFrame,
    *,
    target_col: str,
    group_col: str | None,
    time_col: str | None,
    id_col: str | None,
    feature_cols: Sequence[str] | None,
    forbidden_columns: Sequence[str],
) -> list[str]:
    if df.columns.has_duplicates:
        dupes = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
        raise ValueError(f"Dataset contains duplicate column names: {', '.join(dupes)}")

    forbidden_set = set(forbidden_columns)
    if feature_cols is not None:
        resolved = [str(c) for c in feature_cols]
        if not resolved:
            raise ValueError("feature_cols cannot be empty.")
        missing = [c for c in resolved if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found: {', '.join(missing)}")
        if target_col in resolved:
            raise ValueError(f"Target column {target_col!r} cannot be included in feature_cols.")
        leaked_forbidden = sorted(c for c in resolved if c in forbidden_set)
        if leaked_forbidden:
            raise ValueError(f"Forbidden column(s) present in feature_cols: {', '.join(leaked_forbidden)}")
        return resolved

    excluded = {target_col, *forbidden_set}
    if group_col:
        excluded.add(group_col)
    if id_col:
        excluded.add(id_col)
    if time_col:
        excluded.add(time_col)

    resolved = [str(c) for c in df.columns if str(c) not in excluded]
    if not resolved:
        raise ValueError("No usable input feature columns remain after excluding target/metadata columns.")
    return resolved


def _split_train_holdout(
    df: pd.DataFrame,
    y: pd.Series,
    *,
    strategy: str,
    group_col: str | None,
    time_col: str | None,
    test_size: float,
    seed: int,
    problem_type: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    notes: list[str] = []
    n_rows = len(df)
    if not (0.05 <= test_size <= 0.50):
        raise ValueError(f"test_size must be in [0.05, 0.50]; got {test_size!r}")

    if strategy == "group":
        if not group_col or group_col not in df.columns:
            raise ValueError(f"strategy='group' requires a valid group_col; got {group_col!r}")
        if df[group_col].isna().any():
            raise ValueError(f"Group column {group_col!r} contains null values; clean before group splitting.")
        if df[group_col].nunique() < 2:
            raise ValueError("At least 2 distinct groups are required for group splitting.")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_idx, te_idx = next(splitter.split(df, y, groups=df[group_col]))
        return np.asarray(tr_idx, dtype=int), np.asarray(te_idx, dtype=int), notes

    if strategy == "time":
        if not time_col or time_col not in df.columns:
            raise ValueError(f"strategy='time' requires a valid time_col; got {time_col!r}")
        if df[time_col].isna().any():
            raise ValueError(f"Time column {time_col!r} contains null values; clean before time splitting.")
        split_at = int(round(n_rows * (1.0 - test_size)))
        split_at = max(2, min(n_rows - 2, split_at))
        tr_idx = np.arange(0, split_at, dtype=int)
        te_idx = np.arange(split_at, n_rows, dtype=int)
        return tr_idx, te_idx, notes

    idx = np.arange(n_rows, dtype=int)
    if strategy == "stratified" and problem_type == "Classification":
        counts = y.value_counts()
        if int(counts.min()) >= 2:
            try:
                tr_idx, te_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
                return np.asarray(tr_idx, dtype=int), np.asarray(te_idx, dtype=int), notes
            except ValueError as exc:
                notes.append(f"Stratified holdout fallback to random split: {exc}")
        else:
            notes.append("Stratified holdout skipped because a class had fewer than 2 samples.")

    tr_idx, te_idx = train_test_split(idx, test_size=test_size, random_state=seed, shuffle=True)
    return np.asarray(tr_idx, dtype=int), np.asarray(te_idx, dtype=int), notes


@dataclass(frozen=True)
class EvaluationReport:
    """Typed cross-fitted evaluation, calibration, and slice verdict returned by :func:`caliper.evaluate`.

    Attributes:
        results: Tuple of ``holdout_performance``, ``baseline_lift``, ``calibration``,
            and ``worst_slice`` :class:`~caliper.results.CheckResult` objects.
        problem_type: Resolved task (``"Classification"`` or ``"Regression"``).
        model: Canonical display label of the evaluated estimator.
        strategy: Outer holdout/CV split strategy used.
        primary_metric: Metric name evaluated for gating.
        metric_source: Origin of ``primary_metric`` (``"policy"`` or ``"default"``).
        splits: Partition row/group counts and validation fold completion summary.
        metrics: Holdout and out-of-fold evaluation metrics.
        baseline: Dummy baseline comparison scores and lift.
        threshold: Binary threshold frozen strictly on OOF probabilities (or ``None``).
        calibration: Cross-fitted calibration summary (``uniform_ece``, ``adaptive_ece``, Brier, log loss).
        slices: Bounded worst-slice gap diagnostics and bootstrap confidence intervals.
        notes: Diagnostic warnings (such as excluded initial ``TimeSeriesSplit`` windows).
        inputs: Canonical input metadata.
        policy_info: Active policy path and SHA-256 digest.
        decision: Aggregate verdict (``"APPROVED"``, ``"REJECTED"``, or ``"INCONCLUSIVE"``).
        passed: ``True`` iff exit code is ``0``.
        exit_code: CLI exit code (``0``, ``1``, or ``3``).
        generated_at: Optional UTC timestamp.
    """

    results: tuple[CheckResult, ...]
    problem_type: str
    model: str
    strategy: str
    primary_metric: str
    metric_source: str
    splits: dict[str, Any]
    metrics: dict[str, Any]
    baseline: dict[str, Any]
    threshold: dict[str, Any] | None
    calibration: dict[str, Any]
    slices: dict[str, Any]
    notes: tuple[str, ...] = ()
    inputs: dict[str, Any] = field(default_factory=dict)
    policy_info: dict[str, str | None] = field(default_factory=lambda: {"path": None, "sha256": None})
    decision: str = "APPROVED"
    passed: bool = True
    exit_code: int = 0
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        """Serialize evaluation report into Caliper's canonical JSON envelope."""
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "evaluate",
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "inputs": dict(self.inputs),
            "policy": dict(self.policy_info),
            "environment": environment_metadata(),
            "problem_type": self.problem_type,
            "model": self.model,
            "strategy": self.strategy,
            "metric": self.primary_metric,
            "metric_source": self.metric_source,
            "splits": dict(self.splits),
            "metrics": dict(self.metrics),
            "baseline": dict(self.baseline),
            "threshold": dict(self.threshold) if self.threshold is not None else None,
            "calibration": dict(self.calibration),
            "slices": dict(self.slices),
            "notes": list(self.notes),
            "checks": [r.to_dict() for r in self.results],
        }
        if include_timestamp:
            payload["generated_at"] = self.generated_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def evaluate(
    data: pd.DataFrame | Path | str,
    *,
    target_col: str,
    strategy: str = "stratified",
    group_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] | None = None,
    slice_cols: Sequence[str] | None = None,
    model: str | BaseEstimator | Callable[[int], BaseEstimator] | Callable[[], BaseEstimator] = "default",
    problem_type: str = "auto",
    test_size: float = 0.25,
    n_splits: int = 5,
    seed: int = 42,
    policy: EvaluationPolicy | Path | str | None = None,
    include_timestamp: bool = True,
) -> EvaluationReport:
    """Run leak-free outer holdout evaluation, cross-fitted calibration, OOF thresholding, and slice audits.

    Preprocessing runs strictly inside scikit-learn ``Pipeline`` objects fitted per split.
    Probability calibration and binary decision thresholds are fitted on training out-of-fold
    predictions without reading the holdout test split.

    Args:
        data: Full dataset ``DataFrame`` or file path loaded via :func:`caliper.io.read_tabular`.
        target_col: Name of the target column.
        strategy: Outer holdout and CV partitioner (``"stratified"``, ``"iid"``, ``"group"``, or ``"time"``).
        group_col: Entity column required when ``strategy="group"``.
        time_col: Chronological timestamp column required when ``strategy="time"``.
        id_col: Row identifier excluded from modeling features.
        feature_cols: Optional explicit list of feature column names.
        exclude_cols: Post-outcome or unwanted columns dropped from features.
        slice_cols: Cohort columns prioritized during depth <= 2 worst-slice inspection.
        model: Built-in model name, scikit-learn estimator instance, or factory callable.
        problem_type: ``"auto"``, ``"classification"``, or ``"regression"``.
        test_size: Outer holdout fraction in ``[0.05, 0.50]``.
        n_splits: Number of cross-validation folds (``>= 2``).
        seed: Deterministic random seed.
        policy: :class:`~caliper.policy.EvaluationPolicy` or TOML policy path.
        include_timestamp: Include UTC ``generated_at`` timestamp in outputs.

    Returns:
        Frozen :class:`EvaluationReport` with holdout scores, calibration, and slice gates.

    Raises:
        ValueError: If strategy, folds, seed, target column, or split requirements are invalid.
    """
    norm_strategy = strategy.strip().lower()
    if norm_strategy not in _ALLOWED_STRATEGIES:
        allowed = ", ".join(sorted(_ALLOWED_STRATEGIES))
        raise ValueError(f"Unsupported split strategy {strategy!r}. Choose from: {allowed}")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError(f"n_splits must be an integer >= 2; got {n_splits!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer; got {seed!r}")

    policy_path: Path | None = None
    forbidden_from_policy: tuple[str, ...] = ()
    if isinstance(policy, EvaluationPolicy):
        eval_policy = policy
    else:
        policy_path = Path(policy) if isinstance(policy, (str, Path)) else None
        eval_policy = load_evaluation_policy(policy_path)
        if policy_path is not None:
            forbidden_from_policy = load_policy(policy_path).forbidden_columns

    raw_df, data_path = _load_frame(data)
    if target_col not in raw_df.columns:
        raise ValueError(f"Target column {target_col!r} not found in dataset.")

    clean_df = raw_df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    if len(clean_df) < 10:
        raise ValueError("At least 10 non-null target rows are required for evaluation.")

    if norm_strategy == "time":
        if not time_col or time_col not in clean_df.columns:
            raise ValueError(f"strategy='time' requires a valid time_col; got {time_col!r}")
        if pd.api.types.is_bool_dtype(clean_df[time_col]):
            raise ValueError(f"Time column {time_col!r} cannot be boolean.")
        clean_df = clean_df.sort_values(by=time_col, kind="mergesort").reset_index(drop=True)

    resolved_problem = normalize_problem_type(clean_df, target_col, problem_type)
    y = prepare_target_series(clean_df, target_col, resolved_problem)

    merged_forbidden = tuple(dict.fromkeys([*forbidden_from_policy, *(exclude_cols or ())]))
    resolved_features = _resolve_features(
        clean_df,
        target_col=target_col,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        feature_cols=feature_cols,
        forbidden_columns=merged_forbidden,
    )

    X_raw = datetime_to_epoch(clean_df[resolved_features])
    bad_cols = non_finite_columns(X_raw, resolved_features)
    if bad_cols:
        raise ValueError(f"Feature column(s) contain non-finite (+/-inf) values: {', '.join(bad_cols)}")

    numeric_features = [c for c in resolved_features if pd.api.types.is_numeric_dtype(X_raw[c])]
    categorical_features = [c for c in resolved_features if c not in numeric_features]

    tr_idx, te_idx, split_notes = _split_train_holdout(
        clean_df,
        y,
        strategy=norm_strategy,
        group_col=group_col,
        time_col=time_col,
        test_size=test_size,
        seed=seed,
        problem_type=resolved_problem,
    )

    X_train = X_raw.iloc[tr_idx].reset_index(drop=True)
    X_test = X_raw.iloc[te_idx].reset_index(drop=True)
    y_train = y.iloc[tr_idx].reset_index(drop=True)
    y_test = y.iloc[te_idx].reset_index(drop=True)
    groups_train = clean_df[group_col].iloc[tr_idx].to_numpy() if group_col and group_col in clean_df.columns else None
    groups_test = clean_df[group_col].iloc[te_idx].to_numpy() if group_col and group_col in clean_df.columns else None

    estimator_factory, model_label = build_estimator_factory(
        model,
        problem_type=resolved_problem,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        seed=seed,
    )

    resolved_slice_cols = list(dict.fromkeys([*(slice_cols or ()), *eval_policy.slice_cols]))
    if resolved_problem == "Classification":
        outcome = evaluate_classification_task(
            estimator_factory,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            strategy=norm_strategy,
            groups_train=groups_train,
            n_splits=n_splits,
            seed=seed,
            policy=eval_policy,
            slice_cols=resolved_slice_cols,
            groups_test=groups_test,
        )
    else:
        outcome = evaluate_regression_task(
            estimator_factory,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            strategy=norm_strategy,
            groups_train=groups_train,
            n_splits=n_splits,
            seed=seed,
            policy=eval_policy,
            slice_cols=resolved_slice_cols,
            groups_test=groups_test,
        )

    checks: tuple[CheckResult, ...] = tuple(outcome["checks"])
    exit_code = compute_exit_code(checks)
    decision = compute_decision(checks, exit_code=exit_code)
    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )

    splits_meta: dict[str, Any] = {
        "strategy": norm_strategy,
        "test_size": test_size,
        "seed": seed,
        "n_splits": n_splits,
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
        "feature_count": int(len(resolved_features)),
        "group_col": group_col,
        "time_col": time_col,
    }

    return EvaluationReport(
        results=checks,
        problem_type=resolved_problem,
        model=model_label,
        strategy=norm_strategy,
        primary_metric=str(outcome["primary_metric"]),
        metric_source=str(outcome["metric_source"]),
        splits=splits_meta,
        metrics=outcome["metrics"],
        baseline=outcome["baseline"],
        threshold=outcome["threshold"],
        calibration=outcome["calibration"],
        slices=outcome["slices"],
        notes=(*split_notes, *outcome["notes"]),
        inputs={"data": input_metadata(clean_df, path=data_path)},
        policy_info=policy_metadata(policy_path),
        decision=decision,
        passed=exit_code == 0,
        exit_code=exit_code,
        generated_at=gen_ts,
    )
