"""Optimism-gap comparison between naive random splits and safe group/time splits."""

from __future__ import annotations

import datetime
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split

from caliper.evaluation.estimators import (
    build_estimator_factory,
    datetime_to_epoch,
    non_finite_columns,
    normalize_problem_type,
    prepare_target_series,
)
from caliper.evaluation.runner import _load_frame, _resolve_features
from caliper.evaluation.thresholds import resolve_positive_class
from caliper.fingerprint import (
    environment_metadata,
    input_metadata,
    policy_metadata,
    tool_metadata,
)
from caliper.policy import EvaluationPolicy, load_evaluation_policy, load_policy
from caliper.results import CheckResult, CheckStatus

_LOWER_IS_BETTER_METRICS = frozenset({"rmse", "mae"})
_ALLOWED_COMPARE_METRICS = frozenset({"roc_auc", "f1_macro", "f1", "accuracy", "r2", "rmse", "mae"})


def _score_split(
    estimator_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    *,
    metric: str,
    problem_type: str,
    positive_class: Any | None,
) -> float | None:
    X_tr = X.iloc[tr_idx]
    y_tr = y.iloc[tr_idx]
    X_te = X.iloc[te_idx]
    y_te = y.iloc[te_idx]

    if problem_type == "Classification" and (y_tr.nunique() < 2 or y_te.nunique() < 2) and metric == "roc_auc":
        return None

    pipe = estimator_factory()
    pipe.fit(X_tr, y_tr)
    y_pred = np.asarray(pipe.predict(X_te))
    y_te_arr = y_te.to_numpy()

    if metric == "accuracy":
        return float(accuracy_score(y_te_arr, y_pred))
    if metric == "f1_macro":
        return float(f1_score(y_te_arr, y_pred, average="macro", zero_division=0))
    if metric == "f1":
        if positive_class is not None:
            return float(f1_score(y_te_arr == positive_class, y_pred == positive_class, zero_division=0))
        return float(f1_score(y_te_arr, y_pred, average="macro", zero_division=0))
    if metric == "roc_auc":
        if not hasattr(pipe, "predict_proba"):
            return None
        proba = np.asarray(pipe.predict_proba(X_te), dtype=float)
        model_classes = list(pipe.classes_) if hasattr(pipe, "classes_") else sorted(y_tr.unique().tolist())
        if len(model_classes) != 2 or positive_class is None or positive_class not in model_classes:
            return None
        pos_idx = model_classes.index(positive_class)
        return float(roc_auc_score((y_te_arr == positive_class).astype(int), proba[:, pos_idx]))
    if metric == "r2":
        return float(r2_score(y_te_arr, y_pred)) if len(y_te_arr) >= 2 else None
    if metric == "rmse":
        return float(math.sqrt(max(float(mean_squared_error(y_te_arr, y_pred)), 0.0)))
    if metric == "mae":
        return float(mean_absolute_error(y_te_arr, y_pred))
    raise ValueError(f"Unsupported compare-splits metric: {metric!r}")


def _paired_ci(
    values: np.ndarray,
    *,
    window_overlap_fraction: float = 0.0,
) -> tuple[float, float, str, float]:
    """Compute a 95% paired CI, widening via overlap-aware HAC variance when time windows overlap."""
    n = len(values)
    mean = float(np.mean(values))
    is_overlapped = window_overlap_fraction > 0.0
    ci_method = "overlap_hac_t" if is_overlapped else "student_t"
    if n < 2:
        return mean, mean, ci_method, float(n)
    std = float(np.std(values, ddof=1))
    if std <= 0.0:
        return mean, mean, ci_method, float(n)

    if not is_overlapped:
        margin = float(student_t.ppf(0.975, df=n - 1) * (std / math.sqrt(n)))
        return mean - margin, mean + margin, ci_method, float(n)

    centered = values - mean
    gamma_0 = float(np.dot(centered, centered) / n)
    max_lag = min(n - 2, max(1, math.ceil(1.0 / max(1.0 - window_overlap_fraction, 0.05)) - 1))
    vif_emp = 1.0
    if gamma_0 > 0.0 and max_lag >= 1:
        for lag in range(1, max_lag + 1):
            gamma_lag = float(np.dot(centered[lag:], centered[:-lag]) / n)
            weight = 1.0 - (lag / (max_lag + 1.0))
            acf_pos = max(0.0, gamma_lag / gamma_0)
            vif_emp += 2.0 * weight * acf_pos

    # Account for shared observations across consecutive sliding test windows even on short series.
    overlap_floor = 1.0 / max(1.0 - 0.5 * min(max(window_overlap_fraction, 0.0), 0.99), 0.25)
    vif = max(vif_emp, overlap_floor)
    n_eff = max(2.0, float(n) / vif)
    df_eff = max(1.0, n_eff - 1.0)
    margin = float(student_t.ppf(0.975, df=df_eff) * (std / math.sqrt(n_eff)))
    return mean - margin, mean + margin, ci_method, round(n_eff, 4)


@dataclass(frozen=True)
class CompareSplitsReport:
    """Typed paired optimism-gap verdict returned by :func:`caliper.compare_splits`.

    Attributes:
        results: Tuple containing the ``optimism_gap`` :class:`~caliper.results.CheckResult`.
        problem_type: Resolved task (``"Classification"`` or ``"Regression"``).
        model: Canonical estimator name compared across split modes.
        safe_strategy: Safe validation scheme paired against naive random splitting (``"group"`` or ``"time"``).
        metric: Metric compared across paired repeats.
        metric_source: Origin of ``metric`` (``"policy"``, ``"cli"``, or ``"default"``).
        n_repeats_requested: Number of paired repeats requested.
        n_repeats_completed: Number of paired repeats yielding finite two-class/regression scores.
        naive_mean: Mean score under naive row-level random splits on identical candidate pools.
        safe_mean: Mean score under deployment-matched group or chronological splits.
        optimism_gap_mean: Mean paired difference (``naive - safe`` for maximization metrics).
        optimism_gap_std: Sample standard deviation of paired repeat differences.
        ci_low: Lower bound of the 95% confidence interval on the optimism gap.
        ci_high: Upper bound of the 95% confidence interval on the optimism gap.
        summary: Human-readable interpretation of the measured gap and interval.
        repeats: Per-repeat raw score details.
        ci_method: Interval estimator (``"student_t"`` for grouped, ``"overlap_hac_t"`` for rolling time windows).
        window_overlap_fraction: Mean overlap across rolling chronological evaluation windows.
        effective_sample_size: HAC-adjusted effective repeat count for overlapping temporal windows.
        decision: Aggregate verdict (``"APPROVED"``, ``"REJECTED"``, or ``"INCONCLUSIVE"``).
        passed: ``True`` iff at least 2 paired repeats completed cleanly without failing.
        exit_code: Standardized CLI exit code (``0``, ``1``, or ``3``).
    """

    results: tuple[CheckResult, ...]
    problem_type: str
    model: str
    safe_strategy: str
    metric: str
    metric_source: str
    n_repeats_requested: int
    n_repeats_completed: int
    naive_mean: float | None
    safe_mean: float | None
    optimism_gap_mean: float | None
    optimism_gap_std: float | None
    ci_low: float | None
    ci_high: float | None
    summary: str
    repeats: list[dict[str, Any]]
    ci_method: str = "student_t"
    window_overlap_fraction: float = 0.0
    effective_sample_size: float | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    policy_info: dict[str, str | None] = field(default_factory=lambda: {"path": None, "sha256": None})
    decision: str = "APPROVED"
    passed: bool = True
    exit_code: int = 0
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        """Serialize compare-splits report into Caliper's canonical JSON envelope."""
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "compare-splits",
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "inputs": dict(self.inputs),
            "policy": dict(self.policy_info),
            "environment": environment_metadata(),
            "problem_type": self.problem_type,
            "model": self.model,
            "safe_strategy": self.safe_strategy,
            "metric": self.metric,
            "metric_source": self.metric_source,
            "n_repeats_requested": self.n_repeats_requested,
            "n_repeats_completed": self.n_repeats_completed,
            "naive": {"mean": self.naive_mean},
            "safe": {"strategy": self.safe_strategy, "mean": self.safe_mean},
            "optimism_gap": {
                "mean": self.optimism_gap_mean,
                "std": self.optimism_gap_std,
                "ci_95": [self.ci_low, self.ci_high],
                "ci_method": self.ci_method,
                "window_overlap_fraction": round(self.window_overlap_fraction, 6),
                "effective_sample_size": self.effective_sample_size,
                "excludes_zero": (
                    self.ci_low is not None and self.ci_high is not None and (self.ci_low > 0.0 or self.ci_high < 0.0)
                ),
            },
            "summary": self.summary,
            "repeats": list(self.repeats),
            "checks": [r.to_dict() for r in self.results],
        }
        if include_timestamp:
            payload["generated_at"] = self.generated_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def _resolve_compare_splits_strategy(
    strategy: str,
    group_col: str | None,
    time_col: str | None,
) -> str:
    norm_strategy = strategy.strip().lower()
    if norm_strategy == "auto":
        if group_col:
            return "group"
        if time_col:
            return "time"
        raise ValueError("compare-splits requires either group_col or time_col.")
    if norm_strategy not in {"group", "time"}:
        raise ValueError(f"compare-splits strategy must be 'auto', 'group', or 'time'; got {strategy!r}")
    return norm_strategy


def _load_compare_policy(
    policy: EvaluationPolicy | Path | str | None,
) -> tuple[EvaluationPolicy, Path | None, tuple[str, ...]]:
    if isinstance(policy, EvaluationPolicy):
        return policy, None, ()
    policy_path = Path(policy) if isinstance(policy, (str, Path)) else None
    eval_policy = load_evaluation_policy(policy_path)
    forbidden = load_policy(policy_path).forbidden_columns if policy_path is not None else ()
    return eval_policy, policy_path, forbidden


def _prepare_compare_dataset(
    data: pd.DataFrame | Path | str,
    *,
    target_col: str,
    group_col: str | None,
    time_col: str | None,
    id_col: str | None,
    feature_cols: Sequence[str] | None,
    exclude_cols: Sequence[str] | None,
    forbidden_from_policy: tuple[str, ...],
    norm_strategy: str,
    problem_type: str,
    metric: str | None,
    eval_policy: EvaluationPolicy,
    model: str | BaseEstimator | Callable[[int], BaseEstimator] | Callable[[], BaseEstimator],
    seed: int,
) -> tuple[
    pd.DataFrame,
    Path | None,
    pd.DataFrame,
    pd.Series,
    str,
    str,
    str,
    Any | None,
    Any,
    str,
]:
    raw_df, data_path = _load_frame(data)
    if target_col not in raw_df.columns:
        raise ValueError(f"Target column {target_col!r} not found in dataset.")

    clean_df = raw_df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    if len(clean_df) < 12:
        raise ValueError("At least 12 non-null target rows are required for compare-splits.")

    if norm_strategy == "group":
        if not group_col or group_col not in clean_df.columns:
            raise ValueError(f"Group column {group_col!r} not found in dataset.")
        if clean_df[group_col].isna().any():
            raise ValueError(f"Group column {group_col!r} contains null values.")
        if clean_df[group_col].nunique() < 2:
            raise ValueError("At least 2 distinct groups are required for group comparison.")
    else:
        if not time_col or time_col not in clean_df.columns:
            raise ValueError(f"Time column {time_col!r} not found in dataset.")
        if clean_df[time_col].isna().any():
            raise ValueError(f"Time column {time_col!r} contains null values.")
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

    X = datetime_to_epoch(clean_df[resolved_features])
    bad_cols = non_finite_columns(X, resolved_features)
    if bad_cols:
        raise ValueError(f"Feature column(s) contain non-finite (+/-inf) values: {', '.join(bad_cols)}")

    numeric_features = [c for c in resolved_features if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in resolved_features if c not in numeric_features]

    chosen_metric = metric or eval_policy.metric
    metric_source = "explicit" if metric is not None else ("policy" if eval_policy.metric is not None else "default")
    if chosen_metric is None:
        if resolved_problem == "Classification":
            chosen_metric = "roc_auc" if int(y.nunique()) == 2 else "f1_macro"
        else:
            chosen_metric = "r2"
    if chosen_metric not in _ALLOWED_COMPARE_METRICS:
        raise ValueError(f"Unsupported metric {chosen_metric!r} for compare-splits.")

    positive_class: Any | None = None
    if resolved_problem == "Classification" and int(y.nunique()) == 2:
        try:
            classes = sorted(y.unique().tolist())
        except TypeError:
            classes = sorted(y.unique().tolist(), key=str)
        positive_class = resolve_positive_class(classes, eval_policy.positive_class)

    estimator_factory, model_label = build_estimator_factory(
        model,
        problem_type=resolved_problem,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        seed=seed,
    )
    if chosen_metric == "roc_auc" and not hasattr(estimator_factory(), "predict_proba"):
        chosen_metric = "f1_macro"

    return (
        clean_df,
        data_path,
        X,
        y,
        resolved_problem,
        chosen_metric,
        metric_source,
        positive_class,
        estimator_factory,
        model_label,
    )


def _run_paired_split_repeats(
    clean_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    norm_strategy: str,
    group_col: str | None,
    resolved_problem: str,
    chosen_metric: str,
    positive_class: Any | None,
    estimator_factory: Any,
    test_size: float,
    n_repeats: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[float], list[float], list[float], float]:
    repeats_log: list[dict[str, Any]] = []
    gaps: list[float] = []
    naive_scores: list[float] = []
    safe_scores: list[float] = []

    n_rows = len(clean_df)
    idx_all = np.arange(n_rows, dtype=int)
    test_win = max(4, min(n_rows - 6, int(round(n_rows * test_size))))
    time_ends = (
        np.linspace(max(test_win + 6, int(round(0.65 * n_rows))), n_rows, n_repeats, dtype=int)
        if norm_strategy == "time"
        else None
    )
    completed_time_windows: list[tuple[int, int]] = []

    for rep in range(n_repeats):
        rep_seed = seed + rep
        if norm_strategy == "group":
            assert group_col is not None
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rep_seed)
            safe_tr, safe_te = next(gss.split(X, y, groups=clean_df[group_col]))
            idx_pool = idx_all
        else:
            assert time_ends is not None
            end_pos = int(time_ends[rep])
            start_pos = max(4, end_pos - test_win)
            safe_tr = np.arange(0, start_pos, dtype=int)
            safe_te = np.arange(start_pos, end_pos, dtype=int)
            # Sample naive random split strictly within [0, end_pos) so sample sizes match safe splits.
            idx_pool = np.arange(0, end_pos, dtype=int)

        y_pool = y.iloc[idx_pool]
        if resolved_problem == "Classification" and int(y_pool.value_counts().min()) >= 2:
            try:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=len(safe_te), random_state=rep_seed)
                tr_rel, te_rel = next(sss.split(X.iloc[idx_pool], y_pool))
                naive_tr, naive_te = idx_pool[tr_rel], idx_pool[te_rel]
            except ValueError:
                naive_tr, naive_te = train_test_split(idx_pool, test_size=len(safe_te), random_state=rep_seed)
        else:
            naive_tr, naive_te = train_test_split(idx_pool, test_size=len(safe_te), random_state=rep_seed)

        safe_score = _score_split(
            estimator_factory,
            X,
            y,
            np.asarray(safe_tr, dtype=int),
            np.asarray(safe_te, dtype=int),
            metric=chosen_metric,
            problem_type=resolved_problem,
            positive_class=positive_class,
        )
        naive_score = _score_split(
            estimator_factory,
            X,
            y,
            np.asarray(naive_tr, dtype=int),
            np.asarray(naive_te, dtype=int),
            metric=chosen_metric,
            problem_type=resolved_problem,
            positive_class=positive_class,
        )
        if safe_score is None or naive_score is None:
            continue

        if norm_strategy == "time":
            completed_time_windows.append((int(safe_te[0]), int(safe_te[-1]) + 1))

        gap = (safe_score - naive_score) if chosen_metric in _LOWER_IS_BETTER_METRICS else (naive_score - safe_score)
        naive_scores.append(naive_score)
        safe_scores.append(safe_score)
        gaps.append(gap)
        repeats_log.append(
            {
                "repeat": rep,
                "seed": rep_seed,
                "naive_score": round(naive_score, 6),
                "safe_score": round(safe_score, 6),
                "gap": round(gap, 6),
                "naive_train_rows": int(len(naive_tr)),
                "naive_test_rows": int(len(naive_te)),
                "safe_train_rows": int(len(safe_tr)),
                "safe_test_rows": int(len(safe_te)),
            }
        )

    window_overlap_fraction = 0.0
    if norm_strategy == "time" and len(completed_time_windows) >= 2:
        overlaps = [
            max(0, min(pe, ce) - max(ps, cs)) / max(min(pe - ps, ce - cs), 1)
            for (ps, pe), (cs, ce) in zip(completed_time_windows[:-1], completed_time_windows[1:])
        ]
        window_overlap_fraction = float(np.mean(overlaps)) if overlaps else 0.0

    return repeats_log, gaps, naive_scores, safe_scores, window_overlap_fraction


def _build_inconclusive_compare_report(
    *,
    clean_df: pd.DataFrame,
    data_path: Path | None,
    policy_path: Path | None,
    resolved_problem: str,
    model_label: str,
    norm_strategy: str,
    chosen_metric: str,
    metric_source: str,
    n_repeats: int,
    gaps: list[float],
    naive_scores: list[float],
    safe_scores: list[float],
    repeats_log: list[dict[str, Any]],
    window_overlap_fraction: float,
    gen_ts: str | None,
) -> CompareSplitsReport:
    from caliper.policy import load_release_policy

    inconclusive_exit = load_release_policy(policy_path).inconclusive_exit_code if policy_path is not None else 1
    reason = f"Only {len(gaps)} valid paired repeat(s) completed out of {n_repeats}."
    chk = CheckResult(
        check_id="optimism_gap",
        status=CheckStatus.SKIPPED,
        message=f"compare-splits skipped: {reason}",
        check_version="1",
        sufficient_evidence=False,
        evidence={"completed_repeats": len(gaps), "requested_repeats": n_repeats},
    )
    return CompareSplitsReport(
        results=(chk,),
        problem_type=resolved_problem,
        model=model_label,
        safe_strategy=norm_strategy,
        metric=chosen_metric,
        metric_source=metric_source,
        n_repeats_requested=n_repeats,
        n_repeats_completed=len(gaps),
        naive_mean=round(float(np.mean(naive_scores)), 6) if naive_scores else None,
        safe_mean=round(float(np.mean(safe_scores)), 6) if safe_scores else None,
        optimism_gap_mean=None,
        optimism_gap_std=None,
        ci_low=None,
        ci_high=None,
        summary=f"Insufficient paired repeats ({len(gaps)}/{n_repeats}) to estimate optimism gap.",
        repeats=repeats_log,
        ci_method="overlap_hac_t" if window_overlap_fraction > 0.0 else "student_t",
        window_overlap_fraction=window_overlap_fraction,
        effective_sample_size=float(len(gaps)),
        inputs={"data": input_metadata(clean_df, path=data_path)},
        policy_info=policy_metadata(policy_path),
        decision="INCONCLUSIVE",
        passed=False,
        exit_code=inconclusive_exit,
        generated_at=gen_ts,
    )


def compare_splits(
    data: pd.DataFrame | Path | str,
    *,
    target_col: str,
    group_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] | None = None,
    strategy: str = "auto",
    model: str | BaseEstimator | Callable[[int], BaseEstimator] | Callable[[], BaseEstimator] = "random_forest",
    problem_type: str = "auto",
    metric: str | None = None,
    test_size: float = 0.25,
    n_repeats: int = 10,
    seed: int = 42,
    policy: EvaluationPolicy | Path | str | None = None,
    include_timestamp: bool = True,
) -> CompareSplitsReport:
    """Measure paired evaluation optimism between naive random splits and group or time splits.

    For ``strategy="time"``, naive splits sample from the identical ``[0, end_pos)`` chronological
    prefix pool per window to prevent training-size confounding, and compute a Bartlett
    overlap-adjusted HAC Student-t confidence interval (``overlap_hac_t``). Fewer than 2
    completed repeats fail closed as ``INCONCLUSIVE`` (exit code ``1``).

    Args:
        data: Full dataset ``DataFrame`` or file path.
        target_col: Name of the target column.
        group_col: Entity column used when comparing against grouped splits.
        time_col: Timestamp column used when comparing against chronological splits.
        id_col: Row identifier excluded from modeling features.
        feature_cols: Explicit modeling feature columns.
        exclude_cols: Columns dropped from modeling features.
        strategy: ``"auto"``, ``"group"``, or ``"time"``.
        model: Built-in estimator name, scikit-learn estimator, or callable factory.
        problem_type: ``"auto"``, ``"classification"``, or ``"regression"``.
        metric: Optional explicit comparison metric name.
        test_size: Test fraction per repeat in ``[0.05, 0.50]``.
        n_repeats: Requested number of paired repeats (``>= 2``).
        seed: Deterministic base random seed.
        policy: :class:`~caliper.policy.EvaluationPolicy` instance or TOML policy path.
        include_timestamp: Include UTC ``generated_at`` timestamp.

    Returns:
        Frozen :class:`CompareSplitsReport` summarizing paired optimism gap and 95% CI.

    Raises:
        ValueError: If ``n_repeats < 2``, ``test_size`` is out of bounds, or required columns are missing.
    """
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 2:
        raise ValueError(f"n_repeats must be an integer >= 2; got {n_repeats!r}")
    if not (0.05 <= test_size <= 0.50):
        raise ValueError(f"test_size must be in [0.05, 0.50]; got {test_size!r}")

    norm_strategy = _resolve_compare_splits_strategy(strategy, group_col, time_col)
    eval_policy, policy_path, forbidden_from_policy = _load_compare_policy(policy)

    (
        clean_df,
        data_path,
        X,
        y,
        resolved_problem,
        chosen_metric,
        metric_source,
        positive_class,
        estimator_factory,
        model_label,
    ) = _prepare_compare_dataset(
        data,
        target_col=target_col,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        feature_cols=feature_cols,
        exclude_cols=exclude_cols,
        forbidden_from_policy=forbidden_from_policy,
        norm_strategy=norm_strategy,
        problem_type=problem_type,
        metric=metric,
        eval_policy=eval_policy,
        model=model,
        seed=seed,
    )

    repeats_log, gaps, naive_scores, safe_scores, window_overlap_fraction = _run_paired_split_repeats(
        clean_df,
        X,
        y,
        norm_strategy=norm_strategy,
        group_col=group_col,
        resolved_problem=resolved_problem,
        chosen_metric=chosen_metric,
        positive_class=positive_class,
        estimator_factory=estimator_factory,
        test_size=test_size,
        n_repeats=n_repeats,
        seed=seed,
    )

    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )

    if len(gaps) < 2:
        return _build_inconclusive_compare_report(
            clean_df=clean_df,
            data_path=data_path,
            policy_path=policy_path,
            resolved_problem=resolved_problem,
            model_label=model_label,
            norm_strategy=norm_strategy,
            chosen_metric=chosen_metric,
            metric_source=metric_source,
            n_repeats=n_repeats,
            gaps=gaps,
            naive_scores=naive_scores,
            safe_scores=safe_scores,
            repeats_log=repeats_log,
            window_overlap_fraction=window_overlap_fraction,
            gen_ts=gen_ts,
        )

    gap_arr = np.asarray(gaps, dtype=float)
    gap_mean = float(np.mean(gap_arr))
    gap_std = float(np.std(gap_arr, ddof=1))
    naive_mean = float(np.mean(naive_scores))
    safe_mean = float(np.mean(safe_scores))
    ci_low, ci_high, ci_method, n_eff = _paired_ci(
        gap_arr,
        window_overlap_fraction=window_overlap_fraction,
    )

    ci_label = "95% overlap-adjusted CI" if ci_method == "overlap_hac_t" else "95% CI"
    summary = (
        f"Naive random split overstates {chosen_metric} by {gap_mean:.4f} "
        f"({ci_label} {ci_low:.4f} to {ci_high:.4f}): "
        f"naive={naive_mean:.4f}, {norm_strategy}={safe_mean:.4f}."
    )
    chk = CheckResult(
        check_id="optimism_gap",
        status=CheckStatus.PASS,
        message=summary,
        metric=round(gap_mean, 6),
        check_version="1",
        sufficient_evidence=True,
        evidence={
            "metric": chosen_metric,
            "safe_strategy": norm_strategy,
            "repeats_completed": len(gaps),
            "ci_method": ci_method,
            "window_overlap_fraction": round(window_overlap_fraction, 6),
            "effective_sample_size": n_eff,
            "seed": seed,
        },
        details={
            "naive_mean": round(naive_mean, 6),
            "safe_mean": round(safe_mean, 6),
            "optimism_gap_mean": round(gap_mean, 6),
            "optimism_gap_std": round(gap_std, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "ci_method": ci_method,
            "window_overlap_fraction": round(window_overlap_fraction, 6),
            "effective_sample_size": n_eff,
        },
    )

    return CompareSplitsReport(
        results=(chk,),
        problem_type=resolved_problem,
        model=model_label,
        safe_strategy=norm_strategy,
        metric=chosen_metric,
        metric_source=metric_source,
        n_repeats_requested=n_repeats,
        n_repeats_completed=len(gaps),
        naive_mean=round(naive_mean, 6),
        safe_mean=round(safe_mean, 6),
        optimism_gap_mean=round(gap_mean, 6),
        optimism_gap_std=round(gap_std, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        summary=summary,
        repeats=repeats_log,
        ci_method=ci_method,
        window_overlap_fraction=window_overlap_fraction,
        effective_sample_size=n_eff,
        inputs={"data": input_metadata(clean_df, path=data_path)},
        policy_info=policy_metadata(policy_path),
        decision="APPROVED",
        passed=True,
        exit_code=0,
        generated_at=gen_ts,
    )
