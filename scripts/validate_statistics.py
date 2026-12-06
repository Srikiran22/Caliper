#!/usr/bin/env python3
"""Controlled Monte Carlo statistical validation harness for Caliper estimators and gates.

Measures empirical CI coverage, false-positive rates (with 95% Wilson CIs), CI widths,
finite-sample bias, and statistical power across:
  1. Temporal optimism & overlapping-window Bartlett HAC CIs (`compare_splits`)
  2. Worst-slice selection, class imbalance & group-clustered vs row bootstrap (`evaluate_slices`)
  3. Uniform vs quantile calibration ECE bias, sparse bins & null false-fail rate (`compute_calibration_metrics`)
  4. Multi-column KS+BH-FDR, TVD, unseen-category & missingness drift FPR/power (`run_drift`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from caliper.drift import run_drift  # noqa: E402
from caliper.evaluation import compare_splits, compute_calibration_metrics, evaluate_slices  # noqa: E402
from caliper.policy import DriftPolicy, EvaluationPolicy  # noqa: E402

_WILSON_Z = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = _WILSON_Z) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) using the 95% Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _math_sqrt(x: float) -> float:
    return float(np.sqrt(max(0.0, x)))


def _make_temporal_dgp(
    n_rows: int,
    rho: float,
    seed: int,
    *,
    temporal_drift: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_rows, freq="D", tz="UTC")
    latent = np.zeros(n_rows, dtype=float)
    eps = rng.normal(0.0, 1.0, size=n_rows)
    scale = _math_sqrt(1.0 - rho * rho)
    for t in range(n_rows):
        latent[t] = (rho * latent[t - 1] + scale * eps[t]) if t > 0 else eps[0]
    if temporal_drift:
        # Unobserved regime trend + autocorrelated factor causes temporal split degradation
        t_norm = np.linspace(-1.5, 1.5, n_rows)
        x1 = 0.6 * t_norm + 0.5 * latent + rng.normal(0.0, 0.6, size=n_rows)
        x2 = rng.normal(0.0, 1.0, size=n_rows)
        signal = (1.1 * t_norm * x1) + (0.9 * latent) + (0.6 * x2)
    else:
        x1 = 0.7 * latent + rng.normal(0.0, 0.7, size=n_rows)
        x2 = rng.normal(0.0, 1.0, size=n_rows)
        signal = (0.9 * latent + 0.6 * x2) if rho > 0 else (0.7 * x1 + 0.6 * x2)
    prob = 1.0 / (1.0 + np.exp(-signal))
    y = (rng.uniform(0.0, 1.0, size=n_rows) < prob).astype(int)
    return pd.DataFrame({"ts": dates, "x1": x1, "x2": x2, "y": y})


def _temporal_worker(task: tuple[int, float, int, bool, int]) -> tuple[float, float, float, float, float | None] | None:
    n_rows, rho, n_repeats, temporal_drift, seed_idx = task
    df = _make_temporal_dgp(n_rows, rho, seed=10_000 + seed_idx, temporal_drift=temporal_drift)
    rep = compare_splits(
        df,
        target_col="y",
        time_col="ts",
        strategy="time",
        model="logistic_regression",
        metric="roc_auc",
        n_repeats=n_repeats,
        seed=42 + seed_idx,
        policy=EvaluationPolicy(metric="roc_auc"),
        include_timestamp=False,
    )
    if rep.optimism_gap_mean is None or rep.ci_low is None or rep.ci_high is None:
        return None
    return (
        float(rep.optimism_gap_mean),
        float(rep.ci_low),
        float(rep.ci_high),
        float(rep.window_overlap_fraction),
        float(rep.effective_sample_size) if rep.effective_sample_size is not None else None,
    )


def _map_tasks(fn: Any, tasks: list[Any], workers: int, pool: ProcessPoolExecutor | None = None) -> list[Any]:
    if workers <= 1 or len(tasks) < 20:
        return [fn(t) for t in tasks]
    chunksize = max(4, len(tasks) // (workers * 4))
    if pool is not None:
        return list(pool.map(fn, tasks, chunksize=chunksize))
    with ProcessPoolExecutor(max_workers=workers) as owned_pool:
        return list(owned_pool.map(fn, tasks, chunksize=chunksize))


def simulate_temporal_hac(
    trials: int = 30,
    *,
    workers: int = 1,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Measure overlap_hac_t 95% CI coverage, false rejection and power across time-series regimes."""
    configs: list[tuple[str, int, float, int, bool, str]] = [
        ("iid_null_n180_r8", 180, 0.0, 8, False, "zero_null"),
        ("ar1_rho0.8_n240_r8", 240, 0.8, 8, False, "ensemble"),
        ("short_n120_r4_rho0.6", 120, 0.6, 4, False, "ensemble"),
        ("ar1_rho0.9_drift_n360_r10", 360, 0.9, 10, True, "ensemble"),
    ]
    out: list[dict[str, Any]] = []
    for name, n_rows, rho, n_repeats, drift_flag, ref_mode in configs:
        tasks = [(n_rows, rho, n_repeats, drift_flag, s) for s in range(trials)]
        raw = _map_tasks(_temporal_worker, tasks, workers, pool=pool)
        valid = [r for r in raw if r is not None]
        completed = len(valid)
        gaps = [r[0] for r in valid]
        lows = [r[1] for r in valid]
        highs = [r[2] for r in valid]
        overlaps = [r[3] for r in valid]
        eff_ns = [r[4] for r in valid if r[4] is not None]

        true_gap = 0.0 if ref_mode == "zero_null" else (float(np.mean(gaps)) if gaps else 0.0)
        covered = sum(1 for lo, hi in zip(lows, highs) if lo <= true_gap <= hi)
        pos_rej = sum(1 for lo in lows if lo > 0.0)
        cov_rate, cov_lo, cov_hi = wilson_ci(covered, completed)
        rej_rate, rej_lo, rej_hi = wilson_ci(pos_rej, completed)
        widths = [hi - lo for lo, hi in zip(lows, highs)]
        out.append(
            {
                "scenario": name,
                "trials": trials,
                "completed": completed,
                "mean_gap": round(float(np.mean(gaps)), 4) if gaps else None,
                "reference_true_gap": round(true_gap, 4),
                "empirical_95_coverage": cov_rate,
                "coverage_wilson_ci95": [cov_lo, cov_hi],
                "positive_gap_reject_rate": rej_rate,
                "reject_wilson_ci95": [rej_lo, rej_hi],
                "mean_ci_width": round(float(np.mean(widths)), 4) if widths else None,
                "mean_window_overlap": round(float(np.mean(overlaps)), 4) if overlaps else None,
                "mean_effective_n": round(float(np.mean(eff_ns)), 2) if eff_ns else None,
            }
        )
    return out


def _slice_worker(cfg: dict[str, Any]) -> tuple[str, float, float | None, float | None]:
    kind = cfg["kind"]
    s = int(cfg["seed"])
    rng = np.random.default_rng(int(cfg["base_seed"]) + s)
    n_holdout = int(cfg["n_holdout"])
    max_gap = float(cfg["max_gap"])
    min_rows = int(cfg["min_rows"])
    max_slices = int(cfg["max_slices"])
    n_boot = int(cfg.get("n_boot", 150))
    slice_metric = cfg.get("slice_metric")
    slice_cols = tuple(cfg.get("slice_cols", ()))

    if kind in ("cluster_null", "cluster_power", "cluster_unequal"):
        n_groups = int(cfg["n_groups"])
        p_shock = float(cfg.get("p_shock", 0.25))
        n_cohorts = int(cfg.get("n_cohorts", 3))
        cohorts = [f"C{i}" for i in range(n_cohorts)]
        if "group_sizes" in cfg:
            grp_sizes = [int(sz) for sz in cfg["group_sizes"]]
            n_groups = len(grp_sizes)
            grp_ids = np.concatenate([np.full(sz, f"g_{g}") for g, sz in enumerate(grp_sizes)])
            grp_cohort_choices = rng.choice(cohorts, size=n_groups)
            grp_cohorts = np.concatenate([np.full(sz, grp_cohort_choices[g]) for g, sz in enumerate(grp_sizes)])
            grp_shock_choices = rng.choice([0, 1], size=n_groups, p=[1.0 - p_shock, p_shock])
            grp_shock = np.concatenate([np.full(sz, grp_shock_choices[g]) for g, sz in enumerate(grp_sizes)])
        else:
            rows_per_grp = int(cfg["rows_per_grp"])
            grp_ids = np.repeat([f"g_{g}" for g in range(n_groups)], rows_per_grp)
            grp_cohorts = np.repeat(rng.choice(cohorts, size=n_groups), rows_per_grp)
            grp_shock = np.repeat(rng.choice([0, 1], size=n_groups, p=[1.0 - p_shock, p_shock]), rows_per_grp)
        y_true = rng.integers(0, 2, size=len(grp_ids))
        high_err = float(cfg.get("shock_err", 0.45))
        low_err = float(cfg.get("base_err", 0.12))
        err_prob = np.where(grp_shock == 1, high_err, low_err)
        if kind == "cluster_power":
            err_prob = np.where(grp_cohorts == "C0", err_prob + 0.28, err_prob)
        corr_flip = rng.uniform(size=len(grp_ids)) < np.clip(err_prob, 0.0, 0.95)
        y_pred = np.where(corr_flip, 1 - y_true, y_true)
        X = pd.DataFrame({"cohort": grp_cohorts})
        use_groups = bool(cfg["use_groups"])
        policy = EvaluationPolicy(
            max_worst_slice_gap=max_gap,
            min_slice_rows=min_rows,
            min_slice_fraction=0.05,
            max_slices=max_slices,
            slice_cols=("cohort",),
            slice_bootstrap_samples=n_boot,
        )
        chk, summary = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=policy,
            groups=grp_ids if use_groups else None,
            seed=s,
        )
    else:
        pos_rate = float(cfg.get("pos_rate", 0.50))
        acc = float(cfg.get("accuracy", 0.80))
        cat_choices = cfg.get("cat_choices", ["c0", "c1", "c2"])
        X_dict: dict[str, Any] = {
            "cat1": rng.choice(cat_choices, size=n_holdout),
            "cat2": rng.choice(["k0", "k1"], size=n_holdout),
            "num1": rng.normal(size=n_holdout),
            "num2": rng.normal(size=n_holdout),
        }
        if cfg.get("extra_cols", False):
            X_dict["cat3"] = rng.choice(["m0", "m1", "m2"], size=n_holdout)
            X_dict["num3"] = rng.normal(size=n_holdout)
        X = pd.DataFrame(X_dict)
        if pos_rate == 0.50:
            y_true = rng.integers(0, 2, size=n_holdout)
            flip_prob = np.full(n_holdout, 1.0 - acc)
            if kind == "iid_power":
                flip_prob = np.where(X["cat1"] == "c0", 0.36, 0.10)
            elif kind == "partial_null":
                # 1 bad slice (cat1=='c0') among ~10+ screened slices
                bad_err = float(cfg.get("bad_err", 0.36))
                flip_prob = np.where(X["cat1"] == "c0", bad_err, 0.12)
            elif kind == "near_threshold":
                # True deficit ~ 0.14 vs max_gap = 0.10
                flip_prob = np.where(X["cat1"] == "c0", 0.28, 0.10)
            y_pred = np.where(rng.uniform(size=n_holdout) < flip_prob, 1 - y_true, y_true)
        else:
            y_true = (rng.uniform(size=n_holdout) < pos_rate).astype(int)
            # Constant recall=0.80 and specificity=0.92 under imbalance (no true slice effect)
            err = np.where(y_true == 1, rng.uniform(size=n_holdout) < 0.20, rng.uniform(size=n_holdout) < 0.08)
            y_pred = np.where(err, 1 - y_true, y_true)
        policy = EvaluationPolicy(
            max_worst_slice_gap=max_gap,
            min_slice_rows=min_rows,
            min_slice_fraction=0.05 if cfg.get("low_frac", False) else 0.01,
            max_slices=max_slices,
            slice_cols=slice_cols,
            slice_metric=slice_metric,
            slice_bootstrap_samples=n_boot,
        )
        chk, summary = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=policy,
            positive_class=1,
            seed=s,
        )

    worst = summary.get("worst_slice") or {}
    width = (
        float(worst["ci_high"]) - float(worst["ci_low"])
        if worst.get("ci_high") is not None and worst.get("ci_low") is not None
        else None
    )
    gap = float(chk.metric) if chk.metric is not None else float(worst.get("gap", 0.0))
    return chk.status.value, gap, width, float(summary.get("slices_evaluated", 0))


def simulate_group_and_slice_fdr(
    trials: int = 50,
    *,
    workers: int = 1,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Evaluate multi-slice selection bias, class imbalance, group bootstrap FPR, and power."""
    scenarios: list[dict[str, Any]] = [
        # 1. Clustered null varying groups and row vs group bootstrap
        {
            "scenario": "cluster_null_g18_row_boot",
            "kind": "cluster_null",
            "base_seed": 2000,
            "n_holdout": 216,
            "n_groups": 18,
            "rows_per_grp": 12,
            "p_shock": 0.25,
            "n_cohorts": 3,
            "use_groups": False,
            "max_gap": 0.05,
            "min_rows": 25,
            "max_slices": 10,
            "expect": "null",
        },
        {
            "scenario": "cluster_null_g18_group_boot",
            "kind": "cluster_null",
            "base_seed": 2000,
            "n_holdout": 216,
            "n_groups": 18,
            "rows_per_grp": 12,
            "p_shock": 0.25,
            "n_cohorts": 3,
            "use_groups": True,
            "max_gap": 0.05,
            "min_rows": 25,
            "max_slices": 10,
            "expect": "null",
        },
        {
            "scenario": "cluster_null_g8_group_boot",
            "kind": "cluster_null",
            "base_seed": 2100,
            "n_holdout": 120,
            "n_groups": 8,
            "rows_per_grp": 15,
            "p_shock": 0.25,
            "n_cohorts": 2,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 20,
            "max_slices": 5,
            "expect": "null",
        },
        {
            "scenario": "cluster_null_g40_group_boot",
            "kind": "cluster_null",
            "base_seed": 2200,
            "n_holdout": 480,
            "n_groups": 40,
            "rows_per_grp": 12,
            "p_shock": 0.25,
            "n_cohorts": 3,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 10,
            "expect": "null",
        },
        {
            "scenario": "cluster_power_g30_group_boot",
            "kind": "cluster_power",
            "base_seed": 2300,
            "n_holdout": 450,
            "n_groups": 30,
            "rows_per_grp": 15,
            "p_shock": 0.15,
            "n_cohorts": 3,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 10,
            "expect": "alt",
        },
        # 2. Multiple-slice selection bias varying K and N under IID null
        {
            "scenario": "iid_null_k1_n200_gap10",
            "kind": "iid_null",
            "base_seed": 3000,
            "n_holdout": 200,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 1,
            "slice_cols": ("cat2",),
            "expect": "null",
        },
        {
            "scenario": "iid_null_k5_n200_gap10",
            "kind": "iid_null",
            "base_seed": 3100,
            "n_holdout": 200,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 5,
            "expect": "null",
        },
        {
            "scenario": "iid_null_k20_n200_gap10",
            "kind": "iid_null",
            "base_seed": 3200,
            "n_holdout": 200,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 20,
            "expect": "null",
        },
        {
            "scenario": "iid_null_k20_n800_gap10",
            "kind": "iid_null",
            "base_seed": 3800,
            "n_holdout": 800,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 20,
            "expect": "null",
        },
        {
            "scenario": "iid_null_default_k20_n400_gap15",
            "kind": "iid_null",
            "base_seed": 3400,
            "n_holdout": 400,
            "max_gap": 0.15,
            "min_rows": 50,
            "max_slices": 20,
            "expect": "null",
        },
        # 3. Class imbalance with recall slice metric
        {
            "scenario": "imbalance_p05_recall_k8_n400",
            "kind": "iid_null",
            "base_seed": 3600,
            "n_holdout": 400,
            "pos_rate": 0.05,
            "max_gap": 0.15,
            "min_rows": 50,
            "max_slices": 8,
            "slice_metric": "recall",
            "expect": "null",
        },
        # 4. Planted subgroup power under multi-slice screening
        {
            "scenario": "iid_power_k10_n400_gap10",
            "kind": "iid_power",
            "base_seed": 3900,
            "n_holdout": 400,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 10,
            "slice_cols": ("cat1",),
            "expect": "alt",
        },
        # 5. Expanded Phase 5A.1 scenarios: G=4, G=6 unequal, high heterogeneity, heavy imbalance (G_eff<4), partial null, near-threshold
        {
            "scenario": "cluster_null_g4_group_boot",
            "kind": "cluster_null",
            "base_seed": 2400,
            "n_holdout": 120,
            "n_groups": 4,
            "rows_per_grp": 30,
            "p_shock": 0.25,
            "n_cohorts": 2,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 20,
            "max_slices": 5,
            "expect": "null",
        },
        {
            "scenario": "cluster_null_g8_unequal_high_het",
            "kind": "cluster_unequal",
            "base_seed": 2500,
            "n_holdout": 240,
            "n_groups": 8,
            "group_sizes": [60, 45, 35, 30, 25, 20, 15, 10],
            "p_shock": 0.30,
            "shock_err": 0.60,
            "base_err": 0.05,
            "n_cohorts": 2,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 20,
            "max_slices": 6,
            "expect": "null",
        },
        {
            "scenario": "cluster_heavy_imbalance_g6_geff_lt4",
            "kind": "cluster_unequal",
            "base_seed": 2600,
            "n_holdout": 240,
            "n_groups": 6,
            "group_sizes": [190, 10, 10, 10, 10, 10],
            "p_shock": 0.25,
            "n_cohorts": 2,
            "use_groups": True,
            "max_gap": 0.10,
            "min_rows": 20,
            "max_slices": 5,
            "expect": "null",
        },
        {
            "scenario": "partial_null_1bad_9null_k10_n400",
            "kind": "partial_null",
            "base_seed": 3950,
            "n_holdout": 400,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 10,
            "extra_cols": True,
            "expect": "alt",
        },
        {
            "scenario": "near_threshold_gap14_vs_10_n600",
            "kind": "near_threshold",
            "base_seed": 3980,
            "n_holdout": 600,
            "max_gap": 0.10,
            "min_rows": 30,
            "max_slices": 8,
            "slice_cols": ("cat1",),
            "expect": "alt",
        },
    ]

    results: list[dict[str, Any]] = []
    for spec in scenarios:
        tasks = [dict(spec, seed=s) for s in range(trials)]
        outcomes = _map_tasks(_slice_worker, tasks, workers, pool=pool)
        fails = sum(1 for st, _, _, _ in outcomes if st == "FAIL")
        warns = sum(1 for st, _, _, _ in outcomes if st == "WARN")
        skips = sum(1 for st, _, _, _ in outcomes if st == "SKIPPED")
        widths = [w for _, _, w, _ in outcomes if w is not None]
        gaps = [g for st, g, _, _ in outcomes if st != "SKIPPED"]
        rate, ci_lo, ci_hi = wilson_ci(fails, trials)
        results.append(
            {
                "scenario": spec["scenario"],
                "expect": spec["expect"],
                "trials": trials,
                "fail_count": fails,
                "warn_count": warns,
                "skipped_count": skips,
                "fail_rate": rate,
                "fail_wilson_ci95": [ci_lo, ci_hi],
                "mean_worst_ci_width": round(float(np.mean(widths)), 4) if widths else None,
                "mean_max_observed_gap": round(float(np.mean(gaps)), 4) if gaps else None,
            }
        )
    return results


def _cal_worker(cfg: dict[str, Any]) -> tuple[float, float, int, int, str]:
    from caliper.evaluation.calibration import evaluate_calibration_gate

    s = int(cfg["seed"])
    n_rows = int(cfg["n_rows"])
    intercept = float(cfg["intercept"])
    n_bins = int(cfg["n_bins"])
    temp = float(cfg.get("temp", 1.0))
    rng = np.random.default_rng(int(cfg["base_seed"]) + s)
    eta = intercept + rng.normal(0.0, 1.0, size=n_rows)
    p_true = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.uniform(size=n_rows) < p_true).astype(int)
    # Apply temperature distortion for alternative-hypothesis calibration power runs
    p_pred = 1.0 / (1.0 + np.exp(-(eta * temp)))
    u_res = compute_calibration_metrics(y, p_pred, positive_class=1, n_bins=n_bins, binning="uniform")
    q_res = compute_calibration_metrics(y, p_pred, positive_class=1, n_bins=n_bins, binning="quantile")
    proba_2d = np.column_stack([1.0 - p_pred, p_pred])
    chk, _ = evaluate_calibration_gate(
        problem_type="Classification",
        classes=[0, 1],
        has_predict_proba=True,
        policy=EvaluationPolicy(max_ece=0.08, calibration_bins=n_bins, min_calibration_positives=5),
        positive_class=1,
        y_oof_true=y,
        calibrated_oof_proba=proba_2d,
        y_test_true=y,
        calibrated_test_proba=proba_2d,
        calibration_applied=True,
        calibration_skipped_reason=None,
        min_fold_train_positives=max(5, int(y.sum())),
    )
    return (
        float(u_res["ece"]),
        float(q_res["ece"]),
        int(u_res["sparse_bins"]),
        int(q_res["sparse_bins"]),
        chk.status.value,
    )


def simulate_calibration_binning(
    trials: int = 80,
    *,
    workers: int = 1,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Measure uniform vs quantile ECE bias, sparse bins, null fail rates (>0.08), and gate PASS/FAIL/SKIPPED."""
    configs: list[tuple[str, float, float, int, int, float]] = [
        ("null_p50_n100_b10", 0.50, 0.0, 100, 10, 1.0),
        ("null_p50_n200_b10", 0.50, 0.0, 200, 10, 1.0),
        ("null_p05_n200_b10", 0.05, -3.3, 200, 10, 1.0),
        ("null_p02_n500_b10", 0.02, -4.3, 500, 10, 1.0),
        ("null_p05_n1000_b10", 0.05, -3.3, 1000, 10, 1.0),
        ("null_p50_n1000_b10", 0.50, 0.0, 1000, 10, 1.0),
        ("null_p50_n200_b5", 0.50, 0.0, 200, 5, 1.0),
        ("miscal_temp1.8_p50_n500_b10", 0.50, 0.0, 500, 10, 1.8),
        ("miscal_temp2.5_p50_n500_b10", 0.50, 0.0, 500, 10, 2.5),
    ]
    out: list[dict[str, Any]] = []
    for name, pos_rate, intercept, n_rows, n_bins, temp in configs:
        tasks = [
            {
                "scenario": name,
                "n_rows": n_rows,
                "intercept": intercept,
                "n_bins": n_bins,
                "temp": temp,
                "base_seed": 4000,
                "seed": s,
            }
            for s in range(trials)
        ]
        res = _map_tasks(_cal_worker, tasks, workers, pool=pool)
        u_eces = [r[0] for r in res]
        q_eces = [r[1] for r in res]
        u_sp = [r[2] for r in res]
        q_sp = [r[3] for r in res]
        gate_statuses = [r[4] for r in res]
        g_fail = sum(1 for st in gate_statuses if st == "FAIL")
        g_skip = sum(1 for st in gate_statuses if st == "SKIPPED")
        g_pass = sum(1 for st in gate_statuses if st == "PASS")
        u_over = sum(1 for e in u_eces if e > 0.08)
        q_over = sum(1 for e in q_eces if e > 0.08)
        u_rate, u_lo, u_hi = wilson_ci(u_over, trials)
        q_rate, q_lo, q_hi = wilson_ci(q_over, trials)
        gf_rate, gf_lo, gf_hi = wilson_ci(g_fail, trials)
        out.append(
            {
                "scenario": name,
                "pos_rate": pos_rate,
                "n_rows": n_rows,
                "n_bins": n_bins,
                "temp": temp,
                "trials": trials,
                "mean_uniform_ece": round(float(np.mean(u_eces)), 4),
                "mean_quantile_ece": round(float(np.mean(q_eces)), 4),
                "p95_uniform_ece": round(float(np.percentile(u_eces, 95)), 4),
                "p95_quantile_ece": round(float(np.percentile(q_eces, 95)), 4),
                "mean_uniform_sparse_bins": round(float(np.mean(u_sp)), 2),
                "mean_quantile_sparse_bins": round(float(np.mean(q_sp)), 2),
                "uniform_gt_0.08_rate": u_rate,
                "uniform_gt_0.08_ci95": [u_lo, u_hi],
                "quantile_gt_0.08_rate": q_rate,
                "quantile_gt_0.08_ci95": [q_lo, q_hi],
                "gate_fail_rate": gf_rate,
                "gate_fail_ci95": [gf_lo, gf_hi],
                "gate_pass_count": g_pass,
                "gate_skip_count": g_skip,
                "gate_fail_count": g_fail,
            }
        )
    return out


def _drift_worker(cfg: dict[str, Any]) -> dict[str, int]:
    s = int(cfg["seed"])
    n_num = int(cfg["n_num"])
    n_rows = int(cfg["n_rows"])
    miss_rate = float(cfg.get("miss_rate", 0.0))
    cat_mode = str(cfg.get("cat_mode", "balanced4"))
    shift_sd = float(cfg.get("shift_sd", 0.0))
    rng = np.random.default_rng(int(cfg["base_seed"]) + s)

    ref_d: dict[str, Any] = {}
    cur_d: dict[str, Any] = {}
    for j in range(n_num):
        xr = rng.normal(size=n_rows)
        xc = rng.normal(loc=(shift_sd if j == 0 else 0.0), size=n_rows)
        if miss_rate > 0.0:
            mr = rng.uniform(size=n_rows) < miss_rate
            mc = rng.uniform(size=n_rows) < miss_rate
            xr = np.where(mr, np.nan, xr)
            xc = np.where(mc, np.nan, xc)
        ref_d[f"num_{j}"] = xr
        cur_d[f"num_{j}"] = xc

    if cat_mode == "zipf12":
        weights = np.array([1.0 / (k + 1) ** 1.3 for k in range(12)])
        probs = weights / weights.sum()
        labels = [f"k_{k}" for k in range(12)]
        n_cat = 3
    else:
        probs = np.array([0.4, 0.3, 0.2, 0.1])
        labels = ["a", "b", "c", "d"]
        n_cat = 3
    for c in range(n_cat):
        ref_d[f"cat_{c}"] = rng.choice(labels, size=n_rows, p=probs)
        cur_d[f"cat_{c}"] = rng.choice(labels, size=n_rows, p=probs)

    policy = DriftPolicy(fdr_alpha=0.05, max_tvd=0.20, min_samples_for_significance=30)
    rep = run_drift(
        reference=pd.DataFrame(ref_d),
        current=pd.DataFrame(cur_d),
        policy=policy,
        seed=s,
        include_timestamp=False,
    )

    ks_flags = 0
    num_total = 0
    tvd_flags = 0
    unseen_flags = 0
    cat_total = 0
    any_ks = False
    any_drifted = int(rep.summary["drifted_features_count"] > 0)
    for feat in rep.features:
        if feat["kind"] == "numeric":
            num_total += 1
            qv = feat.get("ks_qvalue")
            if qv is not None and float(qv) < policy.fdr_alpha:
                ks_flags += 1
                any_ks = True
        elif feat["kind"] == "categorical":
            cat_total += 1
            tvd = feat.get("tvd")
            q_tvd = feat.get("tvd_qvalue")
            if (
                tvd is not None
                and float(tvd) >= policy.max_tvd
                and feat.get("sufficient_for_significance", True)
                and (q_tvd is None or float(q_tvd) < policy.fdr_alpha)
            ):
                tvd_flags += 1
            unseen = feat.get("unseen_category_rate", 0.0)
            p_unseen = feat.get("unseen_pvalue")
            if float(unseen) > policy.max_unseen_category_rate and (
                policy.max_unseen_category_rate <= 0.0 or p_unseen is None or float(p_unseen) < policy.fdr_alpha
            ):
                unseen_flags += 1

    return {
        "ks_flags": ks_flags,
        "num_total": num_total,
        "any_ks": int(any_ks),
        "tvd_flags": tvd_flags,
        "unseen_flags": unseen_flags,
        "cat_total": cat_total,
        "any_drifted": any_drifted,
    }


def simulate_drift_fpr(
    trials: int = 50,
    *,
    workers: int = 1,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Measure true KS+BH-FDR, TVD, unseen-category, and total feature_drift alarm rates."""
    configs: list[dict[str, Any]] = [
        {"scenario": "null_p1_n300", "n_num": 1, "n_rows": 300, "base_seed": 5000},
        {"scenario": "null_p10_n300", "n_num": 10, "n_rows": 300, "base_seed": 5100},
        {"scenario": "null_p25_n300", "n_num": 25, "n_rows": 300, "base_seed": 5200},
        {"scenario": "null_p10_n1500", "n_num": 10, "n_rows": 1500, "base_seed": 5300},
        {"scenario": "null_p10_n100_zipf12", "n_num": 10, "n_rows": 100, "cat_mode": "zipf12", "base_seed": 5400},
        {"scenario": "null_p10_n200_miss40", "n_num": 10, "n_rows": 200, "miss_rate": 0.40, "base_seed": 5500},
        {"scenario": "power_1col_0.5sd_n300", "n_num": 10, "n_rows": 300, "shift_sd": 0.50, "base_seed": 5600},
    ]
    out: list[dict[str, Any]] = []
    for cfg in configs:
        tasks = [dict(cfg, seed=s) for s in range(trials)]
        res = _map_tasks(_drift_worker, tasks, workers, pool=pool)
        ks_flags = sum(r["ks_flags"] for r in res)
        num_total = sum(r["num_total"] for r in res)
        any_ks = sum(r["any_ks"] for r in res)
        tvd_flags = sum(r["tvd_flags"] for r in res)
        unseen_flags = sum(r["unseen_flags"] for r in res)
        cat_total = sum(r["cat_total"] for r in res)
        any_drifted = sum(r["any_drifted"] for r in res)

        ks_trial_rate, ks_lo, ks_hi = wilson_ci(any_ks, trials)
        tot_rate, tot_lo, tot_hi = wilson_ci(any_drifted, trials)
        unseen_col_rate, _, _ = wilson_ci(unseen_flags, cat_total)
        out.append(
            {
                "scenario": cfg["scenario"],
                "trials": trials,
                "per_column_ks_fdr_rate": round(ks_flags / max(num_total, 1), 4),
                "trial_level_ks_alarm_rate": ks_trial_rate,
                "trial_ks_wilson_ci95": [ks_lo, ks_hi],
                "per_column_tvd_rate": round(tvd_flags / max(cat_total, 1), 4),
                "per_column_unseen_rate": unseen_col_rate,
                "trial_level_any_drift_rate": tot_rate,
                "trial_any_drift_wilson_ci95": [tot_lo, tot_hi],
            }
        )
    return out


def run_all_simulations(
    *,
    trials: int = 30,
    workers: int | None = None,
    suite: str = "all",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if workers is None:
        workers = min(8, os.cpu_count() or 1) if trials >= 100 else 1
    out: dict[str, Any] = {"trials": trials, "workers": workers}
    needs_pool = workers > 1 and trials >= 20
    if needs_pool:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            if suite in ("all", "temporal"):
                out["temporal_hac"] = simulate_temporal_hac(trials=trials, workers=workers, pool=pool)
            if suite in ("all", "slices"):
                out["group_and_slice"] = simulate_group_and_slice_fdr(trials=trials, workers=workers, pool=pool)
            if suite in ("all", "calibration"):
                out["calibration_binning"] = simulate_calibration_binning(
                    trials=max(trials, 50), workers=workers, pool=pool
                )
            if suite in ("all", "drift"):
                out["drift_null_fpr"] = simulate_drift_fpr(trials=trials, workers=workers, pool=pool)
    else:
        if suite in ("all", "temporal"):
            out["temporal_hac"] = simulate_temporal_hac(trials=trials, workers=workers)
        if suite in ("all", "slices"):
            out["group_and_slice"] = simulate_group_and_slice_fdr(trials=trials, workers=workers)
        if suite in ("all", "calibration"):
            out["calibration_binning"] = simulate_calibration_binning(trials=max(trials, 50), workers=1)
        if suite in ("all", "drift"):
            out["drift_null_fpr"] = simulate_drift_fpr(trials=trials, workers=workers)
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run statistical validation simulations for Caliper.")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per scenario (default: 30).")
    parser.add_argument("--workers", type=int, default=0, help="Process workers (0 = auto based on trial count).")
    parser.add_argument(
        "--suite",
        choices=("all", "temporal", "slices", "calibration", "drift"),
        default="all",
        help="Simulation track to execute.",
    )
    parser.add_argument("--output", "-o", default="", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    workers_arg = None if args.workers <= 0 else args.workers
    summary = run_all_simulations(trials=args.trials, workers=workers_arg, suite=args.suite)
    text = json.dumps(summary, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
