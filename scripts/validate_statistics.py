#!/usr/bin/env python3
"""Controlled Monte Carlo statistical validation harness for Caliper estimators and gates.

Measures empirical CI coverage, false-positive rates, CI width, and sample/imbalance
sensitivity across:
  1. Temporal optimism & overlapping-window Bartlett HAC CIs (`compare_splits`)
  2. Group-clustered vs row bootstrap false-positive protection (`evaluate_slices`)
  3. Multiple-slice selection family-wise error rate (`evaluate_slices`)
  4. Uniform vs quantile calibration ECE bias & sparse bins (`compute_calibration_metrics`)
  5. Multi-column KS + BH-FDR & categorical TVD null FPR (`run_drift`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from caliper.drift import run_drift  # noqa: E402
from caliper.evaluation import compare_splits, compute_calibration_metrics, evaluate_slices  # noqa: E402
from caliper.policy import DriftPolicy, EvaluationPolicy  # noqa: E402


def _make_temporal_dgp(n_rows: int, rho: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_rows, freq="D", tz="UTC")
    latent = np.zeros(n_rows, dtype=float)
    eps = rng.normal(0.0, 1.0, size=n_rows)
    for t in range(n_rows):
        latent[t] = (rho * latent[t - 1] + math_sqrt(1.0 - rho * rho) * eps[t]) if t > 0 else eps[0]
    x1 = 0.7 * latent + rng.normal(0.0, 0.7, size=n_rows)
    x2 = rng.normal(0.0, 1.0, size=n_rows)
    signal = (0.9 * latent + 0.6 * x2) if rho > 0 else (0.7 * x1 + 0.6 * x2)
    prob = 1.0 / (1.0 + np.exp(-signal))
    y = (rng.uniform(0.0, 1.0, size=n_rows) < prob).astype(int)
    return pd.DataFrame({"ts": dates, "x1": x1, "x2": x2, "y": y})


def math_sqrt(x: float) -> float:
    return float(np.sqrt(max(0.0, x)))


def simulate_temporal_hac(trials: int = 30) -> list[dict[str, Any]]:
    """Measure overlap_hac_t 95% CI coverage under IID null (true gap=0) and AR(1) regime."""
    configs: list[tuple[str, int, float, int]] = [
        ("iid_null_n180_r8", 180, 0.0, 8),
        ("ar1_rho0.8_n240_r8", 240, 0.8, 8),
    ]
    policy = EvaluationPolicy(metric="roc_auc")
    out = []
    for name, n_rows, rho, n_repeats in configs:
        gaps: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        overlaps: list[float] = []
        eff_ns: list[float] = []
        completed = 0
        for s in range(trials):
            df = _make_temporal_dgp(n_rows, rho, seed=1000 + s)
            rep = compare_splits(
                df,
                target_col="y",
                time_col="ts",
                strategy="time",
                model="logistic_regression",
                metric="roc_auc",
                n_repeats=n_repeats,
                seed=42 + s,
                policy=policy,
                include_timestamp=False,
            )
            if rep.optimism_gap_mean is not None and rep.ci_low is not None and rep.ci_high is not None:
                completed += 1
                gaps.append(rep.optimism_gap_mean)
                lows.append(rep.ci_low)
                highs.append(rep.ci_high)
                overlaps.append(rep.window_overlap_fraction)
                if rep.effective_sample_size is not None:
                    eff_ns.append(rep.effective_sample_size)

        # For rho=0.0 true population gap is 0.0; for AR(1) approximate true mean gap using trial ensemble mean.
        true_gap = 0.0 if rho == 0.0 else float(np.mean(gaps))
        covered = sum(1 for lo, hi in zip(lows, highs) if lo <= true_gap <= hi)
        widths = [hi - lo for lo, hi in zip(lows, highs)]
        out.append(
            {
                "scenario": name,
                "trials": trials,
                "completed": completed,
                "mean_gap": round(float(np.mean(gaps)), 4) if gaps else None,
                "reference_true_gap": round(true_gap, 4),
                "empirical_95_coverage": round(covered / max(completed, 1), 4),
                "mean_ci_width": round(float(np.mean(widths)), 4) if widths else None,
                "mean_window_overlap": round(float(np.mean(overlaps)), 4) if overlaps else None,
                "mean_effective_n": round(float(np.mean(eff_ns)), 2) if eff_ns else None,
            }
        )
    return out


def simulate_group_and_slice_fdr(trials: int = 50) -> list[dict[str, Any]]:
    """Compare row vs cluster bootstrap false-alarm rates and multiple-slice selection under null."""
    results = []
    # 1. Clustered null errors (ICC within group) across 15 groups
    for use_groups, label in ((False, "clustered_null_row_bootstrap"), (True, "clustered_null_group_bootstrap")):
        fp = 0
        widths: list[float] = []
        policy = EvaluationPolicy(
            max_worst_slice_gap=0.05,
            min_slice_rows=25,
            min_slice_fraction=0.05,
            slice_cols=("cohort",),
            slice_bootstrap_samples=150,
        )
        for s in range(trials):
            rng = np.random.default_rng(2000 + s)
            n_groups = 18
            rows_per_grp = 12
            grp_ids = np.repeat([f"g_{g}" for g in range(n_groups)], rows_per_grp)
            # Assign cohort labels correlated at the group level; true accuracy = 0.80 everywhere
            grp_cohorts = np.repeat(rng.choice(["A", "B", "C"], size=n_groups), rows_per_grp)
            grp_shock = np.repeat(rng.choice([0, 1], size=n_groups, p=[0.75, 0.25]), rows_per_grp)
            y_true = rng.integers(0, 2, size=len(grp_ids))
            # Shared cluster failure mode yields strong intra-group error correlation under zero true group mean diff
            corr_flip = np.where(
                grp_shock == 1, rng.uniform(size=len(grp_ids)) < 0.45, rng.uniform(size=len(grp_ids)) < 0.12
            )
            y_pred = np.where(corr_flip, 1 - y_true, y_true)
            X = pd.DataFrame({"cohort": grp_cohorts})
            chk, summary = evaluate_slices(
                X,
                y_true,
                y_pred,
                problem_type="Classification",
                policy=policy,
                groups=grp_ids if use_groups else None,
                seed=s,
            )
            if chk.status.value == "FAIL":
                fp += 1
            worst = summary.get("worst_slice") or {}
            if worst.get("ci_high") is not None and worst.get("ci_low") is not None:
                widths.append(float(worst["ci_high"]) - float(worst["ci_low"]))
        results.append(
            {
                "scenario": label,
                "trials": trials,
                "false_positive_rate": round(fp / trials, 4),
                "mean_worst_ci_width": round(float(np.mean(widths)), 4) if widths else None,
            }
        )

    # 2. Multi-column IID null (6 features -> up to 20 candidate slices) with max_worst_slice_gap=0.10
    for n_holdout in (200, 800):
        fp = 0
        gaps: list[float] = []
        policy = EvaluationPolicy(
            max_worst_slice_gap=0.10, min_slice_rows=30, max_slices=20, slice_bootstrap_samples=150
        )
        for s in range(trials):
            rng = np.random.default_rng(3000 + s + n_holdout)
            X = pd.DataFrame(
                {
                    "cat1": rng.choice(["c0", "c1", "c2"], size=n_holdout),
                    "cat2": rng.choice(["k0", "k1"], size=n_holdout),
                    "num1": rng.normal(size=n_holdout),
                    "num2": rng.normal(size=n_holdout),
                }
            )
            y_true = rng.integers(0, 2, size=n_holdout)
            y_pred = np.where(rng.uniform(size=n_holdout) < 0.80, y_true, 1 - y_true)
            chk, summary = evaluate_slices(X, y_true, y_pred, problem_type="Classification", policy=policy, seed=s)
            if chk.status.value == "FAIL":
                fp += 1
            if chk.metric is not None:
                gaps.append(float(chk.metric))
        results.append(
            {
                "scenario": f"multi_slice_iid_null_n{n_holdout}",
                "trials": trials,
                "false_positive_rate": round(fp / trials, 4),
                "mean_max_observed_gap": round(float(np.mean(gaps)), 4) if gaps else None,
            }
        )
    return results


def simulate_calibration_binning(trials: int = 80) -> list[dict[str, Any]]:
    """Measure finite-sample uniform vs quantile ECE bias and sparse bins under known calibrated truth."""
    out = []
    for pos_rate, n_rows in ((0.50, 200), (0.05, 200), (0.05, 1000), (0.50, 1000)):
        u_eces: list[float] = []
        q_eces: list[float] = []
        u_sparse: list[int] = []
        q_sparse: list[int] = []
        intercept = 0.0 if pos_rate == 0.50 else -3.3
        for s in range(trials):
            rng = np.random.default_rng(4000 + s)
            eta = intercept + rng.normal(0.0, 1.0, size=n_rows)
            p = 1.0 / (1.0 + np.exp(-eta))
            y = (rng.uniform(size=n_rows) < p).astype(int)
            u_res = compute_calibration_metrics(y, p, positive_class=1, n_bins=10, binning="uniform")
            q_res = compute_calibration_metrics(y, p, positive_class=1, n_bins=10, binning="quantile")
            u_eces.append(float(u_res["ece"]))
            q_eces.append(float(q_res["ece"]))
            u_sparse.append(int(u_res["sparse_bins"]))
            q_sparse.append(int(q_res["sparse_bins"]))
        out.append(
            {
                "pos_rate": pos_rate,
                "n_rows": n_rows,
                "trials": trials,
                "mean_uniform_ece_bias": round(float(np.mean(u_eces)), 4),
                "mean_quantile_ece_bias": round(float(np.mean(q_eces)), 4),
                "mean_uniform_sparse_bins": round(float(np.mean(u_sparse)), 2),
                "mean_quantile_sparse_bins": round(float(np.mean(q_sparse)), 2),
            }
        )
    return out


def simulate_drift_fpr(trials: int = 50) -> list[dict[str, Any]]:
    """Measure per-column KS+BH-FDR FPR, trial-level alarm rate, and categorical TVD FPR under null."""
    out = []
    for n_num, n_rows in ((1, 300), (10, 300), (25, 300), (10, 1500)):
        col_flags = 0
        col_total = 0
        trial_alarms = 0
        tvd_flags = 0
        tvd_total = 0
        policy = DriftPolicy(fdr_alpha=0.05, max_tvd=0.20, min_samples_for_significance=30)
        for s in range(trials):
            rng = np.random.default_rng(5000 + s + n_num * 100 + n_rows)
            ref_d: dict[str, Any] = {f"num_{j}": rng.normal(size=n_rows) for j in range(n_num)}
            cur_d: dict[str, Any] = {f"num_{j}": rng.normal(size=n_rows) for j in range(n_num)}
            for c in range(3):
                ref_d[f"cat_{c}"] = rng.choice(["a", "b", "c", "d"], size=n_rows, p=[0.4, 0.3, 0.2, 0.1])
                cur_d[f"cat_{c}"] = rng.choice(["a", "b", "c", "d"], size=n_rows, p=[0.4, 0.3, 0.2, 0.1])
            rep = run_drift(
                reference=pd.DataFrame(ref_d), current=pd.DataFrame(cur_d), policy=policy, include_timestamp=False
            )
            any_flagged = False
            for f in rep.features:
                if f["kind"] == "numeric":
                    col_total += 1
                    if f.get("ks_significant"):
                        col_flags += 1
                        any_flagged = True
                elif f["kind"] == "categorical":
                    tvd_total += 1
                    if f.get("tvd_flagged"):
                        tvd_flags += 1
            if any_flagged:
                trial_alarms += 1
        out.append(
            {
                "n_numeric": n_num,
                "n_rows": n_rows,
                "trials": trials,
                "per_column_ks_fdr_fpr": round(col_flags / max(col_total, 1), 4),
                "trial_level_ks_alarm_rate": round(trial_alarms / trials, 4),
                "per_column_tvd_fpr": round(tvd_flags / max(tvd_total, 1), 4),
            }
        )
    return out


def run_all_simulations(*, trials: int = 30) -> dict[str, Any]:
    t0 = time.perf_counter()
    return {
        "trials": trials,
        "temporal_hac": simulate_temporal_hac(trials=trials),
        "group_and_slice": simulate_group_and_slice_fdr(trials=trials),
        "calibration_binning": simulate_calibration_binning(trials=max(trials, 50)),
        "drift_null_fpr": simulate_drift_fpr(trials=trials),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run statistical validation simulations for Caliper.")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per scenario (default: 30).")
    parser.add_argument("--output", "-o", default="", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    summary = run_all_simulations(trials=args.trials)
    text = json.dumps(summary, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
