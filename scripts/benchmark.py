#!/usr/bin/env python3
"""Reproducible performance and statistical sensitivity benchmark for Caliper.

Measures three core architectural claims:
1. Bounded local ingestion parse latency and peak traced memory (ADR-0005).
2. Leak-free pipeline training + OOF threshold tuning latency across workbench.ml families.
3. Statistical drift sensitivity: unshifted FPR vs detection power for KS+FDR and TVD.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import io
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from caliper.audit import check_exact_duplicate_overlap, check_group_leakage, check_temporal_leakage  # noqa: E402
from scripts.generate_demo_data import generate_demo_datasets  # noqa: E402
from workbench.config.limits import MAX_INGESTION_COLUMNS, MAX_UPLOAD_BYTES  # noqa: E402
from workbench.config.logging import get_logger, run_context, timed_operation  # noqa: E402
from workbench.data import read_tabular  # noqa: E402
from workbench.data.drift import column_drift_rows  # noqa: E402
from workbench.ml import (  # noqa: E402
    evaluate_threshold_metrics,
    train_and_evaluate_model,
)
from workbench.security import enforce_size_limit  # noqa: E402

logger = get_logger("BenchmarkCLI")

CLASSIFICATION_MODELS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
]

REGRESSION_MODELS = [
    "Linear Regression",
    "Ridge Regression",
    "Random Forest",
    "Gradient Boosting",
]


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_environment_info() -> dict[str, Any]:
    """Collect exact Python, OS, CPU, and library version metadata."""
    return {
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "architecture": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count() or 1,
        "packages": {
            "pandas": _pkg_version("pandas"),
            "numpy": _pkg_version("numpy"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "scipy": _pkg_version("scipy"),
            "pyarrow": _pkg_version("pyarrow"),
            "joblib": _pkg_version("joblib"),
            "streamlit": _pkg_version("streamlit"),
        },
    }


def _build_ingestion_csv_bytes(n_rows: int, seed: int) -> bytes:
    """Create a synthetic multi-type CSV payload outside timed/traced sections."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "record_id": np.arange(1, n_rows + 1, dtype=np.int64),
            "metric_a": np.round(rng.normal(100.0, 20.0, size=n_rows), 3),
            "metric_b": np.round(rng.exponential(15.0, size=n_rows), 3),
            "metric_c": rng.integers(0, 100, size=n_rows),
            "metric_d": np.round(rng.uniform(0.0, 1.0, size=n_rows), 4),
            "tier": rng.choice(["Starter", "Pro", "Enterprise"], size=n_rows, p=[0.5, 0.35, 0.15]),
            "region": rng.choice(["NA", "EU", "APAC"], size=n_rows, p=[0.5, 0.3, 0.2]),
            "label": rng.binomial(1, 0.25, size=n_rows),
        }
    )
    payload: bytes = df.to_csv(index=False).encode("utf-8")
    return payload


def run_ingestion_benchmark(
    row_counts: list[int] | tuple[int, ...] = (10_000, 100_000, 500_000),
    repeats: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure read_tabular parse latency and peak tracemalloc memory across row scales."""
    results: list[dict[str, Any]] = []
    for n_rows in row_counts:
        payload = _build_ingestion_csv_bytes(n_rows, seed=seed)
        payload_mb = len(payload) / (1024 * 1024)
        timings: list[float] = []
        peak_mbs: list[float] = []
        deep_mbs: list[float] = []
        n_runs = max(1, repeats)

        # Timing passes without tracemalloc overhead
        for _ in range(n_runs):
            gc.collect()
            buf = io.BytesIO(payload)
            t0 = time.perf_counter()
            df = read_tabular(buf, filename=f"bench_{n_rows}.csv")
            elapsed = time.perf_counter() - t0
            deep_bytes = int(df.memory_usage(index=True, deep=True).sum())
            timings.append(elapsed)
            deep_mbs.append(deep_bytes / (1024 * 1024))
            del df, buf
            gc.collect()

        # Memory passes with BytesIO allocation outside traced block
        for _ in range(n_runs):
            gc.collect()
            buf = io.BytesIO(payload)
            tracemalloc.start()
            try:
                df = read_tabular(buf, filename=f"bench_{n_rows}.csv")
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            peak_mbs.append(peak_bytes / (1024 * 1024))
            del df, buf
            gc.collect()

        median_s = statistics.median(timings)
        results.append(
            {
                "rows": int(n_rows),
                "columns": 8,
                "csv_mb": round(payload_mb, 2),
                "median_parse_s": round(median_s, 4),
                "min_parse_s": round(min(timings), 4),
                "rows_per_sec": int(round(n_rows / max(median_s, 1e-9))),
                "peak_tracemalloc_mb": round(max(peak_mbs), 2),
                "df_deep_mb": round(statistics.median(deep_mbs), 2),
            }
        )

    # Guardrail fail-fast latency checks (ADR-0005)
    t0 = time.perf_counter()
    size_rejected = False
    try:
        enforce_size_limit(MAX_UPLOAD_BYTES + 1, "benchmark_oversized.csv")
    except ValueError:
        size_rejected = True
    size_guard_ms = (time.perf_counter() - t0) * 1000.0

    wide_header = ",".join(f"c{i}" for i in range(MAX_INGESTION_COLUMNS + 5))
    wide_row = ",".join("1" for _ in range(MAX_INGESTION_COLUMNS + 5))
    wide_bytes = f"{wide_header}\n{wide_row}\n".encode()
    t0 = time.perf_counter()
    width_rejected = False
    try:
        read_tabular(io.BytesIO(wide_bytes), filename="too_wide.csv")
    except ValueError:
        width_rejected = True
    width_guard_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "scales": results,
        "guardrails": {
            "oversized_upload_rejected": size_rejected,
            "oversized_upload_reject_ms": round(size_guard_ms, 3),
            "wide_schema_rejected": width_rejected,
            "wide_schema_reject_ms": round(width_guard_ms, 3),
        },
    }


def _build_regression_dataset(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sqft = np.round(rng.normal(1850.0, 450.0, n_rows).clip(600.0, 4500.0), 0)
    beds = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.10, 0.25, 0.40, 0.20, 0.05])
    baths = np.round(beds * 0.75 + rng.normal(0.0, 0.3, n_rows)).clip(1, 4)
    age = rng.integers(1, 55, size=n_rows)
    grade = rng.choice(["A", "B", "C", "D"], size=n_rows, p=[0.20, 0.45, 0.25, 0.10])
    grade_bonus = np.where(
        grade == "A", 45000.0, np.where(grade == "B", 15000.0, np.where(grade == "C", -10000.0, -30000.0))
    )
    price = np.round(
        85000.0
        + (sqft * 195.0)
        + (beds * 18000.0)
        + (baths * 24000.0)
        - (age * 1200.0)
        + grade_bonus
        + rng.normal(0.0, 28000.0, n_rows),
        -2,
    )
    return pd.DataFrame(
        {
            "square_feet": sqft,
            "bedrooms": beds,
            "bathrooms": baths,
            "property_age_years": age,
            "neighborhood_grade": grade,
            "sale_price_usd": price,
        }
    )


def run_training_benchmark(
    n_rows: int = 5_000,
    seed: int = 42,
    repeats: int = 1,
) -> dict[str, Any]:
    """Measure pipeline fit, 5-fold CV, and OOF threshold tuning latency in workbench.ml."""
    train_df, _ = generate_demo_datasets(n_rows=n_rows, seed=seed, drift_intensity=0.0)
    clf_features = [
        "account_tenure_months",
        "monthly_spend_usd",
        "support_tickets_30d",
        "weekly_active_hours",
        "api_error_rate",
        "plan_tier",
        "acquisition_channel",
        "region",
    ]
    thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    clf_results: list[dict[str, Any]] = []
    for model_name in CLASSIFICATION_MODELS:
        fit_times: list[float] = []
        tune_times_ms: list[float] = []
        last_res: dict[str, Any] = {}
        best_thr = 0.50
        best_pos_f1 = 0.0

        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            res = train_and_evaluate_model(
                train_df,
                target_col="churned",
                feature_cols=clf_features,
                model_name=model_name,
                problem_type="Classification",
                test_size=0.2,
                random_state=seed,
            )
            fit_elapsed = time.perf_counter() - t0
            fit_times.append(fit_elapsed)
            last_res = res

            t_tune = time.perf_counter()
            if res.get("y_val_proba") is not None and len(res.get("classes", [])) == 2:
                best_pos_f1 = -1.0
                for thr in thresholds:
                    m = evaluate_threshold_metrics(
                        res["y_val"],
                        res["y_val_proba"],
                        res["classes"],
                        threshold=thr,
                        positive_class=res.get("positive_class"),
                    )
                    if m["positive_f1"] > best_pos_f1:
                        best_pos_f1 = m["positive_f1"]
                        best_thr = thr
            tune_times_ms.append((time.perf_counter() - t_tune) * 1000.0)

        clf_results.append(
            {
                "model": model_name,
                "rows": n_rows,
                "train_eval_s": round(statistics.median(fit_times), 4),
                "oof_tune_ms": round(statistics.median(tune_times_ms), 2),
                "cv_f1_macro": last_res.get("cv_f1_macro_mean"),
                "holdout_f1_macro": last_res.get("f1_macro"),
                "holdout_accuracy": last_res.get("accuracy"),
                "best_oof_threshold": best_thr,
                "best_oof_pos_f1": round(best_pos_f1, 4),
                "cv_sampled": bool(last_res.get("cv_sampled")),
            }
        )

    reg_df = _build_regression_dataset(n_rows=n_rows, seed=seed)
    reg_features = ["square_feet", "bedrooms", "bathrooms", "property_age_years", "neighborhood_grade"]
    reg_results: list[dict[str, Any]] = []
    for model_name in REGRESSION_MODELS:
        fit_times = []
        last_res = {}
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            res = train_and_evaluate_model(
                reg_df,
                target_col="sale_price_usd",
                feature_cols=reg_features,
                model_name=model_name,
                problem_type="Regression",
                test_size=0.2,
                random_state=seed,
            )
            fit_times.append(time.perf_counter() - t0)
            last_res = res

        reg_results.append(
            {
                "model": model_name,
                "rows": n_rows,
                "train_eval_s": round(statistics.median(fit_times), 4),
                "cv_r2": last_res.get("cv_r2_mean"),
                "holdout_r2": last_res.get("r2_score"),
                "holdout_rmse": last_res.get("rmse"),
                "cv_sampled": bool(last_res.get("cv_sampled")),
            }
        )

    return {
        "classification": clf_results,
        "regression": reg_results,
    }


def _make_drift_pair(
    n_rows: int,
    rng: np.random.Generator,
    mean_shift_sigma: float = 0.0,
    std_scale: float = 1.0,
    cat_tvd_target: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate baseline/target tables with controlled numeric and categorical shifts."""
    base_probs = np.array([0.50, 0.30, 0.20])
    # Shift probability mass from category A into category C so exact TVD == cat_tvd_target
    delta = float(np.clip(cat_tvd_target, 0.0, 0.45))
    shift_probs = np.array([0.50 - delta, 0.30, 0.20 + delta])

    def _sample(is_target: bool) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for idx in range(5):
            if is_target and idx < 2:
                loc = mean_shift_sigma
                scale = std_scale
            else:
                loc = 0.0
                scale = 1.0
            data[f"num_{idx}"] = rng.normal(loc=loc, scale=scale, size=n_rows)

        for idx in range(3):
            probs = shift_probs if (is_target and idx == 0) else base_probs
            data[f"cat_{idx}"] = rng.choice(["A", "B", "C"], size=n_rows, p=probs)
        return pd.DataFrame(data)

    return _sample(False), _sample(True)


def run_drift_benchmark(
    n_rows: int = 2_000,
    n_trials: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure FPR on unshifted splits and detection power across controlled shifts."""
    rng = np.random.default_rng(seed)

    # 1. Null unshifted scenario
    num_fp = 0
    num_total = 0
    cat_fp = 0
    cat_total = 0
    trial_any_fp = 0
    drift_times_ms: list[float] = []

    for _ in range(n_trials):
        df_a, df_b = _make_drift_pair(n_rows, rng)
        t0 = time.perf_counter()
        rows = column_drift_rows(df_a, df_b)
        drift_times_ms.append((time.perf_counter() - t0) * 1000.0)

        trial_flagged = False
        for row in rows:
            col = row["Column"]
            if col.startswith("num_"):
                num_total += 1
                if row["KS p-adj (FDR)"] is not None and row["KS p-adj (FDR)"] < 0.05:
                    num_fp += 1
                    trial_flagged = True
            elif col.startswith("cat_"):
                cat_total += 1
                if row["Categorical TVD"] is not None and row["Categorical TVD"] >= 0.20:
                    cat_fp += 1
                    trial_flagged = True
        if trial_flagged:
            trial_any_fp += 1

    null_summary = {
        "trials": n_trials,
        "rows_per_split": n_rows,
        "numeric_ks_fdr_fpr": round(num_fp / max(1, num_total), 4),
        "categorical_tvd_fpr": round(cat_fp / max(1, cat_total), 4),
        "trial_false_alarm_rate": round(trial_any_fp / max(1, n_trials), 4),
        "median_audit_ms": round(statistics.median(drift_times_ms), 2),
    }

    # 2. Controlled numeric mean shifts
    numeric_mean_sweeps: list[dict[str, Any]] = []
    for sigma in (0.05, 0.10, 0.20, 0.35, 0.50):
        tp = 0
        tp_total = 0
        bystander_fp = 0
        bystander_total = 0
        ks_stats: list[float] = []
        for _ in range(n_trials):
            df_a, df_b = _make_drift_pair(n_rows, rng, mean_shift_sigma=sigma)
            for row in column_drift_rows(df_a, df_b):
                col = row["Column"]
                flagged = row["KS p-adj (FDR)"] is not None and row["KS p-adj (FDR)"] < 0.05
                if col in {"num_0", "num_1"}:
                    tp_total += 1
                    if flagged:
                        tp += 1
                    if row["KS Stat"] is not None:
                        ks_stats.append(float(row["KS Stat"]))
                elif col.startswith("num_"):
                    bystander_total += 1
                    if flagged:
                        bystander_fp += 1
        numeric_mean_sweeps.append(
            {
                "mean_shift_sigma": sigma,
                "detection_power": round(tp / max(1, tp_total), 4),
                "bystander_fpr": round(bystander_fp / max(1, bystander_total), 4),
                "mean_ks_stat": round(statistics.mean(ks_stats), 4) if ks_stats else None,
            }
        )

    # 3. Controlled numeric variance shifts (zero mean shift)
    numeric_var_sweeps: list[dict[str, Any]] = []
    for scale in (1.5, 2.0):
        tp = 0
        tp_total = 0
        ks_stats = []
        for _ in range(n_trials):
            df_a, df_b = _make_drift_pair(n_rows, rng, mean_shift_sigma=0.0, std_scale=scale)
            for row in column_drift_rows(df_a, df_b):
                if row["Column"] in {"num_0", "num_1"}:
                    tp_total += 1
                    if row["KS p-adj (FDR)"] is not None and row["KS p-adj (FDR)"] < 0.05:
                        tp += 1
                    if row["KS Stat"] is not None:
                        ks_stats.append(float(row["KS Stat"]))
        numeric_var_sweeps.append(
            {
                "std_scale": scale,
                "detection_power": round(tp / max(1, tp_total), 4),
                "mean_ks_stat": round(statistics.mean(ks_stats), 4) if ks_stats else None,
            }
        )

    # 4. Controlled categorical TVD shifts
    categorical_sweeps: list[dict[str, Any]] = []
    for target_tvd in (0.05, 0.15, 0.25, 0.35):
        tp = 0
        observed_tvds: list[float] = []
        for _ in range(n_trials):
            df_a, df_b = _make_drift_pair(n_rows, rng, cat_tvd_target=target_tvd)
            for row in column_drift_rows(df_a, df_b):
                if row["Column"] == "cat_0" and row["Categorical TVD"] is not None:
                    val = float(row["Categorical TVD"])
                    observed_tvds.append(val)
                    if val >= 0.20:
                        tp += 1
        categorical_sweeps.append(
            {
                "true_tvd": target_tvd,
                "mean_observed_tvd": round(statistics.mean(observed_tvds), 4) if observed_tvds else None,
                "detection_power": round(tp / max(1, n_trials), 4),
            }
        )

    return {
        "null_unshifted": null_summary,
        "numeric_mean_shifts": numeric_mean_sweeps,
        "numeric_variance_shifts": numeric_var_sweeps,
        "categorical_tvd_shifts": categorical_sweeps,
    }


def run_audit_benchmark(
    *,
    n_rows: int = 500_000,
    n_cols: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure Audit v2 throughput and peak traced memory on a wide tabular split."""
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {f"num_{i}": rng.normal(size=n_rows) for i in range(n_cols - 3)}
    data["group_id"] = np.arange(n_rows) // 10
    data["recorded_at"] = pd.date_range("2025-01-01", periods=n_rows, freq="s")
    data["target"] = rng.integers(0, 2, size=n_rows)
    df = pd.DataFrame(data)
    split_at = int(n_rows * 0.8)
    train_df = df.iloc[:split_at]
    test_df = df.iloc[split_at:]

    t0 = time.perf_counter()
    dup_res = check_exact_duplicate_overlap(train_df, test_df, target_col="target")
    grp_res = check_group_leakage(train_df, test_df, group_col="group_id")
    tmp_res = check_temporal_leakage(train_df, test_df, time_col="recorded_at")
    elapsed_s = time.perf_counter() - t0

    gc.collect()
    mem_rows = min(n_rows, 50_000)
    mem_split = int(mem_rows * 0.8)
    tracemalloc.start()
    check_exact_duplicate_overlap(df.iloc[:mem_split], df.iloc[mem_split:mem_rows], target_col="target")
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "rows": n_rows,
        "columns": n_cols,
        "elapsed_s": round(elapsed_s, 4),
        "rows_per_sec": int(round(n_rows / max(elapsed_s, 1e-6))),
        "mem_sample_rows": mem_rows,
        "peak_tracemalloc_mb": round(peak_bytes / (1024 * 1024), 2),
        "statuses": {
            "exact_duplicate_overlap": dup_res.status.value,
            "group_leakage": grp_res.status.value,
            "temporal_leakage": tmp_res.status.value,
        },
    }


def run_all_benchmarks(
    suite: str = "all",
    quick: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute selected benchmark suites and return structured results."""
    payload: dict[str, Any] = {
        "environment": collect_environment_info(),
        "quick_mode": quick,
        "seed": seed,
    }
    if suite in {"all", "ingestion"}:
        rows = (2_000, 10_000) if quick else (10_000, 100_000, 500_000)
        repeats = 1 if quick else 3
        payload["ingestion"] = run_ingestion_benchmark(row_counts=rows, repeats=repeats, seed=seed)

    if suite in {"all", "training"}:
        train_rows = 400 if quick else 5_000
        payload["training"] = run_training_benchmark(n_rows=train_rows, seed=seed, repeats=1)

    if suite in {"all", "drift"}:
        drift_rows = 500 if quick else 2_000
        drift_trials = 5 if quick else 30
        payload["drift"] = run_drift_benchmark(n_rows=drift_rows, n_trials=drift_trials, seed=seed)

    if suite in {"all", "audit"}:
        audit_rows = 10_000 if quick else 500_000
        payload["audit"] = run_audit_benchmark(n_rows=audit_rows, n_cols=30, seed=seed)

    return payload


def _fmt(val: Any, spec: str = ".4f", fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    return format(val, spec)


def format_markdown_report(results: dict[str, Any]) -> str:
    """Render benchmark results into a concise Markdown report."""
    env = results["environment"]
    pkgs = env["packages"]
    lines = [
        "# Caliper Benchmarks",
        "",
        "Measured empirical performance and statistical drift sensitivity of Caliper's modules on synthetic benchmark payloads from `scripts/benchmark.py` (distinct from the UI demo datasets such as `saas_customers_q1.csv`).",
        "",
        "## Environment",
        "",
        f"- **OS:** {env['os']}",
        f"- **Architecture:** {env['architecture']} ({env['cpu_count_logical']} logical CPUs)",
        f"- **Processor:** {env['processor']}",
        f"- **Python:** {env['python_version']}",
        (
            f"- **Key Libraries:** `pandas=={pkgs['pandas']}`, `numpy=={pkgs['numpy']}`, "
            f"`scikit-learn=={pkgs['scikit-learn']}`, `scipy=={pkgs['scipy']}`, "
            f"`pyarrow=={pkgs['pyarrow']}`, `joblib=={pkgs['joblib']}`, "
            f"`streamlit=={pkgs['streamlit']}`"
        ),
        "",
        "## Reproduction",
        "",
        "```bash",
        "python scripts/benchmark.py --suite all --json-out benchmark_results.json",
        "# Verify generated demo pair with Caliper's KS+FDR and TVD drift audit:",
        "python scripts/generate_demo_data.py --verify-drift",
        "```",
        "",
    ]

    if "ingestion" in results:
        ing = results["ingestion"]
        lines.extend(
            [
                "## 1. Ingestion & Memory Ceiling (ADR-005)",
                "",
                "Measured via `workbench.data.read_tabular` on 8-column mixed numeric/categorical CSV payloads (`chunk_size = 25_000` in `src/caliper/io/bounds.py`). Timing runs report the median of 3 passes without `tracemalloc` overhead; peak traced memory reports the maximum across 3 separate `tracemalloc` passes.",
                "",
                "| Rows | Columns | CSV Size (MB) | Median Parse Time (s) | Throughput (rows/s) | Peak `tracemalloc` (MB) | DataFrame Deep RAM (MB) |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ing["scales"]:
            lines.append(
                f"| {row['rows']:,} | {row['columns']} | {_fmt(row.get('csv_mb'), '.2f')} | "
                f"{_fmt(row.get('median_parse_s'), '.4f')} | {_fmt(row.get('rows_per_sec'), ',')} | "
                f"{_fmt(row.get('peak_tracemalloc_mb'), '.2f')} | {_fmt(row.get('df_deep_mb'), '.2f')} |"
            )
        g = ing["guardrails"]
        lines.extend(
            [
                "",
                (
                    f"- **Fail-fast boundary checks:** oversized upload (>200 MB) rejected in "
                    f"`{_fmt(g.get('oversized_upload_reject_ms'), '.3f')} ms` (`{g.get('oversized_upload_rejected')}`); "
                    f"wide schema (>200 cols) rejected in `{_fmt(g.get('wide_schema_reject_ms'), '.3f')} ms` (`{g.get('wide_schema_rejected')}`)."
                ),
                "",
            ]
        )

    if "training" in results:
        tr = results["training"]
        lines.extend(
            [
                "## 2. Training & OOF Threshold Tuning Latency",
                "",
                "Measured via `workbench.ml.train_and_evaluate_model` (80/20 split, fold-isolated `ColumnTransformer`, `Dummy` baseline, 5-fold CV, and 5-fold `cross_val_predict` OOF sweep across 19 thresholds `0.05..0.95` via `evaluate_threshold_metrics`, selecting the cutoff that maximizes positive-class F1).",
                "",
                "### Classification",
                "",
                "| Model | Rows | Train + 5-Fold CV + OOF (s) | Threshold Sweep (ms) | CV Macro-F1 | Holdout Macro-F1 | Optimal OOF Cutoff |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in tr["classification"]:
            lines.append(
                f"| {row['model']} | {row['rows']:,} | {_fmt(row.get('train_eval_s'), '.4f')} | "
                f"{_fmt(row.get('oof_tune_ms'), '.2f')} | {_fmt(row.get('cv_f1_macro'), '.4f')} | "
                f"{_fmt(row.get('holdout_f1_macro'), '.4f')} | {_fmt(row.get('best_oof_threshold'), '.2f')} |"
            )
        lines.extend(
            [
                "",
                "### Regression",
                "",
                "| Model | Rows | Train + 5-Fold CV (s) | CV R² | Holdout R² | Holdout RMSE |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in tr["regression"]:
            lines.append(
                f"| {row['model']} | {row['rows']:,} | {_fmt(row.get('train_eval_s'), '.4f')} | "
                f"{_fmt(row.get('cv_r2'), '.4f')} | {_fmt(row.get('holdout_r2'), '.4f')} | {_fmt(row.get('holdout_rmse'), ',.2f')} |"
            )
        lines.append("")

    if "drift" in results:
        dr = results["drift"]
        null = dr["null_unshifted"]
        lines.extend(
            [
                "## 3. Drift Sensitivity (KS + BH-FDR + TVD)",
                "",
                (
                    f"Measured via `workbench.data.drift.column_drift_rows` across `{null['trials']}` Monte Carlo trials "
                    f"(`{null['rows_per_split']:,}` rows per split, 5 numeric + 3 categorical columns; median audit time `{_fmt(null.get('median_audit_ms'), '.2f')} ms`). "
                    "Per-column FPR measures false discoveries across individual columns (target `q < 0.05` under BH-FDR), whereas trial-level false alarm rate counts trials where at least one of the 8 columns is flagged."
                ),
                "",
                "### Unshifted Baseline (False-Positive Rate)",
                "",
                "| Metric | Measured Rate |",
                "|---|---:|",
                f"| Numeric KS + BH-FDR (q < 0.05) per-column FPR | {_fmt(null.get('numeric_ks_fdr_fpr'), '.4f')} |",
                f"| Categorical TVD (>= 0.20) per-column FPR | {_fmt(null.get('categorical_tvd_fpr'), '.4f')} |",
                f"| Trial-level false alarm rate (any of 8 columns flagged) | {_fmt(null.get('trial_false_alarm_rate'), '.4f')} |",
                "",
                "### Numeric Mean Shift Power (2 shifted + 3 unshifted numeric columns)",
                "",
                "| Shift Magnitude (sigma) | Mean KS Stat | Detection Power (TPR) | Unshifted Bystander FPR |",
                "|---:|---:|---:|---:|",
            ]
        )
        for row in dr["numeric_mean_shifts"]:
            lines.append(
                f"| {_fmt(row.get('mean_shift_sigma'), '.2f')} | {_fmt(row.get('mean_ks_stat'), '.4f')} | "
                f"{_fmt(row.get('detection_power'), '.4f')} | {_fmt(row.get('bystander_fpr'), '.4f')} |"
            )
        lines.extend(
            [
                "",
                "### Numeric Variance Shift Power (zero mean shift)",
                "",
                "| Std Multiplier | Mean KS Stat | Detection Power (TPR) |",
                "|---:|---:|---:|",
            ]
        )
        for row in dr["numeric_variance_shifts"]:
            lines.append(
                f"| {_fmt(row.get('std_scale'), '.2f')}x | {_fmt(row.get('mean_ks_stat'), '.4f')} | {_fmt(row.get('detection_power'), '.4f')} |"
            )
        lines.extend(
            [
                "",
                "### Categorical Shift Power (`TVD >= 0.20`)",
                "",
                "| True TVD | Mean Observed TVD | Detection Power (TPR) |",
                "|---:|---:|---:|",
            ]
        )
        for row in dr["categorical_tvd_shifts"]:
            lines.append(
                f"| {_fmt(row.get('true_tvd'), '.2f')} | {_fmt(row.get('mean_observed_tvd'), '.4f')} | {_fmt(row.get('detection_power'), '.4f')} |"
            )
        lines.append("")

    if "audit" in results:
        au = results["audit"]
        lines.extend(
            [
                "## 4. Audit v2 Throughput & Memory Budget",
                "",
                "| Rows | Columns | Elapsed (s) | Throughput (rows/s) | Peak `tracemalloc` (MB) |",
                "|---:|---:|---:|---:|---:|",
                (
                    f"| {au['rows']:,} | {au['columns']} | {_fmt(au.get('elapsed_s'), '.4f')} | "
                    f"{_fmt(au.get('rows_per_sec'), ',')} | {_fmt(au.get('peak_tracemalloc_mb'), '.2f')} |"
                ),
                "",
            ]
        )

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible Caliper performance and drift benchmarks.")
    parser.add_argument(
        "--suite",
        choices=["all", "ingestion", "training", "drift", "audit"],
        default="all",
        help="Benchmark suite to execute (default: all).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced row counts and trials for fast verification.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write raw JSON benchmark results.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write formatted Markdown benchmark tables.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with (
        run_context("cli_benchmark"),
        timed_operation(logger, "benchmark_suite", suite=args.suite, quick=args.quick, seed=args.seed),
    ):
        results = run_all_benchmarks(suite=args.suite, quick=args.quick, seed=args.seed)
        md = format_markdown_report(results)
        print(md)

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(md + "\n", encoding="utf-8")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
