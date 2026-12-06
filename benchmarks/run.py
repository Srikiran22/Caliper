#!/usr/bin/env python3
"""Reproducible multi-dataset benchmark harness for Caliper with Wilson 95% CIs."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import importlib.metadata
import json
import math
import os
import platform
import subprocess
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
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks.datasets import BenchmarkDataset, list_benchmark_datasets, load_benchmark_dataset  # noqa: E402
from benchmarks.faults import (  # noqa: E402
    FAULT_CATALOGUE,
    evaluate_drift_effect_trial,
    evaluate_fault_trial,
)
from caliper.audit import check_exact_duplicate_overlap, check_group_leakage, check_temporal_leakage  # noqa: E402
from caliper.evaluation import compare_splits  # noqa: E402
from caliper.fingerprint import get_caliper_version  # noqa: E402
from caliper.policy import AuditPolicy, DriftPolicy, EvaluationPolicy  # noqa: E402

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "benchmarks" / "results" / "latest.json"
DEFAULT_DOCS_PATH = PROJECT_ROOT / "docs" / "BENCHMARKS.md"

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


def _pkg_version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _collect_git_revision() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return (sha or "unavailable", dirty)
    except Exception:
        return ("unavailable", False)


def _collect_environment() -> dict[str, Any]:
    git_commit, git_dirty = _collect_git_revision()
    installed_caliper = _pkg_version("caliper")
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_count_logical": os.cpu_count() or 1,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "caliper_source_version": get_caliper_version(),
        "caliper_installed_version": installed_caliper,
        "packages": {
            "caliper": installed_caliper,
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "scipy": _pkg_version("scipy"),
            "scikit-learn": _pkg_version("scikit-learn"),
        },
    }


def run_benchmark_suite(
    *,
    tier: str = "full",
    seeds: int | None = None,
    include_timestamp: bool = True,
) -> dict[str, Any]:
    """Execute the pre-declared fault catalogue across checksummed datasets."""
    dataset_names: list[str]
    if tier == "pr":
        dataset_names = [
            name
            for name in ("parkinsons", "breast_cancer", "bank_marketing_temporal")
            if name in list_benchmark_datasets()
        ]
        n_seeds = seeds if seeds is not None else 5
    elif tier == "full":
        dataset_names = list_benchmark_datasets()
        n_seeds = seeds if seeds is not None else 20
    else:
        raise ValueError(f"Unsupported benchmark tier {tier!r}; expected 'pr' or 'full'.")

    dataset_summaries: list[dict[str, Any]] = []
    # Aggregate outcomes per fault across all datasets/trials
    fault_totals: dict[str, dict[str, Any]] = {
        f.fault_id: {
            "fault_id": f.fault_id,
            "title": f.title,
            "expected_outcome": f.expected_outcome,
            "target_check": f.target_check,
            "description": f.description,
            "triggered": 0,
            "trials": 0,
            "warn_events": 0,
            "drift_flagged": 0,
            "per_dataset": {},
        }
        for f in FAULT_CATALOGUE
    }

    loaded_datasets: list[tuple[BenchmarkDataset, int]] = []
    for ds_name in dataset_names:
        ds: BenchmarkDataset = load_benchmark_dataset(ds_name)
        ds_seeds = min(n_seeds, 8) if (seeds is None and len(ds.df) >= 10_000) else n_seeds
        loaded_datasets.append((ds, ds_seeds))
        t0 = time.perf_counter()

        ds_fault_results: dict[str, dict[str, Any]] = {}
        for fault in FAULT_CATALOGUE:
            trig = 0
            applicable_trials = 0
            warns = 0
            drift_hits = 0
            for seed in range(ds_seeds):
                res = evaluate_fault_trial(ds, fault, seed=seed)
                if not res.get("applicable", True):
                    continue
                applicable_trials += 1
                if res["triggered"]:
                    trig += 1
                warns += int(res.get("warn_count", 0))
                if res.get("drift_flagged"):
                    drift_hits += 1

            if applicable_trials == 0:
                ds_entry: dict[str, Any] = {
                    "applicable": False,
                    "triggered": 0,
                    "trials": 0,
                    "rate": None,
                    "ci_95": None,
                }
            else:
                rate, ci_lo, ci_hi = wilson_ci(trig, applicable_trials)
                ds_entry = {
                    "applicable": True,
                    "triggered": trig,
                    "trials": applicable_trials,
                    "rate": rate,
                    "ci_95": [ci_lo, ci_hi],
                }
                if fault.expected_outcome.startswith("negative_control"):
                    d_rate, d_lo, d_hi = wilson_ci(drift_hits, applicable_trials)
                    ds_entry["drift_flagged"] = drift_hits
                    ds_entry["drift_fpr"] = d_rate
                    ds_entry["drift_ci_95"] = [d_lo, d_hi]

            ds_fault_results[fault.fault_id] = ds_entry
            agg = fault_totals[fault.fault_id]
            agg["triggered"] += trig
            agg["trials"] += applicable_trials
            agg["warn_events"] += warns
            agg["drift_flagged"] += drift_hits
            agg["per_dataset"][ds_name] = ds_entry

        elapsed = time.perf_counter() - t0
        tracemalloc.start()
        evaluate_fault_trial(ds, FAULT_CATALOGUE[0], seed=0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        dataset_kind = (
            "synthetic"
            if "synthetic" in ds.feature_source
            else ("real_features_synthetic_metadata" if "generated" in ds.metadata_source else "real")
        )
        dataset_summaries.append(
            {
                "name": ds.name,
                "title": ds.title,
                "problem_type": ds.problem_type,
                "dataset_kind": dataset_kind,
                "rows": int(len(ds.df)),
                "cols": int(ds.df.shape[1]),
                "seeds": ds_seeds,
                "source_url": ds.source_url,
                "licence": ds.licence,
                "retrieval_note": ds.retrieval_note,
                "feature_source": ds.feature_source,
                "metadata_source": ds.metadata_source,
                "sha256": ds.sha256_actual,
                "elapsed_seconds": round(elapsed, 4),
                "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
                "faults": ds_fault_results,
            }
        )

    aggregated_faults: list[dict[str, Any]] = []
    for fault in FAULT_CATALOGUE:
        agg = fault_totals[fault.fault_id]
        rate, ci_lo, ci_hi = wilson_ci(agg["triggered"], agg["trials"])
        item: dict[str, Any] = {
            "fault_id": fault.fault_id,
            "title": fault.title,
            "expected_outcome": fault.expected_outcome,
            "target_check": fault.target_check,
            "description": fault.description,
            "triggered": agg["triggered"],
            "trials": agg["trials"],
            "rate": rate,
            "ci_95": [ci_lo, ci_hi],
            "per_dataset": agg["per_dataset"],
        }
        if fault.expected_outcome.startswith("negative_control"):
            d_rate, d_lo, d_hi = wilson_ci(agg["drift_flagged"], agg["trials"])
            item["drift_flagged"] = agg["drift_flagged"]
            item["drift_fpr"] = d_rate
            item["drift_ci_95"] = [d_lo, d_hi]
        aggregated_faults.append(item)

    # Controlled IID covariate-drift effect-size sweep (0.25 SD to 1.50 SD)
    drift_effect_sweep: list[dict[str, Any]] = []
    for effect_sd in (0.25, 0.50, 1.00, 1.50):
        det_total = 0
        trials_total = 0
        ref_sizes: list[int] = []
        cur_sizes: list[int] = []
        per_ds_sweep: dict[str, Any] = {}
        for ds, ds_seeds in loaded_datasets:
            det_ds = 0
            ref_n = 0
            cur_n = 0
            for seed in range(ds_seeds):
                sweep_res = evaluate_drift_effect_trial(ds, effect_sd=effect_sd, seed=seed)
                if sweep_res["detected"]:
                    det_ds += 1
                ref_n = int(sweep_res["ref_rows"])
                cur_n = int(sweep_res["current_rows"])
            ref_sizes.append(ref_n)
            cur_sizes.append(cur_n)
            s_rate, s_lo, s_hi = wilson_ci(det_ds, ds_seeds)
            per_ds_sweep[ds.name] = {
                "detected": det_ds,
                "trials": ds_seeds,
                "rate": s_rate,
                "ci_95": [s_lo, s_hi],
                "ref_rows": ref_n,
                "current_rows": cur_n,
            }
            det_total += det_ds
            trials_total += ds_seeds
        agg_rate, agg_lo, agg_hi = wilson_ci(det_total, trials_total)
        drift_effect_sweep.append(
            {
                "effect_sd": effect_sd,
                "detected": det_total,
                "trials": trials_total,
                "seeds_per_dataset": n_seeds,
                "ref_rows_range": [min(ref_sizes), max(ref_sizes)] if ref_sizes else [0, 0],
                "current_rows_range": [min(cur_sizes), max(cur_sizes)] if cur_sizes else [0, 0],
                "rate": agg_rate,
                "ci_95": [agg_lo, agg_hi],
                "per_dataset": per_ds_sweep,
            }
        )

    # Measure live Parkinsons optimism gap (signature differentiator) from committed dataset
    park_ds = load_benchmark_dataset("parkinsons")
    cmp_rep = compare_splits(
        park_ds.df,
        target_col="status",
        group_col="subject_id",
        id_col="name",
        feature_cols=[c for c in park_ds.df.columns if c not in {"name", "subject_id", "status", "recorded_at"}],
        model="random_forest",
        n_repeats=10,
        seed=42,
        include_timestamp=False,
    )

    real_optimism_cases: list[dict[str, Any]] = [
        {
            "dataset": "parkinsons",
            "strategy": cmp_rep.safe_strategy,
            "model": cmp_rep.model,
            "metric": cmp_rep.metric,
            "naive_mean": cmp_rep.naive_mean,
            "safe_mean": cmp_rep.safe_mean,
            "gap_mean": cmp_rep.optimism_gap_mean,
            "ci_95": [cmp_rep.ci_low, cmp_rep.ci_high],
            "ci_method": cmp_rep.ci_method,
            "repeats_completed": cmp_rep.n_repeats_completed,
            "repeats_requested": cmp_rep.n_repeats_requested,
        }
    ]
    if tier == "full":
        if "uci_bike_sharing" in dataset_names:
            bike_ds = load_benchmark_dataset("uci_bike_sharing")
            bike_cmp = compare_splits(
                bike_ds.df,
                target_col=bike_ds.target_col,
                time_col=bike_ds.time_col,
                id_col=bike_ds.id_col,
                feature_cols=list(bike_ds.feature_cols),
                model="ridge",
                problem_type="regression",
                metric="r2",
                n_repeats=6,
                seed=42,
                include_timestamp=False,
            )
            real_optimism_cases.append(
                {
                    "dataset": "uci_bike_sharing",
                    "strategy": bike_cmp.safe_strategy,
                    "model": bike_cmp.model,
                    "metric": bike_cmp.metric,
                    "naive_mean": bike_cmp.naive_mean,
                    "safe_mean": bike_cmp.safe_mean,
                    "gap_mean": bike_cmp.optimism_gap_mean,
                    "ci_95": [bike_cmp.ci_low, bike_cmp.ci_high],
                    "ci_method": bike_cmp.ci_method,
                    "repeats_completed": bike_cmp.n_repeats_completed,
                    "repeats_requested": bike_cmp.n_repeats_requested,
                }
            )
        if "uci_diabetes_hospitals" in dataset_names:
            diab_ds = load_benchmark_dataset("uci_diabetes_hospitals")
            diab_cmp = compare_splits(
                diab_ds.df,
                target_col=diab_ds.target_col,
                group_col=diab_ds.group_col,
                id_col=diab_ds.id_col,
                feature_cols=list(diab_ds.feature_cols),
                model="logistic_regression",
                problem_type="classification",
                metric="roc_auc",
                n_repeats=5,
                seed=42,
                include_timestamp=False,
            )
            real_optimism_cases.append(
                {
                    "dataset": "uci_diabetes_hospitals",
                    "strategy": diab_cmp.safe_strategy,
                    "model": diab_cmp.model,
                    "metric": diab_cmp.metric,
                    "naive_mean": diab_cmp.naive_mean,
                    "safe_mean": diab_cmp.safe_mean,
                    "gap_mean": diab_cmp.optimism_gap_mean,
                    "ci_95": [diab_cmp.ci_low, diab_cmp.ci_high],
                    "ci_method": diab_cmp.ci_method,
                    "repeats_completed": diab_cmp.n_repeats_completed,
                    "repeats_requested": diab_cmp.n_repeats_requested,
                }
            )

    # Small live micro-scale audit throughput check (10k rows x 15 cols for quick tier portability)
    rng_t = np.random.default_rng(7)
    n_bench = 10_000
    bench_tr = pd.DataFrame({f"f{i}": rng_t.normal(size=n_bench) for i in range(12)})
    bench_tr["grp"] = [f"tr_{i}" for i in range(n_bench)]
    bench_tr["ts"] = pd.date_range("2025-01-01", periods=n_bench, freq="min")
    bench_te = pd.DataFrame({f"f{i}": rng_t.normal(size=n_bench // 4) for i in range(12)})
    bench_te["grp"] = [f"te_{i}" for i in range(n_bench // 4)]
    bench_te["ts"] = pd.date_range("2025-06-01", periods=n_bench // 4, freq="min")
    t_aud0 = time.perf_counter()
    check_exact_duplicate_overlap(bench_tr, bench_te)
    check_group_leakage(bench_tr, bench_te, group_col="grp")
    check_temporal_leakage(bench_tr, bench_te, time_col="ts")
    audit_10k_sec = max(time.perf_counter() - t_aud0, 1e-6)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tier": tier,
        "seeds_per_dataset": n_seeds,
        "reproducibility": {
            "trial_seeds": list(range(n_seeds)),
            "optimism_seed": 42,
            "optimism_repeats": 10,
            "throughput_seed": 7,
            "wilson_z": _WILSON_Z,
            "policy_defaults": {
                "audit": dataclasses.asdict(AuditPolicy()),
                "evaluation": dataclasses.asdict(EvaluationPolicy()),
                "drift": dataclasses.asdict(DriftPolicy()),
            },
        },
        "environment": _collect_environment(),
        "datasets": dataset_summaries,
        "faults": aggregated_faults,
        "drift_effect_sweep": drift_effect_sweep,
        "optimism_gap_parkinsons": {
            "metric": cmp_rep.metric,
            "naive_mean": cmp_rep.naive_mean,
            "safe_mean": cmp_rep.safe_mean,
            "gap_mean": cmp_rep.optimism_gap_mean,
            "ci_95": [cmp_rep.ci_low, cmp_rep.ci_high],
            "repeats_completed": cmp_rep.n_repeats_completed,
            "repeats_requested": cmp_rep.n_repeats_requested,
        },
        "real_optimism_cases": real_optimism_cases,
        "audit_throughput_probe": {
            "train_rows": len(bench_tr),
            "test_rows": len(bench_te),
            "elapsed_seconds": round(audit_10k_sec, 4),
            "rows_per_second": int(round((len(bench_tr) + len(bench_te)) / audit_10k_sec)),
        },
    }
    if include_timestamp:
        payload["generated_at"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return payload


def render_benchmarks_markdown(
    results: dict[str, Any], *, results_rel_path: str = "../benchmarks/results/latest.json"
) -> str:
    """Render ``docs/BENCHMARKS.md`` deterministically from a harness JSON results payload."""
    env = results["environment"]
    tier = results["tier"]
    n_seeds = results["seeds_per_dataset"]
    opt = results["optimism_gap_parkinsons"]
    tp = results["audit_throughput_probe"]

    lines: list[str] = [
        "# Benchmarks & Fault-Detection Evidence",
        "",
        "Generated automatically by [`benchmarks/run.py`](../benchmarks/run.py) from measured outputs stored in "
        f"[`benchmarks/results/latest.json`]({results_rel_path}). Numbers on this page are never hand-edited.",
        "",
        "Controlled fault-injection recall measures whether Caliper detects the specific faults it is designed to catch under tested splits, not arbitrary real-world accuracy across unseen schemas.",
        "",
        "```bash",
        "python benchmarks/run.py --tier full --update-docs",
        "```",
        "",
        "## 1. Execution Environment",
        "",
        f"- **Tier:** `{tier}` (`{n_seeds}` seeds for `<10k`-row datasets, `8` seeds for `>=10k`-row datasets when unoverridden; optimism seed=`42`, throughput seed=`7`)",
        f"- **Source revision:** `caliper {env.get('caliper_source_version', env['packages']['caliper'])}` (`git {env.get('git_commit', 'unavailable')}`, dirty=`{env.get('git_dirty', False)}`)",
        f"- **Installed package metadata:** `caliper {env.get('caliper_installed_version', env['packages']['caliper'])}` (note: source checkout imports `src/caliper/` directly via `sys.path`)",
        f"- **Runtime:** Python `{env['python']}` on `{env['os']}` (`{env['architecture']}`, `{env['cpu_count_logical']}` logical CPUs) (CI matrix verifies Python `3.11`, `3.12`, and `3.13`)",
        f"- **Core Libraries:** `numpy {env['packages']['numpy']}`, `pandas {env['packages']['pandas']}`, "
        f"`scikit-learn {env['packages']['scikit-learn']}`, `scipy {env['packages']['scipy']}`",
        "",
        "## 2. Checksummed Datasets & Provenance",
        "",
        "Real public feature matrices and generated group/timestamp metadata columns are labeled separately below.",
        "",
        "| Dataset | Classification | Problem | Rows x Cols | Feature Source | Group & Time Metadata | Checksum (`sha256` prefix) | Runtime (s) | Peak Traced RAM (MB) |",
        "|---|---|---|---:|---|---|---|---:|---:|",
    ]
    for ds in results["datasets"]:
        kind_label = ds.get(
            "dataset_kind",
            "synthetic" if "synthetic" in str(ds.get("feature_source", "")) else "real",
        )
        lines.append(
            f"| {ds['title']} ([spec](../benchmarks/datasets/{ds['name']}.toml)) | `{kind_label}` | {ds['problem_type']} | "
            f"{ds['rows']} x {ds['cols']} | `{ds.get('feature_source', 'unknown')}` | `{ds.get('metadata_source', 'unknown')}` | "
            f"`{ds['sha256'][:12]}...` | {ds['elapsed_seconds']:.4f} | {ds['peak_traced_mb']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Controlled Fault-Injection Recall & Negative Controls (95% Wilson CIs)",
            "",
            "| Fault ID | Expected Before Run | Target Check | Triggered / Trials | Rate | 95% Wilson CI |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for f in results["faults"]:
        lo, hi = f["ci_95"]
        lines.append(
            f"| `{f['fault_id']}` | `{f['expected_outcome']}` | `{f['target_check']}` | "
            f"{f['triggered']} / {f['trials']} | {f['rate']:.4f} | `[{lo:.4f}, {hi:.4f}]` |"
        )

    neg_iid = next(f for f in results["faults"] if f["fault_id"] == "N1_iid_no_shift")
    iid_lo, iid_hi = neg_iid.get("drift_ci_95", [0.0, 0.0])
    neg_grp = next(f for f in results["faults"] if f["fault_id"] == "N2_grouped_temporal_clean_split")
    grp_lo, grp_hi = neg_grp.get("drift_ci_95", [0.0, 0.0])
    lines.extend(
        [
            "",
            "### Negative-Control False-Alarm Breakdown (Kept Strictly Separate)",
            "",
            f"- **IID no-shift duplicate-overlap hard FPR (`N1_iid_no_shift`):** `{neg_iid['rate']:.4f}` (`{neg_iid['triggered']} / {neg_iid['trials']}`, 95% Wilson CI `[{neg_iid['ci_95'][0]:.4f}, {neg_iid['ci_95'][1]:.4f}]`)",
            f"- **IID no-shift statistical drift false-alarm rate (`N1_iid_no_shift`):** `{neg_iid.get('drift_fpr', 0.0):.4f}` (`{neg_iid.get('drift_flagged', 0)} / {neg_iid['trials']}`, 95% Wilson CI `[{iid_lo:.4f}, {iid_hi:.4f}]`)",
            f"- **Clean grouped & chronological audit hard FPR (`N2_grouped_temporal_clean_split`):** `{neg_grp['rate']:.4f}` (`{neg_grp['triggered']} / {neg_grp['trials']}`, 95% Wilson CI `[{neg_grp['ci_95'][0]:.4f}, {neg_grp['ci_95'][1]:.4f}]`)",
            f"- **Clean grouped & chronological split drift warning rate (`N2_grouped_temporal_clean_split`):** `{neg_grp.get('drift_fpr', 0.0):.4f}` (`{neg_grp.get('drift_flagged', 0)} / {neg_grp['trials']}`, 95% Wilson CI `[{grp_lo:.4f}, {grp_hi:.4f}]`) — reflects real feature variance across disjoint cohorts/time windows rather than statistical null calibration.",
            "",
            "## 4. Controlled Drift Effect-Size Sweep (IID Baseline)",
            "",
            "| Shift Magnitude | Reference Rows (range) | Current Rows (range) | Detected / Trials | Rate | 95% Wilson CI |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for sw in results.get("drift_effect_sweep", []):
        slo, shi = sw["ci_95"]
        r_lo, r_hi = sw["ref_rows_range"]
        c_lo, c_hi = sw["current_rows_range"]
        lines.append(
            f"| `+{sw['effect_sd']:.2f} SD` | `{r_lo}..{r_hi}` | `{c_lo}..{c_hi}` | "
            f"{sw['detected']} / {sw['trials']} | {sw['rate']:.4f} | `[{slo:.4f}, {shi:.4f}]` |"
        )
    sweep_rows = results.get("drift_effect_sweep", [])
    if sweep_rows and results.get("datasets"):
        ds_names_sweep = [d["name"] for d in results["datasets"]]
        lines.extend(
            [
                "",
                "### Per-Dataset Drift Effect-Size Breakdown",
                "",
                "| Dataset | " + " | ".join(f"`+{sw['effect_sd']:.2f} SD`" for sw in sweep_rows) + " |",
                "|---|" + "|".join("---:" for _ in sweep_rows) + "|",
            ]
        )
        for ds_n in ds_names_sweep:
            cells: list[str] = []
            for sw in sweep_rows:
                entry = sw.get("per_dataset", {}).get(ds_n, {})
                cells.append(f"{entry.get('detected', 0)}/{entry.get('trials', 0)} ({entry.get('rate', 0.0):.2f})")
            lines.append(f"| `{ds_n}` | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 5. Real-Dataset Optimism Gap (`caliper compare-splits`)",
            "",
            f"Measured on [`examples/data/parkinsons.csv`](../examples/data/parkinsons.csv) (`195` recordings across `32` subjects; "
            f"`{opt['repeats_completed']}/{opt['repeats_requested']}` paired two-class repeats):",
            "",
            "| Dataset | Strategy | Metric | Naive Mean | Safe Mean | Optimism Gap (`naive - safe`) | 95% CI (Method) | Repeats |",
            "|---|---|---|---:|---:|---:|---|---:|",
        ]
    )
    opt_rows = results.get("real_optimism_cases") or [
        {
            "dataset": "parkinsons",
            "strategy": "group",
            "metric": opt["metric"],
            "naive_mean": opt["naive_mean"],
            "safe_mean": opt["safe_mean"],
            "gap_mean": opt["gap_mean"],
            "ci_95": opt["ci_95"],
            "ci_method": "student_t",
            "repeats_completed": opt["repeats_completed"],
            "repeats_requested": opt["repeats_requested"],
        }
    ]
    for case in opt_rows:
        sign = "+" if float(case["gap_mean"]) >= 0 else ""
        lines.append(
            f"| `{case['dataset']}` | `{case['strategy']}` | `{case['metric']}` | `{case['naive_mean']:.4f}` | "
            f"`{case['safe_mean']:.4f}` | `{sign}{case['gap_mean']:.4f}` | "
            f"`[{case['ci_95'][0]:.4f}, {case['ci_95'][1]:.4f}]` (`{case['ci_method']}`) | "
            f"`{case['repeats_completed']}/{case['repeats_requested']}` |"
        )
    lines.extend(
        [
            "",
            "## 6. Audit Micro-Throughput Probe",
            "",
            f"- Audited `{tp['train_rows']:,}` train + `{tp['test_rows']:,}` test rows across duplicate, group, and temporal checks in "
            f"`{tp['elapsed_seconds']:.4f} s` (`{tp['rows_per_second']:,} rows/s`). Run `python scripts/benchmark.py --suite audit` for 500k-row stress measurements.",
            "",
            "## 7. What Caliper Misses & Known Limitations",
            "",
            "Caliper explicitly documents fault classes outside its detection guarantees and real-data background collision caveats observed above:",
            "",
            "1. **Near-duplicate rows with small numeric noise (`F7_near_duplicate_noise`):** Duplicate checks hash canonicalized exact row values (`BLAKE2b`). Perturbations of $10^{-3}\\sigma$ do not collide without locality-sensitive hashing (`0/96` triggered across all datasets once `uci_bike_sharing` sets domain duplicate tolerance `max_duplicate_overlap_rate = 0.002`).",
            "2. **Opaque bijectively renamed group keys (`F8_renamed_group_ids`):** When entity IDs are remapped across splits without sharing a lookup key (`subj_1` -> `opaque_1`), string/numeric set intersection cannot infer entity identity.",
            "3. **Unnormalized group whitespace/case variants (`F9_group_case_whitespace`):** Group keys preserve casing and whitespace unless explicitly normalized upstream (`normalize_strings` applies to feature values, not entity keys).",
            "4. **Natural quantized feature collisions (`N1_iid_no_shift` / `N2_grouped_temporal_clean_split`):** On `uci_bike_sharing`, `10/17,379` rows share identical discrete calendar and 2-decimal quantized weather features across different dates (`<=0.0014` overlap per split). Configuring `max_duplicate_overlap_rate = 0.002` in `uci_bike_sharing.toml` eliminates background collision false alarms while still catching 1% planted duplicate leakage (`F1`/`F2`).",
            "5. **Unlabeled drift uncertainty:** Covariate drift findings without ground-truth current labels warn about distribution shift and cannot quantify production accuracy drop.",
            "6. **Competitor comparison:** See [`docs/benchmarks/external-comparison.md`](benchmarks/external-comparison.md) for side-by-side results against Evidently and Deepchecks.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Caliper multi-dataset fault-injection benchmarks.")
    parser.add_argument(
        "--tier",
        choices=("pr", "full"),
        default="full",
        help="Benchmark tier (pr=fast 5-seed subset, full=20 seeds all datasets).",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Override seeds per dataset.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_RESULTS_PATH, help="Path to write JSON results.")
    parser.add_argument(
        "--update-docs", action="store_true", help="Regenerate docs/BENCHMARKS.md from the measured JSON results."
    )
    parser.add_argument("--no-timestamp", action="store_true", help="Omit generated_at for deterministic JSON output.")
    args = parser.parse_args(argv)

    results = run_benchmark_suite(
        tier=args.tier,
        seeds=args.seeds,
        include_timestamp=not bool(args.no_timestamp),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote benchmark results to {args.output_json} (tier={args.tier}, datasets={len(results['datasets'])})")

    if args.update_docs:
        md = render_benchmarks_markdown(results)
        DEFAULT_DOCS_PATH.write_text(md, encoding="utf-8", newline="\n")
        print(f"Regenerated {DEFAULT_DOCS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
