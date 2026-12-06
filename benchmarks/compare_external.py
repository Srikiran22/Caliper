#!/usr/bin/env python3
"""Head-to-head empirical benchmark comparing Caliper, Evidently, and Deepchecks.

Intended to be executed in an environment where optional competitor packages
(`evidently`, `deepchecks`) are installed alongside `caliper` so all three tools
share identical Python, NumPy, pandas, and scikit-learn versions.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path_str in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from benchmarks.datasets import BenchmarkDataset, load_benchmark_dataset  # noqa: E402
from benchmarks.faults import _clean_disjoint_split, _iid_clean_split, _select_drift_feature  # noqa: E402
from caliper import CheckStatus, DriftPolicy, EvaluationPolicy, evaluate_slices, run_audit, run_drift  # noqa: E402


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _evidently_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    t0 = time.perf_counter()
    tracemalloc.start()
    snap = Report([DataDriftPreset()]).run(current_data=cur_df, reference_data=ref_df)
    payload = snap.dict()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    preset_drifted = False
    drifted_cols: list[str] = []
    for metric in payload.get("metrics", []):
        mname = str(metric.get("metric_name", ""))
        val = metric.get("value")
        if mname.startswith("DriftedColumnsCount") and isinstance(val, dict):
            preset_drifted = float(val.get("share", 0.0)) >= 0.5
        elif mname.startswith("ValueDrift"):
            # Extract threshold from metric_name or config; default 0.05 p-value / threshold
            cfg = metric.get("config", {})
            col = str(cfg.get("column", ""))
            thresh = float(cfg.get("threshold", 0.05))
            method = str(cfg.get("method", "")).lower()
            if isinstance(val, (int, float)):
                is_drift = (float(val) < thresh) if "p_value" in method else (float(val) >= thresh)
                if is_drift and col:
                    drifted_cols.append(col)
    return {
        "preset_drifted": preset_drifted,
        "any_col_drifted": bool(drifted_cols),
        "drifted_cols": drifted_cols,
        "elapsed_s": elapsed,
        "peak_mb": peak / (1024 * 1024),
    }


def _make_dc_dataset(
    df: pd.DataFrame,
    *,
    label: str | None = None,
    datetime_name: str | None = None,
    index_name: str | None = None,
) -> Any:
    from deepchecks.tabular import Dataset

    work = df.copy()
    cat_cols = [
        str(c)
        for c in work.columns
        if c not in {label, datetime_name, index_name}
        and (
            pd.api.types.is_object_dtype(work[c])
            or isinstance(work[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(work[c])
        )
    ]
    if datetime_name and datetime_name in work.columns:
        work[datetime_name] = pd.to_datetime(work[datetime_name], errors="coerce").dt.tz_localize(None)
    if index_name and index_name in work.columns and work[index_name].duplicated().any():
        # Deepchecks Dataset raises on duplicate index_name; drop index_name when duplicate rows are injected
        index_name = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Dataset(
            work,
            label=label,
            cat_features=cat_cols,
            datetime_name=datetime_name,
            index_name=index_name,
        )


def _dc_failed(check_obj: Any, ds_tr: Any, ds_te: Any | None = None) -> tuple[bool, float, float]:
    t0 = time.perf_counter()
    tracemalloc.start()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = check_obj.run(ds_tr, ds_te) if ds_te is not None else check_obj.run(ds_tr)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return (not bool(res.passed_conditions())), time.perf_counter() - t0, peak / (1024 * 1024)


def _run_fault_comparison(
    ds_names: list[str],
    *,
    seeds_small: int = 3,
    seeds_large: int = 1,
) -> list[dict[str, Any]]:
    from deepchecks.tabular import checks as dc_checks

    scenarios = [
        "F1_exact_duplicate_overlap",
        "F2_type_normalized_duplicate",
        "F3_group_leakage",
        "F4_temporal_lookahead",
        "F6_target_proxy_feature",
        "F7_near_duplicate_noise",
        "F8_renamed_group_ids",
        "F10_covariate_drift_1.5sd",
        "F10b_covariate_drift_0.5sd",
        "F11_unseen_categorical_15pct",
        "N1_iid_no_shift",
    ]
    agg: dict[str, dict[str, Any]] = {
        sc: {
            "scenario": sc,
            "trials": 0,
            "caliper_hits": 0,
            "caliper_time_s": 0.0,
            "caliper_peak_mb": 0.0,
            "deepchecks_hits": 0,
            "deepchecks_supported": True,
            "deepchecks_time_s": 0.0,
            "deepchecks_peak_mb": 0.0,
            "evidently_col_hits": 0,
            "evidently_preset_hits": 0,
            "evidently_supported": True,
            "evidently_time_s": 0.0,
            "evidently_peak_mb": 0.0,
        }
        for sc in scenarios
    }

    for ds_name in ds_names:
        ds: BenchmarkDataset = load_benchmark_dataset(ds_name)
        n_seeds = seeds_large if len(ds.df) >= 10_000 else seeds_small
        feats = list(ds.feature_cols)

        for sc in scenarios:
            if sc in {"F3_group_leakage", "F8_renamed_group_ids"} and not ds.group_col:
                continue
            if sc == "F4_temporal_lookahead" and not ds.time_col:
                continue
            cat_feats = [
                c
                for c in feats
                if pd.api.types.is_object_dtype(ds.df[c])
                or pd.api.types.is_string_dtype(ds.df[c])
                or isinstance(ds.df[c].dtype, pd.CategoricalDtype)
            ]
            if sc == "F11_unseen_categorical_15pct" and not cat_feats:
                continue

            rec = agg[sc]
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed)
                rec["trials"] += 1

                if sc in {"F1_exact_duplicate_overlap", "F2_type_normalized_duplicate", "F7_near_duplicate_noise"}:
                    tr, te = _clean_disjoint_split(ds, seed)
                    sample_idx = rng.choice(len(tr), size=max(4, int(0.06 * len(tr))), replace=False)
                    copied = tr.iloc[sample_idx].copy()
                    if sc == "F2_type_normalized_duplicate":
                        for c in feats:
                            if pd.api.types.is_integer_dtype(copied[c]):
                                copied[c] = copied[c].astype("float64")
                        if ds.id_col and ds.id_col in copied.columns:
                            copied[ds.id_col] = [f"fresh_{i}" for i in range(len(copied))]
                    elif sc == "F7_near_duplicate_noise":
                        for c in feats:
                            if pd.api.types.is_numeric_dtype(copied[c]) and not pd.api.types.is_bool_dtype(copied[c]):
                                std = max(float(tr[c].std()), 1.0)
                                copied[c] = copied[c].astype(float) + rng.normal(0.0, 1e-3 * std, size=len(copied))
                    te_inj = pd.concat([te, copied], ignore_index=True)

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    res = {
                        r.check_id: r
                        for r in run_audit(tr, te_inj, target_col=ds.target_col, id_col=ds.id_col, feature_cols=feats)
                    }
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if res["exact_duplicate_overlap"].status == CheckStatus.FAIL:
                        rec["caliper_hits"] += 1

                    # Deepchecks TrainTestSamplesMix checks exact row feature match across splits
                    dc_tr = _make_dc_dataset(tr[feats])
                    dc_te = _make_dc_dataset(te_inj[feats])
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.TrainTestSamplesMix().add_condition_duplicates_ratio_less_or_equal(0.0),
                        dc_tr,
                        dc_te,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    rec["evidently_supported"] = False

                elif sc in {"F3_group_leakage", "F8_renamed_group_ids"}:
                    assert ds.group_col is not None
                    if ds.problem_type == "Classification" and int(ds.df[ds.target_col].value_counts().min()) >= 2:
                        tr, te = train_test_split(
                            ds.df, test_size=0.25, stratify=ds.df[ds.target_col], random_state=seed
                        )
                    else:
                        tr, te = train_test_split(ds.df, test_size=0.25, random_state=seed)
                    te = te.copy()
                    if sc == "F8_renamed_group_ids":
                        te[ds.group_col] = [f"opaque_{v}" for v in te[ds.group_col]]

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    res = {
                        r.check_id: r
                        for r in run_audit(
                            tr.reset_index(drop=True),
                            te.reset_index(drop=True),
                            group_col=ds.group_col,
                            target_col=ds.target_col,
                            id_col=ds.id_col,
                            feature_cols=feats,
                        )
                    }
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if res["group_leakage"].status == CheckStatus.FAIL:
                        rec["caliper_hits"] += 1

                    # Deepchecks IndexTrainTestLeakage requires id/index; without dedicated group_col API it treats group as regular col
                    rec["deepchecks_supported"] = False
                    rec["evidently_supported"] = False

                elif sc == "F4_temporal_lookahead":
                    assert ds.time_col is not None
                    ts_df = ds.df.sort_values(by=ds.time_col, kind="mergesort").reset_index(drop=True)
                    split_at = int(len(ts_df) * 0.75)
                    tr = ts_df.iloc[:split_at].copy().reset_index(drop=True)
                    te = ts_df.iloc[split_at:].copy().reset_index(drop=True)
                    move_idx = set(rng.choice(len(te), size=min(4, max(1, len(te) - 1)), replace=False).tolist())
                    moved = te.iloc[sorted(move_idx)].copy()
                    te_rem = te.loc[[i not in move_idx for i in range(len(te))]].copy().reset_index(drop=True)
                    tr_leak = pd.concat([tr, moved], ignore_index=True)

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    res = {
                        r.check_id: r
                        for r in run_audit(
                            tr_leak,
                            te_rem,
                            time_col=ds.time_col,
                            target_col=ds.target_col,
                            id_col=ds.id_col,
                            feature_cols=feats,
                        )
                    }
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if res["temporal_leakage"].status == CheckStatus.FAIL:
                        rec["caliper_hits"] += 1

                    dc_cols = [*feats, ds.time_col]
                    dc_tr = _make_dc_dataset(tr_leak[dc_cols], datetime_name=ds.time_col)
                    dc_te = _make_dc_dataset(te_rem[dc_cols], datetime_name=ds.time_col)
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.DateTrainTestLeakageOverlap().add_condition_leakage_ratio_less_or_equal(0.0),
                        dc_tr,
                        dc_te,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    rec["evidently_supported"] = False

                elif sc == "F6_target_proxy_feature":
                    tr, te = _clean_disjoint_split(ds, seed)
                    tr, te = tr.copy(), te.copy()
                    tr["post_outcome_signal"] = pd.to_numeric(tr[ds.target_col], errors="coerce").to_numpy(
                        dtype=float
                    ) + rng.normal(0.0, 0.01, size=len(tr))
                    te["post_outcome_signal"] = pd.to_numeric(te[ds.target_col], errors="coerce").to_numpy(
                        dtype=float
                    ) + rng.normal(0.0, 0.01, size=len(te))

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    res = {
                        r.check_id: r
                        for r in run_audit(
                            tr,
                            te,
                            group_col=ds.group_col,
                            target_col=ds.target_col,
                            time_col=ds.time_col,
                            id_col=ds.id_col,
                            feature_cols=[*feats, "post_outcome_signal"],
                        )
                    }
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if res["target_proxy"].status in {CheckStatus.WARN, CheckStatus.FAIL}:
                        rec["caliper_hits"] += 1

                    dc_tr = _make_dc_dataset(tr[[*feats, "post_outcome_signal", ds.target_col]], label=ds.target_col)
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.FeatureLabelCorrelation().add_condition_feature_pps_less_than(0.8),
                        dc_tr,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    rec["evidently_supported"] = False

                elif sc in {"F10_covariate_drift_1.5sd", "F10b_covariate_drift_0.5sd"}:
                    shift_sd = 1.5 if sc == "F10_covariate_drift_1.5sd" else 0.5
                    tr, te = _iid_clean_split(ds, seed)
                    tfeat = _select_drift_feature(tr, ds)
                    std = max(float(tr[tfeat].std()), 1e-3)
                    te_s = te.copy()
                    te_s[tfeat] = te_s[tfeat].astype(float) + shift_sd * std

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    drep = run_drift(reference=tr[feats], current=te_s[feats], seed=seed, include_timestamp=False)
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if tfeat in drep.summary["drifted_features"]:
                        rec["caliper_hits"] += 1

                    dc_tr = _make_dc_dataset(tr[feats])
                    dc_te = _make_dc_dataset(te_s[feats])
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.FeatureDrift().add_condition_drift_score_less_than(),
                        dc_tr,
                        dc_te,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    ev = _evidently_drift(tr[feats], te_s[feats])
                    rec["evidently_time_s"] += ev["elapsed_s"]
                    rec["evidently_peak_mb"] = max(rec["evidently_peak_mb"], ev["peak_mb"])
                    if tfeat in ev["drifted_cols"]:
                        rec["evidently_col_hits"] += 1
                    if ev["preset_drifted"]:
                        rec["evidently_preset_hits"] += 1

                elif sc == "F11_unseen_categorical_15pct":
                    tr, te = _iid_clean_split(ds, seed)
                    cfeat = cat_feats[0]
                    te_u = te.copy()
                    mask = rng.uniform(size=len(te_u)) < 0.15
                    if not mask.any():
                        mask[0] = True
                    te_u[cfeat] = np.where(mask, "UNSEEN_NEW_CATEGORY", te_u[cfeat].astype(object))

                    t0 = time.perf_counter()
                    tracemalloc.start()
                    drep = run_drift(reference=tr[feats], current=te_u[feats], seed=seed, include_timestamp=False)
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if cfeat in drep.summary["drifted_features"]:
                        rec["caliper_hits"] += 1

                    dc_tr = _make_dc_dataset(tr[feats])
                    dc_te = _make_dc_dataset(te_u[feats])
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.NewCategoryTrainTest().add_condition_new_category_ratio_less_or_equal(0.02),
                        dc_tr,
                        dc_te,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    ev = _evidently_drift(tr[feats], te_u[feats])
                    rec["evidently_time_s"] += ev["elapsed_s"]
                    rec["evidently_peak_mb"] = max(rec["evidently_peak_mb"], ev["peak_mb"])
                    if cfeat in ev["drifted_cols"]:
                        rec["evidently_col_hits"] += 1
                    if ev["preset_drifted"]:
                        rec["evidently_preset_hits"] += 1

                elif sc == "N1_iid_no_shift":
                    tr, te = _iid_clean_split(ds, seed)
                    t0 = time.perf_counter()
                    tracemalloc.start()
                    drep = run_drift(reference=tr[feats], current=te[feats], seed=seed, include_timestamp=False)
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    rec["caliper_time_s"] += time.perf_counter() - t0
                    rec["caliper_peak_mb"] = max(rec["caliper_peak_mb"], pk / (1024 * 1024))
                    if drep.summary["drifted_features_count"] > 0:
                        rec["caliper_hits"] += 1

                    dc_tr = _make_dc_dataset(tr[feats])
                    dc_te = _make_dc_dataset(te[feats])
                    hit_dc, dt_dc, pk_dc = _dc_failed(
                        dc_checks.FeatureDrift().add_condition_drift_score_less_than(),
                        dc_tr,
                        dc_te,
                    )
                    rec["deepchecks_time_s"] += dt_dc
                    rec["deepchecks_peak_mb"] = max(rec["deepchecks_peak_mb"], pk_dc)
                    if hit_dc:
                        rec["deepchecks_hits"] += 1

                    ev = _evidently_drift(tr[feats], te[feats])
                    rec["evidently_time_s"] += ev["elapsed_s"]
                    rec["evidently_peak_mb"] = max(rec["evidently_peak_mb"], ev["peak_mb"])
                    if ev["any_col_drifted"]:
                        rec["evidently_col_hits"] += 1
                    if ev["preset_drifted"]:
                        rec["evidently_preset_hits"] += 1

    return [
        {
            **{k: round(v, 3) if k.endswith(("_s", "_mb")) else v for k, v in rec.items()},
            "caliper_rate": round(rec["caliper_hits"] / max(rec["trials"], 1), 4),
            "deepchecks_rate": (
                round(rec["deepchecks_hits"] / max(rec["trials"], 1), 4) if rec["deepchecks_supported"] else None
            ),
            "evidently_col_rate": (
                round(rec["evidently_col_hits"] / max(rec["trials"], 1), 4) if rec["evidently_supported"] else None
            ),
            "evidently_preset_rate": (
                round(rec["evidently_preset_hits"] / max(rec["trials"], 1), 4) if rec["evidently_supported"] else None
            ),
        }
        for rec in agg.values()
    ]


def _wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total)))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _run_controlled_fp_experiments() -> dict[str, Any]:
    from deepchecks.tabular import Dataset
    from deepchecks.tabular import checks as dc_checks

    # 1. Multi-column IID drift null (10 numeric + 3 Zipf-12 categoricals, N=200, 100 trials)
    drift_trials = 100
    cal_drift_fp = 0
    dc_drift_fp = 0
    ev_col_fp = 0
    ev_preset_fp = 0
    weights = np.array([1.0 / (k + 1) ** 1.3 for k in range(12)])
    probs = weights / weights.sum()
    labels = [f"k_{k}" for k in range(12)]
    dp = DriftPolicy(fdr_alpha=0.05, max_tvd=0.20, min_samples_for_significance=30)

    for s in range(drift_trials):
        rng = np.random.default_rng(8000 + s)
        ref_d: dict[str, Any] = {f"num_{j}": rng.normal(size=200) for j in range(10)}
        cur_d: dict[str, Any] = {f"num_{j}": rng.normal(size=200) for j in range(10)}
        for c in range(3):
            ref_d[f"cat_{c}"] = rng.choice(labels, size=200, p=probs)
            cur_d[f"cat_{c}"] = rng.choice(labels, size=200, p=probs)
        ref_df, cur_df = pd.DataFrame(ref_d), pd.DataFrame(cur_d)

        if (
            run_drift(reference=ref_df, current=cur_df, policy=dp, seed=s, include_timestamp=False).summary[
                "drifted_features_count"
            ]
            > 0
        ):
            cal_drift_fp += 1
        dc_tr, dc_te = _make_dc_dataset(ref_df), _make_dc_dataset(cur_df)
        hit_dc, _, _ = _dc_failed(dc_checks.FeatureDrift().add_condition_drift_score_less_than(), dc_tr, dc_te)
        if hit_dc:
            dc_drift_fp += 1
        ev = _evidently_drift(ref_df, cur_df)
        if ev["any_col_drifted"]:
            ev_col_fp += 1
        if ev["preset_drifted"]:
            ev_preset_fp += 1

    # 2. Multi-slice subgroup null vs planted subgroup defect (50 trials N=600, plus 25 small-N N=300)
    slice_res: dict[str, Any] = {}
    slice_specs = (
        ("iid_null", 9000, 600, 50),
        ("planted_subgroup_defect", 9500, 600, 50),
        ("small_n_iid_null_n300", 9800, 300, 25),
    )
    for kind, base_seed, n_rows, slice_trials in slice_specs:
        cal_fail = 0
        dc_fail = 0
        dc_errors = 0
        pol = EvaluationPolicy(max_worst_slice_gap=0.10, min_slice_rows=40, max_slices=10, slice_bootstrap_samples=150)
        for s in range(slice_trials):
            rng = np.random.default_rng(base_seed + s)
            n = n_rows
            X = pd.DataFrame(
                {
                    "cat1": rng.choice(["c0", "c1", "c2"], size=n),
                    "cat2": rng.choice(["k0", "k1"], size=n),
                    "num1": rng.normal(size=n),
                    "num2": rng.normal(size=n),
                }
            )
            y = rng.integers(0, 2, size=n)
            err = rng.uniform(size=n) < (
                np.where(X["cat1"] == "c0", 0.36, 0.10) if kind == "planted_subgroup_defect" else 0.18
            )
            y_pred = np.where(err, 1 - y, y)
            chk, _ = evaluate_slices(X, y, y_pred, problem_type="Classification", policy=pol, seed=s)
            if chk.status == CheckStatus.FAIL:
                cal_fail += 1

            df_dc = X.copy()
            df_dc["y"] = y
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds_dc = Dataset(df_dc, label="y", cat_features=["cat1", "cat2"])
                score_series = pd.Series((y == y_pred).astype(float), index=df_dc.index)
                dummy_clf = LogisticRegression(max_iter=200).fit(X[["num1", "num2"]], y)
                try:
                    r_ws = (
                        dc_checks.WeakSegmentsPerformance(score_per_sample=score_series)
                        .add_condition_segments_relative_performance_greater_than(0.15)
                        .run(ds_dc, model=dummy_clf)
                    )
                    if not r_ws.passed_conditions():
                        dc_fail += 1
                except Exception:
                    dc_errors += 1
        dc_completed = slice_trials - dc_errors
        slice_res[kind] = {
            "trials": slice_trials,
            "n_rows": n_rows,
            "caliper_fail_count": cal_fail,
            "caliper_rate": round(cal_fail / slice_trials, 4),
            "caliper_ci95": _wilson_ci(cal_fail, slice_trials),
            "deepchecks_completed": dc_completed,
            "deepchecks_errors": dc_errors,
            "deepchecks_weak_segments_rate": round(dc_fail / dc_completed, 4) if dc_completed > 0 else None,
            "deepchecks_ci95": _wilson_ci(dc_fail, dc_completed) if dc_completed > 0 else None,
        }

    return {
        "multi_col_iid_null_drift": {
            "trials": drift_trials,
            "caliper_rate": round(cal_drift_fp / drift_trials, 4),
            "caliper_ci95": _wilson_ci(cal_drift_fp, drift_trials),
            "deepchecks_feature_drift_rate": round(dc_drift_fp / drift_trials, 4),
            "deepchecks_ci95": _wilson_ci(dc_drift_fp, drift_trials),
            "evidently_any_column_p05_rate": round(ev_col_fp / drift_trials, 4),
            "evidently_col_ci95": _wilson_ci(ev_col_fp, drift_trials),
            "evidently_preset_share50_rate": round(ev_preset_fp / drift_trials, 4),
            "evidently_preset_ci95": _wilson_ci(ev_preset_fp, drift_trials),
        },
        "subgroup_slice_evaluation": slice_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Caliper against Evidently and Deepchecks.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "results" / "external_comparison.json",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "faults", "stat"),
        default="all",
        help="Run only fault suite, only statistical experiments, or both.",
    )
    parser.add_argument("--seeds-small", type=int, default=3)
    parser.add_argument("--seeds-large", type=int, default=1)
    args = parser.parse_args(argv)

    datasets = ["parkinsons", "bank_marketing_temporal", "uci_bike_sharing", "uci_diabetes_hospitals"]
    env_info = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "caliper": _pkg_ver("caliper"),
        "evidently": _pkg_ver("evidently"),
        "deepchecks": _pkg_ver("deepchecks"),
        "numpy": _pkg_ver("numpy"),
        "pandas": _pkg_ver("pandas"),
        "scikit-learn": _pkg_ver("scikit-learn"),
    }
    if env_info["evidently"] == "not-installed" or env_info["deepchecks"] == "not-installed":
        print(f"Skipping external comparison: missing optional tools ({env_info})")
        return 0

    t0 = time.perf_counter()
    existing: dict[str, Any] = (
        json.loads(args.output_json.read_text(encoding="utf-8"))
        if args.output_json.is_file() and args.stage != "all"
        else {}
    )
    fault_table = (
        _run_fault_comparison(datasets, seeds_small=args.seeds_small, seeds_large=args.seeds_large)
        if args.stage in ("all", "faults")
        else existing.get("fault_comparison", [])
    )
    stat_experiments = (
        _run_controlled_fp_experiments()
        if args.stage in ("all", "stat")
        else existing.get("statistical_experiments", {})
    )
    payload = {
        "schema_version": "1.0",
        "environment": env_info,
        "datasets": datasets,
        "fault_comparison": fault_table,
        "statistical_experiments": stat_experiments,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
