"""Fault-injection benchmark measuring Caliper audit detection recall and false-alarm rate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from caliper import CheckStatus, compute_exit_code, run_audit

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "examples" / "data" / "parkinsons.csv"


def _add_clean_temporal_index(df: pd.DataFrame) -> pd.DataFrame:
    """Attach monotonic recording timestamps for fault-injection time-leakage evaluation."""
    out = df.copy().reset_index(drop=True)
    # Assign strictly non-decreasing timestamps grouped cleanly or sequentially by split blocks
    out["recorded_at"] = pd.date_range("2025-01-01", periods=len(out), freq="h").astype(str)
    return out


def _inject_temporal_fault(
    ts_train: pd.DataFrame,
    ts_test: pd.DataFrame,
    *,
    rng: np.random.RandomState,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Move distinct future rows from ts_test into ts_train without creating duplicates."""
    move_count = min(2, max(1, len(ts_test) - 1))
    move_positions = set(rng.choice(len(ts_test), size=move_count, replace=False).tolist())
    keep_mask = [i not in move_positions for i in range(len(ts_test))]
    moved_rows = ts_test.iloc[sorted(move_positions)].copy()
    remaining_test = ts_test.loc[keep_mask].copy().reset_index(drop=True)
    leaked_train = pd.concat([ts_train, moved_rows], ignore_index=True)
    return leaked_train, remaining_test


def run_fault_injection_benchmark(
    n_trials: int = 20,
    data_path: Path = DEFAULT_DATA_PATH,
) -> dict[str, Any]:
    """Inject duplicate overlap, group overlap, and future rows into real UCI Parkinsons splits."""
    base_df = pd.read_csv(data_path)
    feature_cols = [c for c in base_df.columns if c not in {"name", "subject_id", "status"}]

    clean_false_alarms = 0
    dup_detected = 0
    grp_detected = 0
    time_detected = 0

    for seed in range(n_trials):
        rng = np.random.RandomState(seed)

        # 1. Clean baseline split: grouped + temporally ordered (no faults injected)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        g_tr_idx, g_te_idx = next(gss.split(base_df[feature_cols], base_df["status"], base_df["subject_id"]))
        clean_train = base_df.iloc[g_tr_idx].copy().reset_index(drop=True)
        clean_test = base_df.iloc[g_te_idx].copy().reset_index(drop=True)
        clean_train["recorded_at"] = pd.date_range("2025-01-01", periods=len(clean_train), freq="h").astype(str)
        clean_test["recorded_at"] = pd.date_range("2025-06-01", periods=len(clean_test), freq="h").astype(str)

        clean_results = run_audit(
            clean_train,
            clean_test,
            group_col="subject_id",
            target_col="status",
            time_col="recorded_at",
            feature_cols=feature_cols,
        )
        if compute_exit_code(clean_results) != 0:
            clean_false_alarms += 1

        # 2. Fault A: Exact duplicate rows injected from clean_train into clean_test
        dup_rows = clean_train.iloc[rng.choice(len(clean_train), size=min(3, len(clean_train)), replace=False)]
        dup_test = pd.concat([clean_test, dup_rows], ignore_index=True)
        dup_res = {
            r.check_id: r
            for r in run_audit(
                clean_train,
                dup_test,
                target_col="status",
                feature_cols=feature_cols,
            )
        }
        if dup_res["exact_duplicate_overlap"].status == CheckStatus.FAIL:
            dup_detected += 1

        # 3. Fault B: Group leakage injected via row-level stratified random split
        rand_tr, rand_te = train_test_split(
            base_df,
            test_size=0.25,
            stratify=base_df["status"],
            random_state=seed,
        )
        grp_res = {
            r.check_id: r
            for r in run_audit(
                rand_tr,
                rand_te,
                group_col="subject_id",
                target_col="status",
                feature_cols=feature_cols,
            )
        }
        if grp_res["group_leakage"].status == CheckStatus.FAIL:
            grp_detected += 1

        # 4. Fault C: Future rows moved into chronological training split (no duplicate overlap)
        ts_df = _add_clean_temporal_index(base_df)
        split_at = int(len(ts_df) * 0.75)
        ts_train = ts_df.iloc[:split_at].copy().reset_index(drop=True)
        ts_test = ts_df.iloc[split_at:].copy().reset_index(drop=True)
        ts_train_leaked, ts_test_clean = _inject_temporal_fault(ts_train, ts_test, rng=rng)
        time_res = {
            r.check_id: r
            for r in run_audit(
                ts_train_leaked,
                ts_test_clean,
                target_col="status",
                time_col="recorded_at",
                feature_cols=feature_cols,
            )
        }
        if time_res["temporal_leakage"].status == CheckStatus.FAIL:
            time_detected += 1

    return {
        "dataset": "UCI Oxford Parkinsons (195 rows, 32 subjects)",
        "trials_per_fault": n_trials,
        "false_alarm_rate": round(clean_false_alarms / n_trials, 4),
        "false_alarms": clean_false_alarms,
        "recall_exact_duplicate_overlap": round(dup_detected / n_trials, 4),
        "recall_group_leakage": round(grp_detected / n_trials, 4),
        "recall_temporal_leakage": round(time_detected / n_trials, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fault-injection evaluation for Caliper audit gates.")
    parser.add_argument("--trials", type=int, default=20, help="Number of randomized trials per check.")
    args = parser.parse_args()
    report = run_fault_injection_benchmark(n_trials=args.trials)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
