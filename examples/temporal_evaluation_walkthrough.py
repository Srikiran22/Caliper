"""Intermediate Example: Chronological Validation, Embargo Audits, and Temporal Optimism.

Demonstrates how naive random splitting and tight cutoffs hide delayed-label leakage
and temporal optimism in event-stream classification.

Requirements:
    Minimal core install only (`pip install .`). Uses deterministic inline synthetic data
    so zero downloads or external files are required.

Expected behavior:
    1. A naive chronological boundary without respecting delayed `label_end` fails
       `caliper.audit(..., min_time_gap="7d")` (exit_code == 1).
    2. Adding the required embargo gap passes the audit (exit_code == 0).
    3. `caliper.evaluate(..., strategy="time")` reports holdout metrics, calibration, and slice gates.
    4. `caliper.compare_splits(..., strategy="time")` reports paired optimism gap and `overlap_hac_t` CI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import caliper


def make_temporal_transactions(n_days: int = 720, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic temporal transaction panel with evolving fraud regimes."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    day_idx = np.arange(n_days, dtype=float)
    # Autocorrelated regime + time-local shock causes naive random interpolation to overfit
    regime = np.cumsum(rng.normal(0.0, 0.25, size=n_days))

    amount = np.exp(3.4 + 0.25 * np.tanh(regime) + rng.normal(0.0, 0.35, size=n_days))
    velocity = np.clip(rng.poisson(lam=np.maximum(1.5, 3.0 + np.tanh(regime))), 0, 20)
    regime_proxy = regime + rng.normal(0.0, 0.15, size=n_days)
    region = np.where((day_idx % 3) == 0, "west", np.where((day_idx % 3) == 1, "central", "east"))

    signal = 0.04 * (amount - 32.0) + 0.55 * (velocity - 3.0) + 0.45 * regime
    prob = 1.0 / (1.0 + np.exp(-signal))
    target = (rng.uniform(0.0, 1.0, size=n_days) < prob).astype(int)

    return pd.DataFrame(
        {
            "tx_id": [f"tx_{i:04d}" for i in range(n_days)],
            "event_time": dates,
            "prediction_time": dates + pd.Timedelta(hours=1),
            "label_end": dates + pd.Timedelta(days=5),
            "amount": np.round(amount, 2),
            "velocity": velocity,
            "regime_signal": np.round(regime_proxy, 3),
            "region": region,
            "fraud_flag": target,
        }
    )


def main() -> int:
    df = make_temporal_transactions()
    print(f"Dataset: {len(df)} daily transactions ({df['event_time'].min().date()} -> {df['event_time'].max().date()})")

    # 1. Tight chronological split without embargo buffer violates delayed label settlement
    train_raw, test_raw = caliper.time_holdout_split(df, time_col="event_time", test_size=0.25)
    tight_audit = caliper.audit(
        train_raw,
        test_raw,
        time_col="event_time",
        prediction_time_col="prediction_time",
        label_end_col="label_end",
        min_time_gap="7d",
        target_col="fraud_flag",
        id_col="tx_id",
        include_timestamp=False,
    )
    print(f"\n1) Unbuffered chronological split -> decision={tight_audit.decision} (exit_code={tight_audit.exit_code})")
    for chk in tight_audit.results:
        if chk.check_id == "temporal_leakage":
            print(f"   [{chk.status.value}] {chk.message}")

    # 2. Enforce clean 7-day embargo before test window start
    embargo_cutoff = test_raw["event_time"].min() - pd.Timedelta(days=7)
    train_embargoed = train_raw.loc[train_raw["label_end"] < embargo_cutoff].reset_index(drop=True)
    clean_audit = caliper.audit(
        train_embargoed,
        test_raw,
        time_col="event_time",
        prediction_time_col="prediction_time",
        label_end_col="label_end",
        min_time_gap="7d",
        target_col="fraud_flag",
        id_col="tx_id",
        include_timestamp=False,
    )
    print(
        f"\n2) 7-day embargoed split (train={len(train_embargoed)}, test={len(test_raw)}) -> decision={clean_audit.decision} (exit_code={clean_audit.exit_code})"
    )
    if not clean_audit.passed:
        raise RuntimeError(f"Expected embargoed split to pass: {clean_audit.to_json()}")

    # 3. Run chronological evaluation with quantile ECE and explicit slice auditing
    eval_policy = caliper.EvaluationPolicy(
        metric="roc_auc",
        calibration_method="sigmoid",
        calibration_binning="quantile",
        calibration_bins=5,
        max_ece=0.12,
        min_calibration_positives=10,
        min_slice_rows=35,
        slice_cols=("region",),
        slice_metric="balanced_accuracy",
        max_worst_slice_gap=0.25,
    )
    eval_report = caliper.evaluate(
        df,
        target_col="fraud_flag",
        strategy="time",
        time_col="event_time",
        id_col="tx_id",
        exclude_cols=("prediction_time", "label_end"),
        model="logistic_regression",
        n_splits=5,
        seed=42,
        policy=eval_policy,
        include_timestamp=False,
    )
    cal_holdout = eval_report.calibration.get("holdout", {})
    print(
        f"\n3) Chronological evaluate -> decision={eval_report.decision}, "
        f"holdout_roc_auc={eval_report.metrics.get('roc_auc')}, "
        f"uniform_ece={cal_holdout.get('uniform_ece')}, "
        f"adaptive_ece={cal_holdout.get('adaptive_ece')}"
    )

    # 4. Quantify naive vs. chronological optimism via equal-pool overlap_hac_t CIs
    cmp_report = caliper.compare_splits(
        df,
        target_col="fraud_flag",
        time_col="event_time",
        id_col="tx_id",
        exclude_cols=("prediction_time", "label_end"),
        strategy="time",
        model="random_forest",
        metric="roc_auc",
        n_repeats=6,
        seed=42,
        include_timestamp=False,
    )
    print(
        f"\n4) Optimism gap (time) -> naive={cmp_report.naive_mean}, safe={cmp_report.safe_mean}, "
        f"gap={cmp_report.optimism_gap_mean}, ci_method={cmp_report.ci_method}, "
        f"CI=[{cmp_report.ci_low}, {cmp_report.ci_high}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
