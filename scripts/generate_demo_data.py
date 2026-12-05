#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for Caliper demos and drift checks.

Produces a clean baseline training CSV and a synthetically drifted inference CSV
with controlled numeric covariate shifts (detectable via KS + BH-FDR),
categorical distribution shifts (detectable via TVD), unshifted control columns,
and a noisy logistic binary target signal (`churned`).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from workbench.config import atomic_write  # noqa: E402
from workbench.config.logging import get_logger, run_context, timed_operation  # noqa: E402

logger = get_logger("DemoCLI")

PLAN_TIERS = ["Starter", "Pro", "Enterprise"]
PLAN_PROBS_TRAIN = np.array([0.50, 0.35, 0.15])
PLAN_PROBS_DRIFT = np.array([0.20, 0.45, 0.35])

CHANNELS = ["Organic", "Referral", "PaidSearch", "Partner"]
CHANNEL_PROBS_TRAIN = np.array([0.40, 0.25, 0.25, 0.10])
CHANNEL_PROBS_DRIFT = np.array([0.15, 0.15, 0.50, 0.20])

REGIONS = ["NA", "EU", "APAC"]
REGION_PROBS = np.array([0.50, 0.30, 0.20])


def _blend_probs(base: np.ndarray, shifted: np.ndarray, intensity: float) -> np.ndarray:
    alpha = float(np.clip(intensity, 0.0, 1.0))
    mixed = (1.0 - alpha) * base + alpha * shifted
    blended: np.ndarray = mixed / mixed.sum()
    return blended


def _validate_output_filename(filename: str) -> str:
    """Reject empty names, directory separators, and traversal tokens."""
    if not filename or Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError(f"Output filename must be a plain filename without path components: {filename!r}")
    return filename


def _simulate_cohort(
    n_rows: int,
    rng: np.random.Generator,
    id_offset: int,
    drift_intensity: float,
) -> pd.DataFrame:
    tenure = np.round(rng.gamma(shape=3.0, scale=8.0, size=n_rows).clip(1.0, 120.0), 1)
    spend = np.round(
        rng.normal(
            125.0 + 45.0 * drift_intensity,
            32.0 * (1.0 + 0.35 * drift_intensity),
            size=n_rows,
        ).clip(15.0, 600.0),
        2,
    )
    tickets = rng.poisson(1.8 + 1.4 * drift_intensity, size=n_rows)
    active_hours_raw = rng.normal(
        42.0 - 10.0 * drift_intensity,
        14.0 * (1.0 + 0.25 * drift_intensity),
        size=n_rows,
    ).clip(0.5, 140.0)
    active_hours = np.round(active_hours_raw, 1)
    api_error_rate = np.round(rng.beta(1.5, 30.0, size=n_rows), 4)

    plan_tier = rng.choice(
        PLAN_TIERS,
        size=n_rows,
        p=_blend_probs(PLAN_PROBS_TRAIN, PLAN_PROBS_DRIFT, drift_intensity),
    )
    channel = rng.choice(
        CHANNELS,
        size=n_rows,
        p=_blend_probs(CHANNEL_PROBS_TRAIN, CHANNEL_PROBS_DRIFT, drift_intensity),
    )
    region = rng.choice(REGIONS, size=n_rows, p=REGION_PROBS)

    plan_effect = np.where(plan_tier == "Starter", 0.35, np.where(plan_tier == "Enterprise", -0.45, 0.0))
    logit = (
        -1.35
        + 0.58 * tickets
        - 0.042 * active_hours
        - 0.022 * tenure
        + 0.005 * spend
        + plan_effect
        + rng.normal(0.0, 0.40, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    churned = rng.binomial(1, prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{id_offset + i:05d}" for i in range(1, n_rows + 1)],
            "account_tenure_months": tenure,
            "monthly_spend_usd": spend,
            "support_tickets_30d": tickets,
            "weekly_active_hours": active_hours,
            "api_error_rate": api_error_rate,
            "plan_tier": plan_tier,
            "acquisition_channel": channel,
            "region": region,
            "churned": churned,
        }
    )

    n_missing = max(1, int(round(0.02 * n_rows)))
    missing_idx = rng.choice(n_rows, size=n_missing, replace=False)
    df.loc[missing_idx, "weekly_active_hours"] = np.nan
    return df


def generate_demo_datasets(
    n_rows: int = 2000,
    seed: int = 42,
    drift_intensity: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic baseline training and drifted inference DataFrames."""
    if n_rows < 20:
        raise ValueError("n_rows must be at least 20.")
    if not math.isfinite(drift_intensity) or drift_intensity < 0.0:
        raise ValueError("drift_intensity must be finite and non-negative.")

    train_rng = np.random.default_rng(seed)
    drift_rng = np.random.default_rng(seed + 10_000)

    train_df = _simulate_cohort(n_rows, train_rng, id_offset=0, drift_intensity=0.0)
    drift_df = _simulate_cohort(n_rows, drift_rng, id_offset=n_rows, drift_intensity=drift_intensity)
    return train_df, drift_df


def write_demo_datasets(
    output_dir: Path | str = PROJECT_ROOT / "Datasets",
    n_rows: int = 2000,
    seed: int = 42,
    drift_intensity: float = 1.0,
    train_filename: str = "caliper_demo_train.csv",
    drift_filename: str = "caliper_demo_drifted.csv",
) -> tuple[Path, Path]:
    """Generate and atomically write the demo training and drifted CSV files."""
    out_dir = Path(output_dir)
    train_name = _validate_output_filename(train_filename)
    drift_name = _validate_output_filename(drift_filename)
    train_df, drift_df = generate_demo_datasets(n_rows=n_rows, seed=seed, drift_intensity=drift_intensity)
    train_path = out_dir / train_name
    drift_path = out_dir / drift_name
    atomic_write(train_path, train_df.to_csv(index=False), mode="w", encoding="utf-8")
    atomic_write(drift_path, drift_df.to_csv(index=False), mode="w", encoding="utf-8")
    return train_path, drift_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic baseline and drifted CSV datasets for Caliper."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "Datasets",
        help="Directory to write generated CSV files (default: Datasets/).",
    )
    parser.add_argument(
        "--train-name",
        default="caliper_demo_train.csv",
        help="Filename for baseline training CSV (default: caliper_demo_train.csv).",
    )
    parser.add_argument(
        "--drift-name",
        default="caliper_demo_drifted.csv",
        help="Filename for drifted inference CSV (default: caliper_demo_drifted.csv).",
    )
    parser.add_argument(
        "--rows",
        "-n",
        type=int,
        default=2000,
        help="Number of rows per generated dataset (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation (default: 42).",
    )
    parser.add_argument(
        "--drift-intensity",
        type=float,
        default=1.0,
        help="Synthetic drift intensity multiplier >= 0.0 (default: 1.0).",
    )
    parser.add_argument(
        "--verify-drift",
        action="store_true",
        help="Run Caliper's KS+FDR and TVD drift audit on the generated pair.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with (
        run_context("cli_demo"),
        timed_operation(
            logger,
            "generate_demo_data",
            rows=args.rows,
            seed=args.seed,
            drift_intensity=args.drift_intensity,
            verify_drift=args.verify_drift,
        ),
    ):
        t0 = time.perf_counter()
        train_path, drift_path = write_demo_datasets(
            output_dir=args.output_dir,
            n_rows=args.rows,
            seed=args.seed,
            drift_intensity=args.drift_intensity,
            train_filename=args.train_name,
            drift_filename=args.drift_name,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Generated {args.rows:,} baseline rows -> {train_path} "
            f"({train_path.stat().st_size / 1024:.1f} KB)"
        )
        print(
            f"Generated {args.rows:,} drifted rows  -> {drift_path} "
            f"({drift_path.stat().st_size / 1024:.1f} KB)"
        )
        print(f"Completed in {elapsed:.3f}s (seed={args.seed}, drift_intensity={args.drift_intensity})")

        if args.verify_drift:
            from workbench.data.drift import column_drift_rows

            train_df = pd.read_csv(train_path)
            drift_df = pd.read_csv(drift_path)
            rows = column_drift_rows(train_df, drift_df)
            print("\nDrift audit summary:")
            for row in rows:
                print(
                    f"  - {row['Column']:22s} | KS q={str(row['KS p-adj (FDR)']):>8s} | "
                    f"TVD={str(row['Categorical TVD']):>8s} | {row['Flags']}"
                )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
