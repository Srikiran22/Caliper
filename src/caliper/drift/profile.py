"""Reference dataset statistical profiles for reuse in headless drift checks."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from caliper.drift.numeric import finite_numeric_array, is_numeric_series, numeric_iqr
from caliper.fingerprint import schema_fingerprint


@dataclass(frozen=True)
class DriftProfile:
    """Serialized reference statistics supporting KS, Wasserstein-IQR, TVD, and schema checks."""

    schema_version: str
    dataset_rows: int
    sample_rows: int
    schema_digest: str
    columns: dict[str, dict[str, Any]] = field(default_factory=dict)
    created_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        """Serialize this reference statistical profile into a JSON-compatible dict."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dataset_rows": self.dataset_rows,
            "sample_rows": self.sample_rows,
            "schema_fingerprint": self.schema_digest,
            "columns": self.columns,
        }
        if include_timestamp:
            payload["created_at"] = self.created_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def sample_frame_bounded(
    df: pd.DataFrame,
    *,
    max_rows: int = 50_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Deterministically cap large frames to bound drift computation cost."""
    if len(df) <= max_rows:
        return df, False
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(df), size=max_rows, replace=False))
    return df.iloc[idx].reset_index(drop=True), True


def build_reference_profile(
    df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    max_sample_rows: int = 50_000,
    n_quantiles: int = 201,
    seed: int = 42,
    include_timestamp: bool = True,
) -> DriftProfile:
    """Compute a compact, serializable statistical summary profile from reference data.

    Stores quantile grids, IQR, mean/std, missingness rates, and normalized category
    frequencies (bounded to 1,000 top categories per column) so future drift audits run
    without retaining raw reference rows.

    Args:
        df: Non-empty reference DataFrame with unique column names.
        feature_cols: Optional column subset to summarize.
        max_sample_rows: Deterministic row cap applied before summarizing.
        n_quantiles: Number of quantile grid points stored for continuous numeric features.
        seed: Deterministic subsampling seed.
        include_timestamp: Include UTC ``created_at`` timestamp.

    Returns:
        Frozen :class:`DriftProfile` snapshot.

    Raises:
        ValueError: If ``df`` is empty, has duplicate columns, or misses requested columns.
    """
    if df.empty:
        raise ValueError("Cannot build reference profile from an empty DataFrame.")
    if df.columns.has_duplicates:
        dupes = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
        raise ValueError(f"Dataset contains duplicate column names: {', '.join(dupes)}")

    cols = [str(c) for c in feature_cols] if feature_cols is not None else [str(c) for c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Requested profile column(s) not found: {', '.join(missing)}")

    sampled, _ = sample_frame_bounded(df[cols], max_rows=max_sample_rows, seed=seed)
    col_stats: dict[str, dict[str, Any]] = {}

    for col in cols:
        series = sampled[col]
        miss_rate = float(series.isna().mean())
        if is_numeric_series(series):
            vals = finite_numeric_array(series)
            entry: dict[str, Any] = {
                "kind": "numeric",
                "dtype": str(series.dtype),
                "missing_rate": round(miss_rate, 6),
                "non_null_count": int(len(vals)),
                "nunique": int(series.nunique(dropna=True)),
            }
            if len(vals) > 0:
                q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                iqr = numeric_iqr(vals)
                quantiles = np.quantile(vals, np.linspace(0.0, 1.0, n_quantiles))
                entry.update(
                    {
                        "mean": round(float(np.mean(vals)), 6),
                        "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else None,
                        "q25": round(float(q25), 6),
                        "q50": round(float(q50), 6),
                        "q75": round(float(q75), 6),
                        "iqr": round(float(iqr), 6) if iqr is not None else None,
                        "min": round(float(np.min(vals)), 6),
                        "max": round(float(np.max(vals)), 6),
                        "quantile_grid": [round(float(v), 6) for v in quantiles],
                    }
                )
            else:
                entry.update(
                    {
                        "mean": None,
                        "std": None,
                        "q25": None,
                        "q50": None,
                        "q75": None,
                        "iqr": None,
                        "min": None,
                        "max": None,
                        "quantile_grid": [],
                    }
                )
            col_stats[col] = entry
        else:
            non_null = series.dropna().astype(str)
            vc = non_null.value_counts(normalize=True)
            freqs = {str(k): round(float(v), 8) for k, v in list(vc.items())[:1000]}
            col_stats[col] = {
                "kind": "categorical",
                "dtype": str(series.dtype),
                "missing_rate": round(miss_rate, 6),
                "non_null_count": int(len(non_null)),
                "nunique": int(len(vc)),
                "category_frequencies": freqs,
            }

    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )
    return DriftProfile(
        schema_version="1.0",
        dataset_rows=int(len(df)),
        sample_rows=int(len(sampled)),
        schema_digest=schema_fingerprint(sampled),
        columns=col_stats,
        created_at=gen_ts,
    )


def save_reference_profile(
    profile: DriftProfile,
    path: Path | str,
    *,
    include_timestamp: bool = True,
) -> Path:
    """Write a DriftProfile to disk as formatted UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(profile.to_dict(include_timestamp=include_timestamp), indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_reference_profile(path: Path | str) -> DriftProfile:
    """Load and validate a DriftProfile from a JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Reference profile not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in reference profile {p}: {exc}") from exc

    if not isinstance(raw, dict) or raw.get("schema_version") != "1.0" or not isinstance(raw.get("columns"), dict):
        raise ValueError(f"Unrecognized reference profile format in {p}.")

    return DriftProfile(
        schema_version=str(raw["schema_version"]),
        dataset_rows=int(raw["dataset_rows"]),
        sample_rows=int(raw["sample_rows"]),
        schema_digest=str(raw.get("schema_fingerprint", "")),
        columns=dict(raw["columns"]),
        created_at=raw.get("created_at"),
    )
