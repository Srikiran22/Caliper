"""Numeric drift statistics: KS tests, Benjamini-Hochberg FDR, and IQR-normalized Wasserstein-1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats


def is_numeric_series(series: pd.Series) -> bool:
    """Return True for numeric non-boolean pandas Series."""
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def finite_numeric_array(series: pd.Series) -> np.ndarray[Any, Any]:
    """Extract finite numeric float64 values from a Series."""
    if not is_numeric_series(series):
        return np.asarray([], dtype=float)
    numeric = np.asarray(pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float), dtype=float)
    return np.asarray(numeric[np.isfinite(numeric)], dtype=float)


def numeric_mean(series: pd.Series) -> float | None:
    """Mean over finite numeric values, or None when unavailable."""
    vals = finite_numeric_array(series)
    return float(np.mean(vals)) if len(vals) > 0 else None


def numeric_std(series: pd.Series) -> float | None:
    """Sample standard deviation (ddof=1) over finite numeric values."""
    vals = finite_numeric_array(series)
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else None


def numeric_iqr(values: np.ndarray) -> float | None:
    """Interquartile range (Q3 - Q1) for finite numeric values."""
    if len(values) == 0:
        return None
    q25, q75 = np.percentile(values, [25.0, 75.0])
    iqr = float(q75 - q25)
    return iqr if math.isfinite(iqr) else None


def benjamini_hochberg_correction(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values (q-values) in [0.0, 1.0]."""
    validated: list[float] = []
    for idx, raw_p in enumerate(p_values):
        if isinstance(raw_p, bool):
            raise ValueError(f"Invalid boolean p-value at index {idx}: {raw_p!r}.")
        val = float(raw_p)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"p-value at index {idx} must be finite and within [0.0, 1.0], got {raw_p!r}.")
        validated.append(val)

    n = len(validated)
    if n == 0:
        return []
    indexed = sorted(enumerate(validated), key=lambda x: x[1])
    q_values = [0.0] * n
    min_q = 1.0
    for rank, (orig_idx, p) in reversed(list(enumerate(indexed, 1))):
        q = min(1.0, (n / rank) * p)
        min_q = min(min_q, q)
        q_values[orig_idx] = float(min_q)
    return q_values


def compute_ks_two_sample(ref_values: np.ndarray, cur_values: np.ndarray) -> tuple[float, float] | None:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    if len(ref_values) == 0 or len(cur_values) == 0:
        return None
    res = stats.ks_2samp(ref_values, cur_values)
    return float(res.statistic), float(res.pvalue)


def compute_ks_against_profile(
    quantile_grid: Sequence[float] | np.ndarray[Any, Any],
    ref_count: int,
    cur_values: np.ndarray[Any, Any],
) -> tuple[float, float] | None:
    """Approximate two-sample KS statistic and p-value using stored reference quantiles."""
    if ref_count <= 0 or len(quantile_grid) < 2 or len(cur_values) == 0:
        return None
    q_arr = np.sort(np.asarray(quantile_grid, dtype=float))
    c_arr = np.sort(np.asarray(cur_values, dtype=float))
    eval_points = np.unique(np.concatenate([q_arr, c_arr]))
    cdf_ref = np.searchsorted(q_arr, eval_points, side="right") / len(q_arr)
    cdf_cur = np.searchsorted(c_arr, eval_points, side="right") / len(c_arr)
    ks_stat = float(np.max(np.abs(cdf_ref - cdf_cur)))

    n1 = float(ref_count)
    n2 = float(len(c_arr))
    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = max((en + 0.12 + 0.11 / max(en, 1.0)) * ks_stat, 0.0)
    pval = float(min(1.0, max(0.0, stats.kstwobign.sf(lam))))
    return ks_stat, pval


def compute_wasserstein_iqr(
    ref_values: np.ndarray,
    cur_values: np.ndarray,
    *,
    ref_iqr: float | None = None,
    ref_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Wasserstein-1 distance and IQR-normalized effect size.

    If the reference IQR is 0 or undefined, ``wasserstein_normalized`` is None
    and ``wasserstein_norm_status`` is ``"undefined"`` (never divides by epsilon).
    """
    if len(ref_values) == 0 or len(cur_values) == 0:
        return {
            "wasserstein_distance": None,
            "reference_iqr": ref_iqr,
            "wasserstein_normalized": None,
            "wasserstein_norm_status": "undefined",
        }
    w_dist = float(stats.wasserstein_distance(ref_values, cur_values, u_weights=ref_weights))
    iqr = ref_iqr if ref_iqr is not None else numeric_iqr(ref_values)
    if iqr is None or not math.isfinite(iqr) or iqr <= 0.0:
        return {
            "wasserstein_distance": round(w_dist, 6),
            "reference_iqr": round(float(iqr), 6) if iqr is not None and math.isfinite(iqr) else None,
            "wasserstein_normalized": None,
            "wasserstein_norm_status": "undefined",
        }
    return {
        "wasserstein_distance": round(w_dist, 6),
        "reference_iqr": round(float(iqr), 6),
        "wasserstein_normalized": round(float(w_dist / iqr), 6),
        "wasserstein_norm_status": "ok",
    }
