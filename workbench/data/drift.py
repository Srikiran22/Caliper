"""Workbench dataset comparison and drift summary rows."""

# Dataset-comparison math, extracted from the Compare page so it can be
# tested without Streamlit. All thresholds live here.

import json
from typing import Any

import numpy as np
import pandas as pd

from caliper.drift import (
    benjamini_hochberg_correction,
    compute_ks_two_sample,
    compute_tvd_and_novelty,
    finite_numeric_array,
    schema_diff,
)
from caliper.drift.numeric import is_numeric_series as _is_numeric_series
from caliper.drift.numeric import numeric_mean as _numeric_mean
from caliper.drift.numeric import numeric_std as _numeric_std
from workbench.config.logging import get_logger, timed_operation
from workbench.data.sampling import sample_for_analysis

__all__ = [
    "COMPARE_MAX_ANALYSIS_ROWS",
    "MEAN_DRIFT_PCT",
    "MISSINGNESS_DRIFT_PCT",
    "_is_numeric_series",
    "_numeric_mean",
    "_numeric_std",
    "benjamini_hochberg_correction",
    "column_drift_rows",
    "schema_diff",
]

logger = get_logger("Compare")

MISSINGNESS_DRIFT_PCT = 10.0
MEAN_DRIFT_PCT = 10.0
COMPARE_MAX_ANALYSIS_ROWS = 50_000


def _missing_pct(series):
    return series.isnull().mean() * 100


def _safe_nunique(series):
    """Safe nunique that handles in-memory unhashable objects (lists/dicts/sets/ndarrays)
    via deterministic serialization fallback, preserving accurate uniqueness counts."""
    try:
        return int(series.nunique(dropna=True))
    except TypeError:

        def _to_hashable(val):
            if val is None:
                return None
            if isinstance(val, np.ndarray):
                val = val.tolist()
            else:
                try:
                    if pd.isna(val):
                        return None
                except (ValueError, TypeError):
                    pass
            if isinstance(val, (list, dict, set)):
                try:
                    return json.dumps(val, sort_keys=True)
                except Exception:
                    return str(val)
            return str(val)

        return int(series.dropna().map(_to_hashable).nunique())


def _column_drift_entry(col: str, sa: pd.Series, sb: pd.Series) -> tuple[dict[str, Any], tuple[float, float] | None]:
    dtype_match = str(sa.dtype) == str(sb.dtype)
    miss_a, miss_b = _missing_pct(sa), _missing_pct(sb)
    mean_a, mean_b = _numeric_mean(sa), _numeric_mean(sb)

    mean_drift: float | None = None
    is_near_zero_baseline = False
    delta_mean = (mean_b - mean_a) if (mean_a is not None and mean_b is not None) else None
    if delta_mean is not None and mean_a is not None:
        if abs(mean_a) > 1e-12:
            mean_drift = delta_mean / abs(mean_a) * 100
        else:
            is_near_zero_baseline = True

    flags: list[str] = []
    if not dtype_match:
        flags.append(f"dtype {sa.dtype}→{sb.dtype}")
    if abs(miss_b - miss_a) >= MISSINGNESS_DRIFT_PCT:
        flags.append(f"missingness Δ{miss_b - miss_a:+.1f}%")
    if mean_drift is not None and abs(mean_drift) >= MEAN_DRIFT_PCT:
        flags.append(f"mean shift {mean_drift:+.1f}%")
    elif is_near_zero_baseline and delta_mean is not None and abs(delta_mean) >= 1e-6:
        flags.append(f"mean shift Δ{delta_mean:+.3f} (baseline ≈ 0)")

    std_a, std_b = _numeric_std(sa), _numeric_std(sb)
    if (
        std_a is not None
        and std_b is not None
        and (
            (std_a > 1e-12 and ((std_b / std_a) >= 1.5 or (std_b / std_a) <= 0.67)) or (std_a <= 1e-12 and std_b > 0.01)
        )
    ):
        flags.append(f"dispersion shift (std {std_a:.2f}→{std_b:.2f})")

    ks_stat: float | None = None
    ks_pval: float | None = None
    ks_raw_pair: tuple[float, float] | None = None
    tvd_val: float | None = None

    if _is_numeric_series(sa) and _is_numeric_series(sb) and mean_a is not None and mean_b is not None:
        num_a, num_b = finite_numeric_array(sa), finite_numeric_array(sb)
        if len(num_a) >= 10 and len(num_b) >= 10:
            try:
                ks_pair = compute_ks_two_sample(num_a, num_b)
                if ks_pair is not None:
                    ks_raw_pair = ks_pair
                    ks_stat = round(ks_pair[0], 4)
                    ks_pval = round(ks_pair[1], 4)
            except Exception as exc:
                logger.debug("suppressed error in %s: %s", "column_drift_rows", exc)
    else:
        cat_a, cat_b = sa.dropna().astype(str), sb.dropna().astype(str)
        if len(cat_a) >= 10 and len(cat_b) >= 10:
            try:
                tvd = compute_tvd_and_novelty(cat_a, cat_b)["tvd"]
                if tvd is not None:
                    tvd_val = round(float(tvd), 4)
                    if float(tvd) >= 0.20:
                        flags.append(f"categorical drift (TVD={tvd_val:.3f})")
            except Exception as exc:
                logger.debug("suppressed error in %s: %s", "column_drift_rows", exc)

    entry: dict[str, Any] = {
        "Column": col,
        "Dtype Match": "yes" if dtype_match else "no",
        "Missing % A": round(miss_a, 1),
        "Missing % B": round(miss_b, 1),
        "Mean A": round(mean_a, 3) if mean_a is not None else None,
        "Mean B": round(mean_b, 3) if mean_b is not None else None,
        "Mean Shift %": (
            round(mean_drift, 1)
            if mean_drift is not None
            else ("N/A (baseline ≈ 0)" if is_near_zero_baseline else None)
        ),
        "KS Stat": ks_stat,
        "KS p-val": ks_pval,
        "KS p-adj (FDR)": None,
        "Categorical TVD": tvd_val,
        "Unique A": _safe_nunique(sa),
        "Unique B": _safe_nunique(sb),
        "Flags": "; ".join(flags) if flags else "OK",
    }
    return entry, ks_raw_pair


def _apply_fdr_flags(rows: list[dict[str, Any]], ks_tests: list[tuple[int, float, float]]) -> None:
    if not ks_tests:
        return
    adj_pvals = benjamini_hochberg_correction([item[2] for item in ks_tests])
    for (r_idx, k_stat, _), adj_p in zip(ks_tests, adj_pvals):
        rows[r_idx]["KS p-adj (FDR)"] = round(adj_p, 4)
        if adj_p >= 0.05:
            continue
        flag_list = [f for f in rows[r_idx]["Flags"].split("; ") if f != "OK"]
        p_label = f"p_adj={adj_p:.4f}" if len(ks_tests) > 1 else f"p={adj_p:.4f}"
        flag_list.append(f"distribution drift (KS stat={k_stat:.3f}, {p_label})")
        rows[r_idx]["Flags"] = "; ".join(flag_list)


def column_drift_rows(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    max_rows: int = COMPARE_MAX_ANALYSIS_ROWS,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Per-column summary metric shift records for every column the datasets share.

    Mean shift is relative: (mean_b - mean_a) / |mean_a| * 100 for non-zero baselines.
    For near-zero |mean_a| (<= 1e-12), relative percentage is undefined (N/A) and
    the shift is reported as an absolute delta to avoid mathematically misleading
    percentages. Categorical-only columns simply get no mean fields.
    A column is flagged when dtype changes, missingness moves by >= 10 points, or
    the mean shifts by >= 10 percent (or notable absolute delta for near-zero baselines).
    """
    common, _, _ = schema_diff(df_a, df_b)
    with timed_operation(logger, "drift_audit", common_cols=len(common)) as op_fields:
        sample_a, _, _ = sample_for_analysis(df_a, max_rows=max_rows, random_state=random_state)
        sample_b, _, _ = sample_for_analysis(df_b, max_rows=max_rows, random_state=random_state)
        if sample_a is None or sample_b is None:
            return []
        df_a_clean = sample_a.copy()
        df_b_clean = sample_b.copy()
        df_a_clean.columns = [str(c) for c in df_a.columns]
        df_b_clean.columns = [str(c) for c in df_b.columns]

        rows: list[dict[str, Any]] = []
        ks_tests: list[tuple[int, float, float]] = []
        for col in common:
            sa, sb = df_a_clean[col], df_b_clean[col]
            if isinstance(sa, pd.DataFrame):
                sa = sa.iloc[:, 0]
            if isinstance(sb, pd.DataFrame):
                sb = sb.iloc[:, 0]
            entry, ks_raw_pair = _column_drift_entry(col, sa, sb)
            if ks_raw_pair is not None:
                ks_tests.append((len(rows), ks_raw_pair[0], ks_raw_pair[1]))
            rows.append(entry)

        _apply_fdr_flags(rows, ks_tests)
        op_fields["ks_tests_count"] = len(ks_tests)
        op_fields["drifted_cols_count"] = sum(1 for r in rows if r["Flags"] != "OK")
        return rows
