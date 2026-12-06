"""Categorical drift statistics: Total Variation Distance and unseen-category rates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def compute_tvd_and_novelty(
    ref_source: pd.Series | Mapping[str, float],
    cur_series: pd.Series,
    *,
    ref_probs_already: bool = False,
    ref_count: int | None = None,
) -> dict[str, Any]:
    """Compute categorical Total Variation Distance, Pearson homogeneity p-value, and novelty."""
    cur_non_null = cur_series.dropna().astype(str)
    cur_total = int(len(cur_non_null))
    ref_counts_series: pd.Series | None = None

    if isinstance(ref_source, Mapping):
        if ref_probs_already:
            p_ref = pd.Series(
                {str(k): float(v) for k, v in ref_source.items()},
                dtype=float,
            )
            if ref_count is not None and ref_count > 0:
                ref_counts_series = p_ref * float(ref_count)
        else:
            counts = pd.Series({str(k): float(v) for k, v in ref_source.items()}, dtype=float)
            total = float(counts.sum())
            p_ref = counts / total if total > 0 else counts
            ref_counts_series = counts
    else:
        ref_non_null = ref_source.dropna().astype(str)
        ref_counts_series = ref_non_null.value_counts().astype(float)
        p_ref = ref_non_null.value_counts(normalize=True)

    if cur_total == 0 or len(p_ref) == 0:
        return {
            "tvd": None,
            "tvd_pvalue": None,
            "unseen_category_count": 0,
            "unseen_category_rate": 0.0,
            "unseen_category_rows": 0,
            "unseen_categories": [],
            "ref_good_turing_unseen_mass": 0.0,
        }

    cur_counts_series = cur_non_null.value_counts().astype(float)
    p_cur = cur_counts_series / float(cur_total)
    all_cats = p_ref.index.union(p_cur.index)
    tvd = float(0.5 * (p_ref.reindex(all_cats, fill_value=0.0) - p_cur.reindex(all_cats, fill_value=0.0)).abs().sum())

    tvd_pvalue: float | None = None
    if ref_counts_series is not None and float(ref_counts_series.sum()) > 0.0:
        c_ref = ref_counts_series.reindex(all_cats, fill_value=0.0).to_numpy(dtype=float)
        c_cur = cur_counts_series.reindex(all_cats, fill_value=0.0).to_numpy(dtype=float)
        valid_cols = (c_ref + c_cur) > 0.0
        if int(valid_cols.sum()) >= 2:
            table = np.vstack([c_ref[valid_cols], c_cur[valid_cols]])
            _, pval, _, _ = stats.chi2_contingency(table, correction=False)
            tvd_pvalue = round(float(pval), 6)

    ref_vocab = {str(k) for k in p_ref.index}
    cur_values = cur_non_null.to_numpy()
    unseen_mask = [val not in ref_vocab for val in cur_values]
    unseen_rows = int(sum(unseen_mask))
    unseen_cats = sorted({str(val) for val, flag in zip(cur_values, unseen_mask) if flag})

    gt_unseen_mass = 0.0
    if ref_counts_series is not None:
        ref_sum = float(ref_counts_series.sum())
        if ref_sum > 0.0:
            singleton_count = int(np.sum(np.isclose(ref_counts_series.to_numpy(dtype=float), 1.0, atol=0.5)))
            gt_unseen_mass = float(singleton_count / ref_sum)

    return {
        "tvd": round(tvd, 6),
        "tvd_pvalue": tvd_pvalue,
        "unseen_category_count": len(unseen_cats),
        "unseen_category_rate": round(unseen_rows / cur_total, 6),
        "unseen_category_rows": unseen_rows,
        "unseen_categories": unseen_cats[:25],
        "ref_good_turing_unseen_mass": round(gt_unseen_mass, 6),
    }
