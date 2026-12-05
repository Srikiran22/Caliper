"""Categorical drift statistics: Total Variation Distance and unseen-category rates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd


def compute_tvd_and_novelty(
    ref_source: pd.Series | Mapping[str, float],
    cur_series: pd.Series,
    *,
    ref_probs_already: bool = False,
) -> dict[str, Any]:
    """Compute categorical Total Variation Distance and unseen category rate."""
    cur_non_null = cur_series.dropna().astype(str)
    cur_total = int(len(cur_non_null))

    if isinstance(ref_source, Mapping):
        if ref_probs_already:
            p_ref = pd.Series(
                {str(k): float(v) for k, v in ref_source.items()},
                dtype=float,
            )
        else:
            counts = pd.Series({str(k): float(v) for k, v in ref_source.items()}, dtype=float)
            total = float(counts.sum())
            p_ref = counts / total if total > 0 else counts
    else:
        ref_non_null = ref_source.dropna().astype(str)
        p_ref = ref_non_null.value_counts(normalize=True)

    if cur_total == 0 or len(p_ref) == 0:
        return {
            "tvd": None,
            "unseen_category_count": 0,
            "unseen_category_rate": 0.0,
            "unseen_categories": [],
        }

    p_cur = cur_non_null.value_counts(normalize=True)
    all_cats = p_ref.index.union(p_cur.index)
    tvd = float(0.5 * (p_ref.reindex(all_cats, fill_value=0.0) - p_cur.reindex(all_cats, fill_value=0.0)).abs().sum())

    ref_vocab = {str(k) for k in p_ref.index}
    cur_values = cur_non_null.to_numpy()
    unseen_mask = [val not in ref_vocab for val in cur_values]
    unseen_rows = int(sum(unseen_mask))
    unseen_cats = sorted({str(val) for val, flag in zip(cur_values, unseen_mask) if flag})

    return {
        "tvd": round(tvd, 6),
        "unseen_category_count": len(unseen_cats),
        "unseen_category_rate": round(unseen_rows / cur_total, 6),
        "unseen_categories": unseen_cats[:25],
    }
