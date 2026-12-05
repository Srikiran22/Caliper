"""Explicit feature-contract check forbidding post-outcome/excluded columns."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from caliper.audit.validation import _validate_split_frames
from caliper.results import CheckResult, CheckStatus


def check_feature_contract(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    folds_col: str | None = None,
    feature_cols: Sequence[str] | None = None,
    forbidden_columns: Sequence[str] = (),
) -> CheckResult:
    """Fail when any declared forbidden/post-outcome column remains in the feature set."""
    common_cols = _validate_split_frames(train_df, test_df, target_col=target_col)
    forbidden_set = {c for c in forbidden_columns if isinstance(c, str) and c.strip()}
    if not forbidden_set:
        return CheckResult(
            check_id="feature_contract",
            status=CheckStatus.NOT_APPLICABLE,
            message="Feature contract check not applicable: no forbidden/excluded columns declared.",
            metric=None,
            threshold=0,
            sufficient_evidence=True,
            evidence={"train_rows": len(train_df), "test_rows": len(test_df)},
        )

    metadata_cols = {c for c in (target_col, group_col, time_col, id_col, folds_col) if c is not None}
    if feature_cols is not None:
        active_features = list(feature_cols)
    else:
        all_present = list(dict.fromkeys([*train_df.columns, *test_df.columns]))
        active_features = [c for c in all_present if c not in metadata_cols]
        if not active_features:
            active_features = [c for c in common_cols if c not in metadata_cols]

    violating = sorted(set(active_features) & forbidden_set)
    failed = len(violating) > 0
    status = CheckStatus.FAIL if failed else CheckStatus.PASS
    message = (
        f"Feature contract violation: forbidden/post-outcome column(s) present: {', '.join(violating)}."
        if failed
        else f"Feature contract satisfied ({len(forbidden_set)} forbidden column(s) absent)."
    )
    contract_details: dict[str, Any] = {
        "violating_columns": violating,
        "affected_columns": violating,
        "affected_count": len(violating),
        "declared_forbidden": sorted(forbidden_set),
    }
    if failed:
        contract_details["recommended_action"] = (
            f"Drop forbidden post-outcome column(s) ({', '.join(violating)}) from model features before training and re-run caliper audit."
        )
    return CheckResult(
        check_id="feature_contract",
        status=status,
        message=message,
        metric=len(violating),
        threshold=0,
        sufficient_evidence=True,
        evidence={
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "checked_features": len(active_features),
            "declared_forbidden": sorted(forbidden_set),
        },
        details=contract_details,
    )
