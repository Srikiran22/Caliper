"""Core train/test and cross-validation leakage audit checks for Caliper."""

from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from caliper.audit.contract import check_feature_contract
from caliper.audit.duplicates import (
    FINGERPRINT_VERSION,
    _canonical_row,
    check_conflicting_labels,
    check_exact_duplicate_overlap,
)
from caliper.audit.groups import check_group_leakage
from caliper.audit.proxy import check_target_proxy
from caliper.audit.report import (
    AuditReport,
    audit_to_dict,
    compute_decision,
    compute_exit_code,
    render_audit_html,
)
from caliper.audit.runner import audit_splits, run_audit
from caliper.audit.schema_checks import check_schema_novelty
from caliper.audit.temporal import check_temporal_leakage
from caliper.policy import AuditPolicy


class _CallableAuditModule(types.ModuleType):
    """Allow both `from caliper.audit import ...` and `caliper.audit(train, test)`."""

    def __call__(
        self,
        train: pd.DataFrame | Path | str,
        test: pd.DataFrame | Path | str,
        *,
        group_col: str | None = None,
        target_col: str | None = None,
        time_col: str | None = None,
        id_col: str | None = None,
        folds_col: str | None = None,
        prediction_time_col: str | None = None,
        label_end_col: str | None = None,
        feature_cols: Sequence[str] | None = None,
        forbidden_columns: Sequence[str] | None = None,
        max_overlap_rate: float | None = None,
        max_conflicting_label_rows: int | None = None,
        max_shared_groups: int | None = None,
        max_future_leak_rows: int | None = None,
        min_time_gap: str | float | int | None = None,
        normalize_strings: bool = False,
        policy: AuditPolicy | Path | str | None = None,
        include_timestamp: bool = True,
    ) -> AuditReport:
        return audit_splits(
            train,
            test,
            group_col=group_col,
            target_col=target_col,
            time_col=time_col,
            id_col=id_col,
            folds_col=folds_col,
            prediction_time_col=prediction_time_col,
            label_end_col=label_end_col,
            feature_cols=feature_cols,
            forbidden_columns=forbidden_columns,
            max_overlap_rate=max_overlap_rate,
            max_conflicting_label_rows=max_conflicting_label_rows,
            max_shared_groups=max_shared_groups,
            max_future_leak_rows=max_future_leak_rows,
            min_time_gap=min_time_gap,
            normalize_strings=normalize_strings,
            policy=policy,
            include_timestamp=include_timestamp,
        )


sys.modules[__name__].__class__ = _CallableAuditModule

__all__ = [
    "AuditReport",
    "FINGERPRINT_VERSION",
    "_canonical_row",
    "audit_splits",
    "audit_to_dict",
    "check_conflicting_labels",
    "check_exact_duplicate_overlap",
    "check_feature_contract",
    "check_group_leakage",
    "check_schema_novelty",
    "check_target_proxy",
    "check_temporal_leakage",
    "compute_decision",
    "compute_exit_code",
    "render_audit_html",
    "run_audit",
]
