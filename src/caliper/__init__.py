"""Caliper: validation and release-gate auditing for tabular ML."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from caliper.audit import (
    AuditReport,
    audit_splits,
    audit_to_dict,
    check_conflicting_labels,
    check_exact_duplicate_overlap,
    check_feature_contract,
    check_group_leakage,
    check_schema_novelty,
    check_target_proxy,
    check_temporal_leakage,
    compute_decision,
    compute_exit_code,
    render_audit_html,
    run_audit,
)
from caliper.bundle import (
    BundleVerificationError,
    TrustedKeyEntry,
    VerifyReport,
    add_key_to_keyring,
    assert_verified_bundle,
    build_manifest_payload,
    build_model_card,
    canonical_json_bytes,
    generate_ed25519_keypair,
    load_keyring,
    load_model,
    package_bundle,
    verify_bundle,
)
from caliper.drift import (
    DriftProfile,
    DriftReport,
    benjamini_hochberg_correction,
    build_reference_profile,
    compute_tvd_and_novelty,
    compute_wasserstein_iqr,
    load_reference_profile,
    run_drift,
    save_reference_profile,
    schema_diff,
)
from caliper.drift import run_drift as drift
from caliper.evaluation import (
    CompareSplitsReport,
    EvaluationReport,
    compare_splits,
    compute_calibration_metrics,
    evaluate,
    evaluate_slices,
)
from caliper.policy import (
    AuditPolicy,
    DriftPolicy,
    EvaluationPolicy,
    ReleasePolicy,
    load_drift_policy,
    load_evaluation_policy,
    load_policy,
    load_release_policy,
)
from caliper.release import ReleaseDecisionReport, release_check
from caliper.results import CheckResult, CheckStatus
from caliper.splitting import (
    CrossFitResult,
    build_cv_splits,
    collect_oof_predictions,
    group_holdout_split,
    group_kfold_split,
    stratified_group_kfold_split,
    time_holdout_split,
)

if TYPE_CHECKING:

    def audit(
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
    ) -> AuditReport: ...
else:
    from caliper import audit as audit

__all__ = [
    "AuditPolicy",
    "AuditReport",
    "BundleVerificationError",
    "CheckResult",
    "CheckStatus",
    "CompareSplitsReport",
    "CrossFitResult",
    "DriftPolicy",
    "DriftProfile",
    "DriftReport",
    "EvaluationPolicy",
    "EvaluationReport",
    "ReleaseDecisionReport",
    "ReleasePolicy",
    "TrustedKeyEntry",
    "VerifyReport",
    "add_key_to_keyring",
    "assert_verified_bundle",
    "audit",
    "audit_splits",
    "audit_to_dict",
    "benjamini_hochberg_correction",
    "build_cv_splits",
    "build_manifest_payload",
    "build_model_card",
    "build_reference_profile",
    "canonical_json_bytes",
    "check_conflicting_labels",
    "check_exact_duplicate_overlap",
    "check_feature_contract",
    "check_group_leakage",
    "check_schema_novelty",
    "check_target_proxy",
    "check_temporal_leakage",
    "collect_oof_predictions",
    "compare_splits",
    "compute_calibration_metrics",
    "compute_decision",
    "compute_exit_code",
    "compute_tvd_and_novelty",
    "compute_wasserstein_iqr",
    "drift",
    "evaluate",
    "evaluate_slices",
    "generate_ed25519_keypair",
    "group_holdout_split",
    "group_kfold_split",
    "load_drift_policy",
    "load_evaluation_policy",
    "load_keyring",
    "load_model",
    "load_policy",
    "load_reference_profile",
    "load_release_policy",
    "package_bundle",
    "release_check",
    "render_audit_html",
    "run_audit",
    "run_drift",
    "save_reference_profile",
    "schema_diff",
    "stratified_group_kfold_split",
    "time_holdout_split",
    "verify_bundle",
]
