"""Caliper: validation and release-gate auditing for tabular ML."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd

    __version__: str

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
    _EXPORT_MAP: dict[str, tuple[str, str | None]] = {
        "AuditReport": ("caliper.audit", "AuditReport"),
        "audit": ("caliper.audit", None),
        "audit_splits": ("caliper.audit", "audit_splits"),
        "audit_to_dict": ("caliper.audit", "audit_to_dict"),
        "check_conflicting_labels": ("caliper.audit", "check_conflicting_labels"),
        "check_exact_duplicate_overlap": ("caliper.audit", "check_exact_duplicate_overlap"),
        "check_feature_contract": ("caliper.audit", "check_feature_contract"),
        "check_group_leakage": ("caliper.audit", "check_group_leakage"),
        "check_schema_novelty": ("caliper.audit", "check_schema_novelty"),
        "check_target_proxy": ("caliper.audit", "check_target_proxy"),
        "check_temporal_leakage": ("caliper.audit", "check_temporal_leakage"),
        "compute_decision": ("caliper.audit", "compute_decision"),
        "compute_exit_code": ("caliper.audit", "compute_exit_code"),
        "render_audit_html": ("caliper.audit", "render_audit_html"),
        "run_audit": ("caliper.audit", "run_audit"),
        "BundleVerificationError": ("caliper.bundle", "BundleVerificationError"),
        "TrustedKeyEntry": ("caliper.bundle", "TrustedKeyEntry"),
        "VerifyReport": ("caliper.bundle", "VerifyReport"),
        "add_key_to_keyring": ("caliper.bundle", "add_key_to_keyring"),
        "assert_verified_bundle": ("caliper.bundle", "assert_verified_bundle"),
        "build_manifest_payload": ("caliper.bundle", "build_manifest_payload"),
        "build_model_card": ("caliper.bundle", "build_model_card"),
        "canonical_json_bytes": ("caliper.bundle", "canonical_json_bytes"),
        "generate_ed25519_keypair": ("caliper.bundle", "generate_ed25519_keypair"),
        "load_keyring": ("caliper.bundle", "load_keyring"),
        "load_model": ("caliper.bundle", "load_model"),
        "package_bundle": ("caliper.bundle", "package_bundle"),
        "verify_bundle": ("caliper.bundle", "verify_bundle"),
        "DriftProfile": ("caliper.drift", "DriftProfile"),
        "DriftReport": ("caliper.drift", "DriftReport"),
        "benjamini_hochberg_correction": ("caliper.drift", "benjamini_hochberg_correction"),
        "build_reference_profile": ("caliper.drift", "build_reference_profile"),
        "compute_tvd_and_novelty": ("caliper.drift", "compute_tvd_and_novelty"),
        "compute_wasserstein_iqr": ("caliper.drift", "compute_wasserstein_iqr"),
        "drift": ("caliper.drift", "run_drift"),
        "load_reference_profile": ("caliper.drift", "load_reference_profile"),
        "run_drift": ("caliper.drift", "run_drift"),
        "save_reference_profile": ("caliper.drift", "save_reference_profile"),
        "schema_diff": ("caliper.drift", "schema_diff"),
        "CompareSplitsReport": ("caliper.evaluation", "CompareSplitsReport"),
        "EvaluationReport": ("caliper.evaluation", "EvaluationReport"),
        "compare_splits": ("caliper.evaluation", "compare_splits"),
        "compute_calibration_metrics": ("caliper.evaluation", "compute_calibration_metrics"),
        "evaluate": ("caliper.evaluation", "evaluate"),
        "evaluate_slices": ("caliper.evaluation", "evaluate_slices"),
        "AuditPolicy": ("caliper.policy", "AuditPolicy"),
        "DriftPolicy": ("caliper.policy", "DriftPolicy"),
        "EvaluationPolicy": ("caliper.policy", "EvaluationPolicy"),
        "ReleasePolicy": ("caliper.policy", "ReleasePolicy"),
        "load_drift_policy": ("caliper.policy", "load_drift_policy"),
        "load_evaluation_policy": ("caliper.policy", "load_evaluation_policy"),
        "load_policy": ("caliper.policy", "load_policy"),
        "load_release_policy": ("caliper.policy", "load_release_policy"),
        "ReleaseDecisionReport": ("caliper.release", "ReleaseDecisionReport"),
        "release_check": ("caliper.release", "release_check"),
        "CheckResult": ("caliper.results", "CheckResult"),
        "CheckStatus": ("caliper.results", "CheckStatus"),
        "CrossFitResult": ("caliper.splitting", "CrossFitResult"),
        "build_cv_splits": ("caliper.splitting", "build_cv_splits"),
        "collect_oof_predictions": ("caliper.splitting", "collect_oof_predictions"),
        "group_holdout_split": ("caliper.splitting", "group_holdout_split"),
        "group_kfold_split": ("caliper.splitting", "group_kfold_split"),
        "stratified_group_kfold_split": ("caliper.splitting", "stratified_group_kfold_split"),
        "time_holdout_split": ("caliper.splitting", "time_holdout_split"),
    }

    def __getattr__(name: str) -> Any:
        if name == "__version__":
            from caliper.fingerprint import get_caliper_version

            ver = get_caliper_version()
            globals()["__version__"] = ver
            return ver
        target = _EXPORT_MAP.get(name)
        if target is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        mod_name, attr_name = target
        module = importlib.import_module(mod_name)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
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
