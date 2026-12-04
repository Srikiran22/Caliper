"""Caliper: validation and release-gate auditing for tabular ML."""

from __future__ import annotations

from caliper.audit import (
    audit_to_dict,
    check_exact_duplicate_overlap,
    check_group_leakage,
    check_temporal_leakage,
    compute_exit_code,
    run_audit,
)
from caliper.policy import AuditPolicy, load_policy
from caliper.results import CheckResult, CheckStatus

__all__ = [
    "AuditPolicy",
    "CheckResult",
    "CheckStatus",
    "audit_to_dict",
    "check_exact_duplicate_overlap",
    "check_group_leakage",
    "check_temporal_leakage",
    "compute_exit_code",
    "load_policy",
    "run_audit",
]
