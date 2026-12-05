"""Canonical check result contract for Caliper validation and audit gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class CheckStatus(StrEnum):
    """Outcome severity for a single validation gate check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ERROR = "ERROR"


@dataclass(frozen=True)
class CheckResult:
    """Structured outcome emitted by every Caliper audit, evaluation, drift, and release check.

    Attributes:
        check_id: Stable identifier for the rule (for example ``"group_leakage"``).
        status: Severity outcome (``PASS``, ``WARN``, ``FAIL``, ``SKIPPED``,
            ``NOT_APPLICABLE``, or ``ERROR``).
        message: Human-readable diagnosis explaining why the status was emitted.
        metric: Primary observed scalar metric, if applicable.
        threshold: Policy limit compared against ``metric``, if applicable.
        check_version: Semantic contract version of this check output.
        sufficient_evidence: Whether minimum sample/column requirements were met.
        evidence: Structured sample counts, bounds, and supporting diagnostics.
        details: Actionable remediation fields (``affected_rows``, ``recommended_action``, etc.).

    Raises:
        ValueError: If ``check_id`` or ``check_version`` is empty, ``sufficient_evidence``
            is not a ``bool``, or ``status`` is not a valid :class:`CheckStatus`.
    """

    check_id: str
    status: CheckStatus
    message: str
    metric: float | int | str | None = None
    threshold: float | int | str | None = None
    check_version: str = "1"
    sufficient_evidence: bool = True
    evidence: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.check_id, str) or not self.check_id.strip():
            raise ValueError("check_id must be a non-empty string.")
        if not isinstance(self.check_version, str) or not self.check_version.strip():
            raise ValueError("check_version must be a non-empty string.")
        if not isinstance(self.sufficient_evidence, bool):
            raise ValueError("sufficient_evidence must be a boolean.")
        if not isinstance(self.status, CheckStatus):
            try:
                coerced = CheckStatus(self.status)
            except ValueError as exc:
                allowed = ", ".join(s.value for s in CheckStatus)
                raise ValueError(
                    f"status must be one of {allowed}; got {self.status!r}"
                ) from exc
            object.__setattr__(self, "status", coerced)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this check result into a JSON-compatible dictionary."""
        return {
            "check_id": self.check_id,
            "status": self.status.value,
            "message": self.message,
            "metric": self.metric,
            "threshold": self.threshold,
            "check_version": self.check_version,
            "sufficient_evidence": self.sufficient_evidence,
            "evidence": dict(self.evidence),
            "details": dict(self.details),
        }
