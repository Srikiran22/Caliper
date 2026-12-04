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


@dataclass(frozen=True)
class CheckResult:
    """Structured result returned by every Caliper audit and release gate check."""

    check_id: str
    status: CheckStatus
    message: str
    metric: float | int | str | None = None
    threshold: float | int | str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.check_id, str) or not self.check_id.strip():
            raise ValueError("check_id must be a non-empty string.")
        if not isinstance(self.status, CheckStatus):
            try:
                coerced = CheckStatus(self.status)
            except ValueError as exc:
                raise ValueError(
                    f"status must be one of PASS, WARN, FAIL, SKIPPED; got {self.status!r}"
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
            "details": dict(self.details),
        }
