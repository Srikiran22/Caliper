"""Policy configuration loader (`caliper.toml`) for Caliper validation gates."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ALLOWED_AUDIT_KEYS = frozenset(
    {"max_duplicate_overlap_rate", "max_shared_groups", "max_future_leak_rows"}
)


@dataclass(frozen=True)
class AuditPolicy:
    """Thresholds enforced by `caliper audit`."""

    max_duplicate_overlap_rate: float = 0.0
    max_shared_groups: int = 0
    max_future_leak_rows: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_duplicate_overlap_rate, bool)
            or not isinstance(self.max_duplicate_overlap_rate, (int, float))
            or not math.isfinite(float(self.max_duplicate_overlap_rate))
            or not (0.0 <= float(self.max_duplicate_overlap_rate) <= 1.0)
        ):
            raise ValueError(
                "audit.max_duplicate_overlap_rate must be a finite float in [0.0, 1.0]."
            )
        if isinstance(self.max_shared_groups, bool) or not isinstance(self.max_shared_groups, int) or self.max_shared_groups < 0:
            raise ValueError("audit.max_shared_groups must be a non-negative integer.")
        if isinstance(self.max_future_leak_rows, bool) or not isinstance(self.max_future_leak_rows, int) or self.max_future_leak_rows < 0:
            raise ValueError("audit.max_future_leak_rows must be a non-negative integer.")
        object.__setattr__(self, "max_duplicate_overlap_rate", float(self.max_duplicate_overlap_rate))


def resolve_policy_path(explicit_path: Path | None) -> Path | None:
    """Return explicit policy path, or auto-discovered ./caliper.toml if present."""
    if explicit_path is not None:
        return explicit_path
    default_path = Path("caliper.toml")
    return default_path if default_path.is_file() else None


def load_policy(path: Path | None = None) -> AuditPolicy:
    """Load and validate an AuditPolicy from a TOML file, or return defaults."""
    if path is None:
        return AuditPolicy()
    if not path.is_file():
        raise FileNotFoundError(f"Policy file not found: {path}")

    try:
        raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in policy file {path}: {exc}") from exc

    audit_section = raw.get("audit", {})
    if not isinstance(audit_section, dict):
        raise ValueError(f"Policy section [audit] in {path} must be a table.")

    unknown = sorted(set(audit_section) - _ALLOWED_AUDIT_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in [audit] of {path}: {', '.join(unknown)}")

    return AuditPolicy(
        max_duplicate_overlap_rate=audit_section.get("max_duplicate_overlap_rate", 0.0),
        max_shared_groups=audit_section.get("max_shared_groups", 0),
        max_future_leak_rows=audit_section.get("max_future_leak_rows", 0),
    )
