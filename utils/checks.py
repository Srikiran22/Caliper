"""Compatibility shim re-exporting canonical check result types from caliper."""

from __future__ import annotations

from caliper.results import CheckResult, CheckStatus

__all__ = ["CheckResult", "CheckStatus"]
