"""Audit report container, JSON serialization, decision logic, and HTML rendering."""

from __future__ import annotations

import datetime
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any

from caliper.fingerprint import environment_metadata, tool_metadata
from caliper.results import CheckResult, CheckStatus


def compute_exit_code(results: Sequence[CheckResult]) -> int:
    """Return 3 if any check errored, 1 if any failed, else 0."""
    if any(r.status == CheckStatus.ERROR for r in results):
        return 3
    return 1 if any(r.status == CheckStatus.FAIL for r in results) else 0


def compute_decision(
    results: Sequence[CheckResult],
    *,
    required_checks: Sequence[str] | None = None,
    exit_code: int | None = None,
) -> str:
    """Compute release decision: APPROVED, REJECTED, or INCONCLUSIVE."""
    if exit_code in (2, 3) or any(r.status == CheckStatus.ERROR for r in results):
        return "INCONCLUSIVE"
    if any(r.status == CheckStatus.FAIL for r in results):
        return "REJECTED"
    if required_checks:
        by_id = {r.check_id: r for r in results}
        for check_id in required_checks:
            res = by_id.get(check_id)
            if res is None or res.status == CheckStatus.SKIPPED or not res.sufficient_evidence:
                return "INCONCLUSIVE"
    return "APPROVED"


def _utc_timestamp() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def audit_to_dict(
    results: Sequence[CheckResult],
    *,
    train_rows: int,
    test_rows: int,
    inputs: dict[str, Any] | None = None,
    policy_info: dict[str, str | None] | None = None,
    required_checks: Sequence[str] | None = None,
    include_timestamp: bool = True,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the canonical schema-versioned JSON-serializable audit envelope."""
    exit_code = compute_exit_code(results)
    decision = compute_decision(results, required_checks=required_checks, exit_code=exit_code)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": tool_metadata(),
        "command": "audit",
        "decision": decision,
        "passed": exit_code == 0,
        "exit_code": exit_code,
        "inputs": inputs if inputs is not None else {},
        "policy": policy_info if policy_info is not None else {"path": None, "sha256": None},
        "environment": environment_metadata(),
        "train_rows": train_rows,
        "test_rows": test_rows,
        "checks": [r.to_dict() for r in results],
    }
    if include_timestamp:
        payload["generated_at"] = generated_at or _utc_timestamp()
    return payload


def render_audit_html(payload: dict[str, Any]) -> str:
    """Render a self-contained static HTML summary from an audit JSON envelope."""
    decision = escape(str(payload.get("decision", "UNKNOWN")))
    train_rows = escape(str(payload.get("train_rows", payload.get("inputs", {}).get("train", {}).get("rows", 0))))
    test_rows = escape(str(payload.get("test_rows", payload.get("inputs", {}).get("test", {}).get("rows", 0))))
    tool_ver = escape(str(payload.get("tool", {}).get("version", "")))
    generated_at = escape(str(payload.get("generated_at", "deterministic (--no-timestamp)")))

    rows_html = []
    for chk in payload.get("checks", []):
        cid = escape(str(chk.get("check_id", "")))
        status = escape(str(chk.get("status", "")))
        msg = escape(str(chk.get("message", "")))
        metric = escape(str(chk.get("metric", "-")))
        threshold = escape(str(chk.get("threshold", "-")))
        rows_html.append(
            f"<tr><td><code>{cid}</code></td>"
            f"<td class=\"status-{status.lower()}\"><strong>{status}</strong></td>"
            f"<td>{metric}</td><td>{threshold}</td><td>{msg}</td></tr>"
        )

    table_rows = "\n".join(rows_html)
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<title>Caliper Audit Report</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#111;}"
        "table{width:100%;border-collapse:collapse;margin-top:1rem;}"
        "th,td{border:1px solid #d1d5db;padding:0.5rem 0.75rem;text-align:left;vertical-align:top;}"
        "th{background:#f3f4f6;}"
        ".status-pass{color:#047857;}.status-warn{color:#b45309;}.status-fail,.status-error{color:#b91c1c;}"
        ".status-skipped,.status-not_applicable{color:#4b5563;}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>Caliper Audit Report &mdash; {decision}</h1>\n"
        f"<p><strong>Tool:</strong> caliper {tool_ver} | "
        f"<strong>Train rows:</strong> {train_rows} | "
        f"<strong>Test rows:</strong> {test_rows} | "
        f"<strong>Generated:</strong> {generated_at}</p>\n"
        "<table>\n"
        "<thead><tr><th>Check</th><th>Status</th><th>Metric</th><th>Threshold</th><th>Message</th></tr></thead>\n"
        f"<tbody>\n{table_rows}\n</tbody>\n"
        "</table>\n"
        "</body>\n"
        "</html>\n"
    )


@dataclass(frozen=True)
class AuditReport:
    """Typed split-audit verdict and check evidence returned by :func:`caliper.audit`.

    Attributes:
        results: Tuple of individual :class:`~caliper.results.CheckResult` checks.
        train_rows: Row count in the training partition.
        test_rows: Row count in the test partition.
        inputs: Canonical input metadata (schema fingerprints and row/col counts).
        policy_info: Active policy file path and SHA-256 hash, if loaded from TOML.
        decision: Aggregate verdict (``"APPROVED"``, ``"REJECTED"``, or ``"INCONCLUSIVE"``).
        passed: ``True`` iff exit code is ``0`` and no gate failed.
        exit_code: Standardized CLI exit status (``0``, ``1``, or ``3``).
        generated_at: Optional UTC timestamp serialized into envelopes.
    """

    results: tuple[CheckResult, ...]
    train_rows: int
    test_rows: int
    inputs: dict[str, Any] = field(default_factory=dict)
    policy_info: dict[str, str | None] = field(default_factory=lambda: {"path": None, "sha256": None})
    decision: str = "APPROVED"
    passed: bool = True
    exit_code: int = 0
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        """Serialize this report into the canonical Caliper audit envelope."""
        return audit_to_dict(
            self.results,
            train_rows=self.train_rows,
            test_rows=self.test_rows,
            inputs=self.inputs,
            policy_info=self.policy_info,
            include_timestamp=include_timestamp,
            generated_at=self.generated_at,
        )

    def to_json(self, *, include_timestamp: bool = True, indent: int = 2) -> str:
        """Serialize this report to formatted JSON."""
        return json.dumps(self.to_dict(include_timestamp=include_timestamp), indent=indent)

    def to_html(self, *, include_timestamp: bool = True) -> str:
        """Render this report as standalone HTML."""
        return render_audit_html(self.to_dict(include_timestamp=include_timestamp))
