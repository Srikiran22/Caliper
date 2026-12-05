"""Release decision engine combining verified bundle integrity, evidence, and [release] policy."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from caliper.bundle.verify import VerifyReport, verify_bundle
from caliper.fingerprint import environment_metadata, policy_metadata, tool_metadata
from caliper.policy import ReleasePolicy, load_release_policy
from caliper.results import CheckResult, CheckStatus


@dataclass(frozen=True)
class ReleaseDecisionReport:
    """Typed release-gate verdict returned by ``caliper.release_check(...)``."""

    bundle_path: str
    decision: str
    passed: bool
    exit_code: int
    reasons: tuple[str, ...]
    checks: tuple[CheckResult, ...]
    required_checks: tuple[str, ...]
    verified_key_id: str | None
    decision_file: str | None = None
    policy_info: dict[str, str | None] = field(default_factory=lambda: {"path": None, "sha256": None})
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "release-check",
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "bundle_path": self.bundle_path,
            "verified_key_id": self.verified_key_id,
            "required_checks": list(self.required_checks),
            "reasons": list(self.reasons),
            "policy": dict(self.policy_info),
            "environment": environment_metadata(),
            "checks": [c.to_dict() for c in self.checks],
        }
        if self.decision_file is not None:
            payload["decision_file"] = self.decision_file
        if include_timestamp:
            payload["generated_at"] = self.generated_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def _parse_bundle_checks(bundle_dir: Path) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    missing_or_bad: list[str] = []
    for filename, required in (("audit.json", True), ("evaluation.json", True), ("drift.json", False)):
        fpath = bundle_dir / filename
        if not fpath.is_file():
            if required:
                missing_or_bad.append(f"Required evidence file missing from bundle: {filename}")
            continue
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception as exc:
            missing_or_bad.append(f"Malformed evidence JSON in {filename}: {exc}")
            continue
        raw_checks = doc.get("checks", []) if isinstance(doc, dict) else []
        for item in raw_checks:
            if not isinstance(item, dict):
                continue
            checks.append(
                CheckResult(
                    check_id=str(item["check_id"]),
                    status=CheckStatus(item["status"]),
                    message=str(item.get("message", "")),
                    metric=item.get("metric"),
                    threshold=item.get("threshold"),
                    check_version=str(item.get("check_version", "1")),
                    sufficient_evidence=bool(item.get("sufficient_evidence", True)),
                    evidence=dict(item.get("evidence", {})),
                    details=dict(item.get("details", {})),
                )
            )
    return checks, missing_or_bad


def release_check(
    bundle_dir: Path | str,
    *,
    policy: ReleasePolicy | Path | str | None = None,
    keyring: Path | str | None = None,
    output_path: Path | str | None = None,
    now: datetime.datetime | None = None,
    include_timestamp: bool = True,
) -> ReleaseDecisionReport:
    """Verify a release bundle and evaluate its evidence against `[release]` policy."""
    b_dir = Path(bundle_dir)
    policy_path: Path | None = None
    if isinstance(policy, ReleasePolicy):
        rel_policy = policy
    else:
        if policy is not None:
            policy_path = Path(policy)
        elif (b_dir / "policy.toml").is_file():
            policy_path = b_dir / "policy.toml"
        rel_policy = load_release_policy(policy_path)

    ver_res: VerifyReport = verify_bundle(
        b_dir,
        keyring_path=keyring,
        require_signature=rel_policy.require_signature,
        now=now,
        include_timestamp=include_timestamp,
    )

    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )

    if not ver_res.passed:
        fail_verify_reasons: tuple[str, ...] = (ver_res.error or "Bundle cryptographic verification failed.",)
        report = ReleaseDecisionReport(
            bundle_path=str(b_dir),
            decision="REJECTED",
            passed=False,
            exit_code=4,
            reasons=fail_verify_reasons,
            checks=ver_res.results,
            required_checks=rel_policy.required_checks,
            verified_key_id=ver_res.verified_key_id,
            decision_file=str(output_path) if output_path is not None else None,
            policy_info=policy_metadata(policy_path),
            generated_at=gen_ts,
        )
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report.to_dict(include_timestamp=include_timestamp), indent=2) + "\n", encoding="utf-8")
        return report

    evidence_checks, missing_or_bad = _parse_bundle_checks(b_dir)
    all_checks = [*evidence_checks, *ver_res.results]
    by_id: dict[str, CheckResult] = {}
    for chk in all_checks:
        by_id[chk.check_id] = chk

    fail_reasons: list[str] = [*missing_or_bad]
    inconclusive_reasons: list[str] = []

    for chk in all_checks:
        if chk.status == CheckStatus.FAIL:
            fail_reasons.append(f"{chk.check_id} FAIL: {chk.message}")
        elif rel_policy.fail_on_warning and chk.status == CheckStatus.WARN:
            fail_reasons.append(f"{chk.check_id} WARN (fail_on_warning=true): {chk.message}")

    for req_id in rel_policy.required_checks:
        chk_or_none = by_id.get(req_id)
        if chk_or_none is None:
            inconclusive_reasons.append(f"Required check {req_id!r} missing from bundle evidence.")
        elif chk_or_none.status in {CheckStatus.SKIPPED, CheckStatus.ERROR}:
            inconclusive_reasons.append(f"Required check {req_id!r} is {chk_or_none.status.value}: {chk_or_none.message}")
        elif not chk_or_none.sufficient_evidence and chk_or_none.status != CheckStatus.NOT_APPLICABLE:
            inconclusive_reasons.append(f"Required check {req_id!r} lacked sufficient evidence.")

    reasons: tuple[str, ...]
    if fail_reasons:
        decision = "REJECTED"
        exit_code = 1
        reasons = tuple(fail_reasons)
    elif inconclusive_reasons:
        decision = "INCONCLUSIVE"
        exit_code = rel_policy.inconclusive_exit_code
        reasons = tuple(inconclusive_reasons)
    else:
        decision = "APPROVED"
        exit_code = 0
        reasons = ("All required checks passed and bundle signature/hashes verified.",)

    report = ReleaseDecisionReport(
        bundle_path=str(b_dir),
        decision=decision,
        passed=decision == "APPROVED",
        exit_code=exit_code,
        reasons=reasons,
        checks=tuple(all_checks),
        required_checks=rel_policy.required_checks,
        verified_key_id=ver_res.verified_key_id,
        decision_file=str(output_path) if output_path is not None else None,
        policy_info=policy_metadata(policy_path),
        generated_at=gen_ts,
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(include_timestamp=include_timestamp), indent=2) + "\n", encoding="utf-8")
    return report
