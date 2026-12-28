"""Release decision engine combining verified bundle integrity, evidence, and [release] policy."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from caliper.bundle.verify import verify_bundle_with_evidence
from caliper.fingerprint import environment_metadata, policy_metadata, tool_metadata
from caliper.policy import ReleasePolicy, load_release_policy, resolve_policy_path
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
        """Serialize release-gate decision and checks into a canonical schema envelope."""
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


_RESERVED_VERIFY_CHECK_IDS = frozenset({"bundle_bounds", "manifest_integrity", "artifact_signature", "manifest_hashes"})


def _parse_bundle_checks(verified_files: dict[str, bytes]) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    missing_or_bad: list[str] = []
    for filename, required in (("audit.json", True), ("evaluation.json", True), ("drift.json", False)):
        raw_bytes = verified_files.get(filename)
        if raw_bytes is None:
            if required:
                missing_or_bad.append(f"Required evidence file missing from bundle: {filename}")
            continue
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            missing_or_bad.append(f"Malformed evidence JSON in {filename}: {exc}")
            continue
        if not isinstance(doc, dict):
            missing_or_bad.append(f"Malformed evidence object in {filename}: expected JSON object.")
            continue
        raw_checks = doc.get("checks", [])
        if not isinstance(raw_checks, list):
            missing_or_bad.append(f"Malformed checks list in {filename}.")
            continue
        for item in raw_checks:
            if not isinstance(item, dict):
                missing_or_bad.append(f"Malformed check entry in {filename}: expected JSON object.")
                continue
            raw_id = item.get("check_id")
            raw_status = item.get("status")
            if not isinstance(raw_id, str) or not raw_id.strip():
                missing_or_bad.append(f"Check entry in {filename} is missing a valid check_id.")
                continue
            check_id = raw_id.strip()
            if check_id in _RESERVED_VERIFY_CHECK_IDS:
                missing_or_bad.append(
                    f"Evidence file {filename} contains reserved bundle-verification check_id {check_id!r}."
                )
                continue
            try:
                status = CheckStatus(str(raw_status))
            except ValueError:
                missing_or_bad.append(f"Invalid CheckStatus {raw_status!r} for {check_id!r} in {filename}.")
                continue
            raw_se = item.get("sufficient_evidence", True)
            if not isinstance(raw_se, bool):
                missing_or_bad.append(
                    f"Invalid sufficient_evidence {raw_se!r} for {check_id!r} in {filename}: expected boolean."
                )
                continue
            raw_ver = item.get("check_version", "1")
            if not isinstance(raw_ver, str) or not raw_ver.strip():
                missing_or_bad.append(
                    f"Invalid check_version {raw_ver!r} for {check_id!r} in {filename}: expected non-empty string."
                )
                continue
            raw_metric = item.get("metric")
            if isinstance(raw_metric, bool) or (
                raw_metric is not None and not isinstance(raw_metric, (int, float, str))
            ):
                missing_or_bad.append(f"Invalid metric {raw_metric!r} for {check_id!r} in {filename}.")
                continue
            raw_threshold = item.get("threshold")
            if isinstance(raw_threshold, bool) or (
                raw_threshold is not None and not isinstance(raw_threshold, (int, float, str))
            ):
                missing_or_bad.append(f"Invalid threshold {raw_threshold!r} for {check_id!r} in {filename}.")
                continue
            checks.append(
                CheckResult(
                    check_id=check_id,
                    status=status,
                    message=str(item.get("message", "")),
                    metric=raw_metric,
                    threshold=raw_threshold,
                    check_version=raw_ver.strip(),
                    sufficient_evidence=raw_se,
                    evidence=dict(item.get("evidence", {})) if isinstance(item.get("evidence"), dict) else {},
                    details=dict(item.get("details", {})) if isinstance(item.get("details"), dict) else {},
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
    """Verify a release bundle and enforce ``[release]`` policy to emit an auditable verdict.

    First executes :func:`caliper.bundle.verify_bundle` strictly before trusting any
    evidence file inside ``bundle_dir``. Rejects duplicate ``check_id`` entries, reserved
    bundle-check spoofing inside evidence JSONs, failed checks, or warnings when
    ``policy.fail_on_warning=True``. Missing or ``SKIPPED`` required checks emit
    ``INCONCLUSIVE`` (failing closed under default ``inconclusive_exit_code=1``).

    Args:
        bundle_dir: Signed (or policy-permitted unsigned) release bundle directory.
        policy: :class:`~caliper.policy.ReleasePolicy` or external ``caliper.toml`` path
            (when ``None``, auto-discovers ``./caliper.toml`` if present, otherwise uses built-in strict
            :class:`~caliper.policy.ReleasePolicy` defaults; never loads untrusted ``policy.toml`` from
            inside ``bundle_dir``).
        keyring: Pinned ``trusted-keys.json`` path used for signature verification.
        output_path: Optional destination JSON file where decision evidence is recorded.
        now: Optional UTC timestamp override for key expiration checks.
        include_timestamp: Include UTC ``generated_at`` timestamp.

    Returns:
        Frozen :class:`ReleaseDecisionReport` with ``decision`` in
        ``{"APPROVED", "REJECTED", "INCONCLUSIVE"}`` and exact ``exit_code``.
    """
    b_dir = Path(bundle_dir)
    policy_path: Path | None = None
    if isinstance(policy, ReleasePolicy):
        rel_policy = policy
    else:
        policy_path = resolve_policy_path(Path(policy) if policy is not None else None)
        rel_policy = load_release_policy(policy_path)

    ver_res, verified_files = verify_bundle_with_evidence(
        b_dir,
        capture_rel_paths=("audit.json", "evaluation.json", "drift.json"),
        keyring_path=keyring,
        require_signature=rel_policy.require_signature,
        now=now,
        include_timestamp=include_timestamp,
    )

    gen_ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if include_timestamp else None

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
            out_p.write_text(
                json.dumps(report.to_dict(include_timestamp=include_timestamp), indent=2) + "\n", encoding="utf-8"
            )
        return report

    evidence_checks, missing_or_bad = _parse_bundle_checks(verified_files)
    all_checks = [*evidence_checks, *ver_res.results]
    checks_by_id: dict[str, list[CheckResult]] = {}
    for chk in all_checks:
        checks_by_id.setdefault(chk.check_id, []).append(chk)

    fail_reasons: list[str] = [*missing_or_bad]
    inconclusive_reasons: list[str] = []

    for chk in all_checks:
        if chk.status == CheckStatus.FAIL:
            fail_reasons.append(f"{chk.check_id} FAIL: {chk.message}")
        elif rel_policy.fail_on_warning and chk.status == CheckStatus.WARN:
            fail_reasons.append(f"{chk.check_id} WARN (fail_on_warning=true): {chk.message}")

    for req_id in rel_policy.required_checks:
        matches = checks_by_id.get(req_id, [])
        if not matches:
            inconclusive_reasons.append(f"Required check {req_id!r} missing from bundle evidence.")
            continue
        statuses = {c.status for c in matches}
        if len(matches) > 1 and len(statuses) > 1:
            fail_reasons.append(
                f"Conflicting statuses for required check {req_id!r}: {', '.join(sorted(s.value for s in statuses))}."
            )
        for chk_match in matches:
            if chk_match.status in {CheckStatus.SKIPPED, CheckStatus.ERROR}:
                inconclusive_reasons.append(
                    f"Required check {req_id!r} is {chk_match.status.value}: {chk_match.message}"
                )
            elif not chk_match.sufficient_evidence and chk_match.status != CheckStatus.NOT_APPLICABLE:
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
        out_p.write_text(
            json.dumps(report.to_dict(include_timestamp=include_timestamp), indent=2) + "\n", encoding="utf-8"
        )
    return report
