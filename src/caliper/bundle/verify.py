"""Offline release-bundle verification enforcing bounded reads before deserialization."""

from __future__ import annotations

import datetime
import hmac
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from caliper.bundle.manifest import canonical_json_bytes
from caliper.bundle.signing import BundleVerificationError, verify_manifest_signature
from caliper.fingerprint import environment_metadata, sha256_file, tool_metadata
from caliper.results import CheckResult, CheckStatus

MAX_BUNDLE_FILES = 64
MAX_BUNDLE_FILE_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_BUNDLE_TOTAL_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_MANIFEST_BYTES = 5 * 1024 * 1024  # 5 MB


@dataclass(frozen=True)
class VerifyReport:
    """Structured result returned by ``caliper.verify_bundle(...)``."""

    bundle_path: str
    passed: bool
    exit_code: int
    decision: str
    verified_key_id: str | None
    signed: bool
    files_verified: int
    results: tuple[CheckResult, ...] = ()
    error: str | None = None
    manifest: dict[str, Any] = field(default_factory=dict)
    generated_at: str | None = None

    def to_dict(self, *, include_timestamp: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "verify",
            "decision": self.decision,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "bundle_path": self.bundle_path,
            "signed": self.signed,
            "verified_key_id": self.verified_key_id,
            "files_verified": self.files_verified,
            "environment": environment_metadata(),
            "checks": [r.to_dict() for r in self.results],
        }
        if self.error is not None:
            payload["error"] = self.error
        if include_timestamp:
            payload["generated_at"] = self.generated_at or datetime.datetime.now(datetime.UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        return payload


def _fail_report(
    bundle_dir: Path,
    *,
    reason: str,
    check_id: str,
    signed: bool = False,
    verified_key_id: str | None = None,
    files_verified: int = 0,
    include_timestamp: bool = True,
) -> VerifyReport:
    chk = CheckResult(
        check_id=check_id,
        status=CheckStatus.FAIL,
        message=reason,
        check_version="1",
        sufficient_evidence=True,
    )
    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )
    return VerifyReport(
        bundle_path=str(bundle_dir),
        passed=False,
        exit_code=4,
        decision="REJECTED",
        verified_key_id=verified_key_id,
        signed=signed,
        files_verified=files_verified,
        results=(chk,),
        error=reason,
        generated_at=gen_ts,
    )


def verify_bundle(
    bundle_dir: Path | str,
    *,
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
    max_files: int = MAX_BUNDLE_FILES,
    max_file_bytes: int = MAX_BUNDLE_FILE_BYTES,
    max_total_bytes: int = MAX_BUNDLE_TOTAL_BYTES,
    include_timestamp: bool = True,
) -> VerifyReport:
    """Verify bundle bounds, manifest signature, and SHA-256 digests in strict fail-closed order.

    Order of operations:
      1. Enforce file count, file size, total byte caps, and path containment.
      2. Parse ``manifest.json`` and verify Ed25519 ``manifest.sig`` + keyring status.
      3. Verify exact byte length and SHA-256 hash of every declared file (and no unexpected files).
      4. Only on success may callers proceed to load artifacts. Never deserializes any model.
    """
    b_dir = Path(bundle_dir)
    if not b_dir.exists() or not b_dir.is_dir():
        return _fail_report(
            b_dir,
            reason=f"Bundle directory not found: {b_dir}",
            check_id="bundle_bounds",
            include_timestamp=include_timestamp,
        )

    root = b_dir.resolve()
    # Step 1: Resource limits & path containment BEFORE reading signatures/models.
    disk_files: dict[str, Path] = {}
    total_bytes = 0
    for item in root.rglob("*"):
        if item.is_symlink():
            return _fail_report(
                b_dir,
                reason=f"Bundle contains disallowed symlink: {item}",
                check_id="bundle_bounds",
                include_timestamp=include_timestamp,
            )
        if item.is_dir():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root):
            return _fail_report(
                b_dir,
                reason=f"Bundle path escapes bundle root: {item}",
                check_id="bundle_bounds",
                include_timestamp=include_timestamp,
            )
        rel = resolved.relative_to(root).as_posix()
        size = int(resolved.stat().st_size)
        if size > max_file_bytes:
            return _fail_report(
                b_dir,
                reason=f"Bundle file {rel!r} size ({size} bytes) exceeds limit ({max_file_bytes} bytes).",
                check_id="bundle_bounds",
                include_timestamp=include_timestamp,
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            return _fail_report(
                b_dir,
                reason=f"Total bundle size exceeds limit ({max_total_bytes} bytes).",
                check_id="bundle_bounds",
                include_timestamp=include_timestamp,
            )
        disk_files[rel] = resolved
        if len(disk_files) > max_files:
            return _fail_report(
                b_dir,
                reason=f"Bundle file count exceeds limit ({max_files}).",
                check_id="bundle_bounds",
                include_timestamp=include_timestamp,
            )

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return _fail_report(
            b_dir,
            reason="Missing manifest.json in bundle.",
            check_id="manifest_integrity",
            include_timestamp=include_timestamp,
        )
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        return _fail_report(
            b_dir,
            reason="manifest.json exceeds maximum size limit.",
            check_id="bundle_bounds",
            include_timestamp=include_timestamp,
        )

    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest_doc = json.loads(manifest_bytes.decode("utf-8"))
        expected_canonical = canonical_json_bytes(manifest_doc)
    except Exception as exc:
        return _fail_report(
            b_dir,
            reason=f"Malformed manifest.json: {exc}",
            check_id="manifest_integrity",
            include_timestamp=include_timestamp,
        )
    if not isinstance(manifest_doc, dict) or not isinstance(manifest_doc.get("files"), list):
        return _fail_report(
            b_dir,
            reason="manifest.json missing 'files' inventory list.",
            check_id="manifest_integrity",
            include_timestamp=include_timestamp,
        )
    if manifest_bytes != expected_canonical:
        return _fail_report(
            b_dir,
            reason="manifest.json is not in canonical RFC 8785 byte form.",
            check_id="manifest_integrity",
            include_timestamp=include_timestamp,
        )

    bounds_chk = CheckResult(
        check_id="bundle_bounds",
        status=CheckStatus.PASS,
        message=f"Bundle resource limits verified ({len(disk_files)} files, {total_bytes} bytes).",
        metric=len(disk_files),
        threshold=max_files,
        check_version="1",
        sufficient_evidence=True,
    )

    # Step 2: Verify Ed25519 signature + keyring BEFORE file hash checks/loading.
    sig_path = root / "manifest.sig"
    signing_meta = manifest_doc.get("signing") if isinstance(manifest_doc.get("signing"), dict) else {}
    manifest_key_id = signing_meta.get("key_id") if isinstance(signing_meta, dict) else None
    verified_key_id: str | None = None
    is_signed = sig_path.is_file()

    if require_signature and not is_signed:
        return _fail_report(
            b_dir,
            reason="Missing manifest.sig signature file in bundle (signature required).",
            check_id="artifact_signature",
            signed=False,
            include_timestamp=include_timestamp,
        )

    if is_signed:
        if keyring_path is None:
            return _fail_report(
                b_dir,
                reason="Keyring path is required to verify signed manifest.sig.",
                check_id="artifact_signature",
                signed=True,
                include_timestamp=include_timestamp,
            )
        sig_bytes = sig_path.read_bytes()
        try:
            verified_key_id = verify_manifest_signature(
                manifest_bytes,
                sig_bytes,
                manifest_key_id=str(manifest_key_id) if manifest_key_id is not None else None,
                keyring_path=keyring_path,
                now=now,
            )
        except BundleVerificationError as exc:
            return _fail_report(
                b_dir,
                reason=str(exc),
                check_id="artifact_signature",
                signed=True,
                include_timestamp=include_timestamp,
            )
        sig_chk = CheckResult(
            check_id="artifact_signature",
            status=CheckStatus.PASS,
            message=f"Verified Ed25519 manifest signature with trusted key_id={verified_key_id!r}.",
            check_version="1",
            sufficient_evidence=True,
            evidence={"key_id": verified_key_id, "algorithm": "ed25519"},
        )
    else:
        sig_chk = CheckResult(
            check_id="artifact_signature",
            status=CheckStatus.SKIPPED,
            message="Manifest is unsigned (require_signature=False).",
            check_version="1",
            sufficient_evidence=False,
        )

    # Step 3: Verify exact file sizes and SHA-256 digests + reject unlisted files.
    declared_paths: set[str] = set()
    files_verified = 0
    for entry in manifest_doc["files"]:
        if not isinstance(entry, dict):
            return _fail_report(
                b_dir,
                reason="Malformed file entry in manifest.json.",
                check_id="manifest_hashes",
                signed=is_signed,
                verified_key_id=verified_key_id,
                include_timestamp=include_timestamp,
            )
        rel_path = str(entry.get("path", "")).strip()
        expected_sha = str(entry.get("sha256", "")).strip().lower()
        expected_size = entry.get("size")
        if not rel_path or rel_path in {"manifest.json", "manifest.sig"} or "/" in rel_path and ".." in rel_path.split("/"):
            return _fail_report(
                b_dir,
                reason=f"Invalid manifest entry path: {rel_path!r}",
                check_id="manifest_hashes",
                signed=is_signed,
                verified_key_id=verified_key_id,
                include_timestamp=include_timestamp,
            )
        target = disk_files.get(rel_path)
        if target is None or not target.is_file():
            return _fail_report(
                b_dir,
                reason=f"Manifest file missing from bundle: {rel_path!r}",
                check_id="manifest_hashes",
                signed=is_signed,
                verified_key_id=verified_key_id,
                include_timestamp=include_timestamp,
            )
        actual_size = int(target.stat().st_size)
        if not isinstance(expected_size, int) or actual_size != expected_size:
            return _fail_report(
                b_dir,
                reason=f"Size mismatch for {rel_path!r}: expected {expected_size}, got {actual_size}.",
                check_id="manifest_hashes",
                signed=is_signed,
                verified_key_id=verified_key_id,
                include_timestamp=include_timestamp,
            )
        actual_sha = sha256_file(target)
        if not hmac.compare_digest(actual_sha, expected_sha):
            return _fail_report(
                b_dir,
                reason=f"SHA-256 digest mismatch for {rel_path!r}.",
                check_id="manifest_hashes",
                signed=is_signed,
                verified_key_id=verified_key_id,
                include_timestamp=include_timestamp,
            )
        declared_paths.add(rel_path)
        files_verified += 1

    unexpected = sorted(set(disk_files) - declared_paths - {"manifest.json", "manifest.sig"})
    if unexpected:
        return _fail_report(
            b_dir,
            reason=f"Bundle contains unlisted file(s) absent from manifest.json: {', '.join(unexpected)}",
            check_id="manifest_hashes",
            signed=is_signed,
            verified_key_id=verified_key_id,
            include_timestamp=include_timestamp,
        )

    hash_chk = CheckResult(
        check_id="manifest_hashes",
        status=CheckStatus.PASS,
        message=f"All {files_verified} declared bundle file(s) matched exact sizes and SHA-256 digests.",
        metric=files_verified,
        check_version="1",
        sufficient_evidence=True,
    )

    gen_ts = (
        datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if include_timestamp
        else None
    )
    return VerifyReport(
        bundle_path=str(b_dir),
        passed=True,
        exit_code=0,
        decision="APPROVED",
        verified_key_id=verified_key_id,
        signed=is_signed,
        files_verified=files_verified,
        results=(bounds_chk, sig_chk, hash_chk),
        manifest=manifest_doc,
        generated_at=gen_ts,
    )


def assert_verified_bundle(
    bundle_dir: Path | str,
    *,
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
) -> VerifyReport:
    """Verify bundle integrity and raise BundleVerificationError on any failure."""
    report = verify_bundle(
        bundle_dir,
        keyring_path=keyring_path,
        require_signature=require_signature,
        now=now,
    )
    if not report.passed:
        raise BundleVerificationError(report.error or "Bundle verification failed.")
    return report
