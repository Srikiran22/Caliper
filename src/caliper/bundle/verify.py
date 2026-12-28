"""Offline release-bundle verification enforcing bounded reads before deserialization."""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from caliper.bundle.manifest import canonical_json_bytes, legacy_v1_canonical_json_bytes
from caliper.bundle.signing import BundleVerificationError, verify_manifest_signature
from caliper.fingerprint import environment_metadata, sha256_file, tool_metadata
from caliper.results import CheckResult, CheckStatus

MAX_BUNDLE_FILES = 64
MAX_BUNDLE_ENTRIES = 256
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
        """Serialize verification outcome and checks into a JSON-compatible dict."""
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
    gen_ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if include_timestamp else None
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


class _BundleStageFailure(Exception):
    """Internal control-flow signal carrying exact fail-closed CheckResult metadata."""

    def __init__(
        self,
        *,
        check_id: str,
        reason: str,
        signed: bool = False,
        verified_key_id: str | None = None,
    ) -> None:
        super().__init__(reason)
        self.check_id = check_id
        self.reason = reason
        self.signed = signed
        self.verified_key_id = verified_key_id


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes | None:
    """Read at most max_bytes + 1 bytes from an already-open handle; return None if exceeded."""
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        return None
    return data


def _collect_bounded_bundle_files(
    b_dir: Path,
    *,
    max_files: int,
    max_entries: int,
    max_file_bytes: int,
    max_total_bytes: int,
) -> tuple[Path, dict[str, Path], CheckResult]:
    """Enforce directory existence, symlink/path-escape guards, and file/entry/byte bounds."""
    if not b_dir.exists() or not b_dir.is_dir():
        raise _BundleStageFailure(
            check_id="bundle_bounds",
            reason=f"Bundle directory not found: {b_dir}",
        )

    root = b_dir.resolve()
    disk_files: dict[str, Path] = {}
    total_bytes = 0
    entry_count = 0
    for item in root.rglob("*"):
        entry_count += 1
        if entry_count > max_entries:
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Bundle traversal entry count exceeds limit ({max_entries}).",
            )
        if item.is_symlink():
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Bundle contains disallowed symlink: {item}",
            )
        if item.is_dir():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root):
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Bundle path escapes bundle root: {item}",
            )
        rel = resolved.relative_to(root).as_posix()
        size = int(resolved.stat().st_size)
        if size > max_file_bytes:
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Bundle file {rel!r} size ({size} bytes) exceeds limit ({max_file_bytes} bytes).",
            )
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Total bundle size exceeds limit ({max_total_bytes} bytes).",
            )
        disk_files[rel] = resolved
        if len(disk_files) > max_files:
            raise _BundleStageFailure(
                check_id="bundle_bounds",
                reason=f"Bundle file count exceeds limit ({max_files}).",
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
    return root, disk_files, bounds_chk


def _reject_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} in manifest.json.")
        obj[key] = val
    return obj


def _matches_rfc8785_bytes(manifest_bytes: bytes, manifest_doc: dict[str, Any]) -> bool:
    try:
        return manifest_bytes == canonical_json_bytes(manifest_doc)
    except (ValueError, TypeError):
        return False


def _load_canonical_manifest(root: Path) -> tuple[bytes, dict[str, Any]]:
    """Read, parse, and verify canonical RFC 8785 (or legacy v1.0) byte encoding of manifest.json."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise _BundleStageFailure(
            check_id="manifest_integrity",
            reason="Missing manifest.json in bundle.",
        )
    manifest_bytes = _read_bounded_bytes(manifest_path, MAX_MANIFEST_BYTES)
    if manifest_bytes is None:
        raise _BundleStageFailure(
            check_id="bundle_bounds",
            reason="manifest.json exceeds maximum size limit.",
        )

    try:
        manifest_doc = json.loads(manifest_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys_hook)
    except Exception as exc:
        raise _BundleStageFailure(
            check_id="manifest_integrity",
            reason=f"Malformed manifest.json: {exc}",
        ) from exc

    if not isinstance(manifest_doc, dict) or not isinstance(manifest_doc.get("files"), list):
        raise _BundleStageFailure(
            check_id="manifest_integrity",
            reason="manifest.json missing 'files' inventory list.",
        )

    schema_version = manifest_doc.get("schema_version")
    if schema_version == "1.1":
        try:
            expected_canonical = canonical_json_bytes(manifest_doc)
        except Exception as exc:
            raise _BundleStageFailure(
                check_id="manifest_integrity",
                reason=f"Malformed manifest.json: {exc}",
            ) from exc
        if manifest_bytes != expected_canonical:
            raise _BundleStageFailure(
                check_id="manifest_integrity",
                reason="manifest.json is not in canonical RFC 8785 byte form.",
            )
    elif schema_version == "1.0":
        # Legacy schema_version="1.0" compatibility: allow historical canonical layout without
        # relaxing RFC 8785 enforcement on new schema_version="1.1" manifests.
        is_legacy_valid = False
        if _matches_rfc8785_bytes(manifest_bytes, manifest_doc):
            is_legacy_valid = True
        else:
            try:
                is_legacy_valid = manifest_bytes == legacy_v1_canonical_json_bytes(manifest_doc)
            except Exception as exc:
                raise _BundleStageFailure(
                    check_id="manifest_integrity",
                    reason=f"Malformed legacy manifest.json: {exc}",
                ) from exc
        if not is_legacy_valid:
            raise _BundleStageFailure(
                check_id="manifest_integrity",
                reason="manifest.json does not match schema_version='1.0' canonical byte form.",
            )
    else:
        raise _BundleStageFailure(
            check_id="manifest_integrity",
            reason=f"Unsupported manifest schema_version: {schema_version!r}.",
        )
    return manifest_bytes, manifest_doc


def _verify_signature_stage(
    root: Path,
    manifest_bytes: bytes,
    manifest_doc: dict[str, Any],
    *,
    keyring_path: Path | str | None,
    require_signature: bool,
    now: datetime.datetime | None,
) -> tuple[bool, str | None, CheckResult]:
    """Verify Ed25519 manifest.sig against pinned keyring before hashing/loading artifacts."""
    sig_path = root / "manifest.sig"
    signing_meta = manifest_doc.get("signing") if isinstance(manifest_doc.get("signing"), dict) else {}
    manifest_key_id = signing_meta.get("key_id") if isinstance(signing_meta, dict) else None
    is_signed = sig_path.is_file()

    if require_signature and not is_signed:
        raise _BundleStageFailure(
            check_id="artifact_signature",
            reason="Missing manifest.sig signature file in bundle (signature required).",
            signed=False,
        )

    if not is_signed:
        sig_chk = CheckResult(
            check_id="artifact_signature",
            status=CheckStatus.SKIPPED,
            message="Manifest is unsigned (require_signature=False).",
            check_version="1",
            sufficient_evidence=False,
        )
        return False, None, sig_chk

    if keyring_path is None:
        raise _BundleStageFailure(
            check_id="artifact_signature",
            reason="Keyring path is required to verify signed manifest.sig.",
            signed=True,
        )
    sig_bytes = _read_bounded_bytes(sig_path, MAX_MANIFEST_BYTES)
    if sig_bytes is None:
        raise _BundleStageFailure(
            check_id="artifact_signature",
            reason="manifest.sig exceeds maximum size limit.",
            signed=True,
        )
    try:
        verified_key_id = verify_manifest_signature(
            manifest_bytes,
            sig_bytes,
            manifest_key_id=str(manifest_key_id) if manifest_key_id is not None else None,
            keyring_path=keyring_path,
            now=now,
        )
    except BundleVerificationError as exc:
        raise _BundleStageFailure(
            check_id="artifact_signature",
            reason=str(exc),
            signed=True,
        ) from exc

    sig_chk = CheckResult(
        check_id="artifact_signature",
        status=CheckStatus.PASS,
        message=f"Verified Ed25519 manifest signature with trusted key_id={verified_key_id!r}.",
        check_version="1",
        sufficient_evidence=True,
        evidence={"key_id": verified_key_id, "algorithm": "ed25519"},
    )
    return True, verified_key_id, sig_chk


def _verify_manifest_hashes_stage(
    disk_files: dict[str, Path],
    manifest_doc: dict[str, Any],
    *,
    max_file_bytes: int,
    capture_rel_paths: frozenset[str],
    is_signed: bool,
    verified_key_id: str | None,
) -> tuple[CheckResult, int, dict[str, bytes]]:
    """Verify declared file paths, exact byte lengths, SHA-256 digests, and reject unlisted files."""
    declared_paths: set[str] = set()
    files_verified = 0
    captured_bytes: dict[str, bytes] = {}

    for entry in manifest_doc["files"]:
        if not isinstance(entry, dict):
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason="Malformed file entry in manifest.json.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        rel_path = str(entry.get("path", "")).strip()
        raw_sha = entry.get("sha256")
        if not isinstance(raw_sha, str):
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Malformed SHA-256 digest for {rel_path!r}: expected 64-character hex string.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        expected_sha = raw_sha.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Malformed SHA-256 digest for {rel_path!r}: expected 64 ASCII hex characters.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        expected_size = entry.get("size")
        if (
            not rel_path
            or rel_path in {".", "..", "manifest.json", "manifest.sig"}
            or "\\" in rel_path
            or ".." in rel_path.split("/")
        ):
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Invalid manifest entry path: {rel_path!r}",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        if rel_path in declared_paths:
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Manifest contains duplicate entry for {rel_path!r}.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        target = disk_files.get(rel_path)
        if target is None or not target.is_file():
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Manifest file missing from bundle: {rel_path!r}",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )

        raw_candidate: bytes | None = None
        if rel_path in capture_rel_paths:
            # Read bounded artifact bytes ONCE into memory so verification and downstream parsing share identical bytes.
            raw_candidate = _read_bounded_bytes(target, max_file_bytes)
            if raw_candidate is None:
                raise _BundleStageFailure(
                    check_id="bundle_bounds",
                    reason=f"Bundle file {rel_path!r} exceeds limit ({max_file_bytes} bytes).",
                    signed=is_signed,
                    verified_key_id=verified_key_id,
                )
            actual_size = len(raw_candidate)
            actual_sha = hashlib.sha256(raw_candidate).hexdigest()
        else:
            actual_size = int(target.stat().st_size)
            actual_sha = sha256_file(target)

        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Malformed size for {rel_path!r}: expected non-negative integer, got {expected_size!r}.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        if actual_size != expected_size:
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"Size mismatch for {rel_path!r}: expected {expected_size}, got {actual_size}.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise _BundleStageFailure(
                check_id="manifest_hashes",
                reason=f"SHA-256 digest mismatch for {rel_path!r}.",
                signed=is_signed,
                verified_key_id=verified_key_id,
            )
        if raw_candidate is not None:
            captured_bytes[rel_path] = raw_candidate
        declared_paths.add(rel_path)
        files_verified += 1

    unexpected = sorted(set(disk_files) - declared_paths - {"manifest.json", "manifest.sig"})
    if unexpected:
        raise _BundleStageFailure(
            check_id="manifest_hashes",
            reason=f"Bundle contains unlisted file(s) absent from manifest.json: {', '.join(unexpected)}",
            signed=is_signed,
            verified_key_id=verified_key_id,
        )

    hash_chk = CheckResult(
        check_id="manifest_hashes",
        status=CheckStatus.PASS,
        message=f"All {files_verified} declared bundle file(s) matched exact sizes and SHA-256 digests.",
        metric=files_verified,
        check_version="1",
        sufficient_evidence=True,
    )
    return hash_chk, files_verified, captured_bytes


def _verify_bundle_impl(
    bundle_dir: Path | str,
    *,
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
    max_files: int = MAX_BUNDLE_FILES,
    max_entries: int = MAX_BUNDLE_ENTRIES,
    max_file_bytes: int = MAX_BUNDLE_FILE_BYTES,
    max_total_bytes: int = MAX_BUNDLE_TOTAL_BYTES,
    include_timestamp: bool = True,
    capture_rel_paths: tuple[str, ...] = (),
) -> tuple[VerifyReport, dict[str, bytes]]:
    """Internal fail-closed verifier optionally returning exact verified bytes for selected files."""
    b_dir = Path(bundle_dir)
    try:
        # Step 1: Enforce file count/entry/byte bounds and canonical manifest structure BEFORE signature checks.
        root, disk_files, bounds_chk = _collect_bounded_bundle_files(
            b_dir,
            max_files=max_files,
            max_entries=max_entries,
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
        )
        manifest_bytes, manifest_doc = _load_canonical_manifest(root)

        # Step 2: Verify Ed25519 signature + keyring BEFORE file hash checks or artifact loading.
        is_signed, verified_key_id, sig_chk = _verify_signature_stage(
            root,
            manifest_bytes,
            manifest_doc,
            keyring_path=keyring_path,
            require_signature=require_signature,
            now=now,
        )

        # Step 3: Verify exact file sizes and SHA-256 digests + reject unlisted files.
        hash_chk, files_verified, captured_bytes = _verify_manifest_hashes_stage(
            disk_files,
            manifest_doc,
            max_file_bytes=max_file_bytes,
            capture_rel_paths=frozenset(capture_rel_paths),
            is_signed=is_signed,
            verified_key_id=verified_key_id,
        )
    except _BundleStageFailure as exc:
        return (
            _fail_report(
                b_dir,
                reason=exc.reason,
                check_id=exc.check_id,
                signed=exc.signed,
                verified_key_id=exc.verified_key_id,
                include_timestamp=include_timestamp,
            ),
            {},
        )

    gen_ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if include_timestamp else None
    return (
        VerifyReport(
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
        ),
        captured_bytes,
    )


def verify_bundle(
    bundle_dir: Path | str,
    *,
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
    max_files: int = MAX_BUNDLE_FILES,
    max_entries: int = MAX_BUNDLE_ENTRIES,
    max_file_bytes: int = MAX_BUNDLE_FILE_BYTES,
    max_total_bytes: int = MAX_BUNDLE_TOTAL_BYTES,
    include_timestamp: bool = True,
) -> VerifyReport:
    """Verify bundle bounds, Ed25519 signature, and SHA-256 digests in strict fail-closed order.

    Security invariants:
      1. Enforces file count, directory traversal entry count, per-file byte, total byte, symlink, and path-containment limits.
      2. Verifies detached ``manifest.sig`` over exact ``manifest.json`` canonical bytes against
         ``keyring_path`` (checking ``key_id``, ``revoked``, and ``not_before``/``not_after``).
      3. Verifies exact byte length and SHA-256 digest of every listed file and rejects
         any unexpected extra files. Never performs pickle or model deserialization.

    Args:
        bundle_dir: Directory containing ``manifest.json`` and bundle artifacts.
        keyring_path: Pinned ``trusted-keys.json`` keyring path (required if signed).
        require_signature: Fail verification if ``manifest.sig`` is absent.
        now: Optional UTC timestamp override for key validity-window checks.
        max_files: Maximum regular files permitted inside ``bundle_dir``.
        max_entries: Maximum total filesystem entries (files + directories) traversed inside ``bundle_dir``.
        max_file_bytes: Per-file byte cap before reading into memory.
        max_total_bytes: Aggregate byte cap across all bundle files.
        include_timestamp: Include UTC ``generated_at`` timestamp in report output.

    Returns:
        :class:`VerifyReport` with ``passed=True`` and ``exit_code=0`` on success, or
        ``passed=False`` and ``exit_code=4`` on any integrity failure.
    """
    report, _ = _verify_bundle_impl(
        bundle_dir,
        keyring_path=keyring_path,
        require_signature=require_signature,
        now=now,
        max_files=max_files,
        max_entries=max_entries,
        max_file_bytes=max_file_bytes,
        max_total_bytes=max_total_bytes,
        include_timestamp=include_timestamp,
        capture_rel_paths=(),
    )
    return report


def verify_bundle_with_evidence(
    bundle_dir: Path | str,
    *,
    capture_rel_paths: tuple[str, ...] = ("audit.json", "evaluation.json", "drift.json"),
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
    max_files: int = MAX_BUNDLE_FILES,
    max_entries: int = MAX_BUNDLE_ENTRIES,
    max_file_bytes: int = MAX_BUNDLE_FILE_BYTES,
    max_total_bytes: int = MAX_BUNDLE_TOTAL_BYTES,
    include_timestamp: bool = True,
) -> tuple[VerifyReport, dict[str, bytes]]:
    """Verify bundle integrity and capture exact verified bytes for ``capture_rel_paths`` in one pass."""
    return _verify_bundle_impl(
        bundle_dir,
        keyring_path=keyring_path,
        require_signature=require_signature,
        now=now,
        max_files=max_files,
        max_entries=max_entries,
        max_file_bytes=max_file_bytes,
        max_total_bytes=max_total_bytes,
        include_timestamp=include_timestamp,
        capture_rel_paths=capture_rel_paths,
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


def read_verified_artifact_bytes(
    bundle_dir: Path | str,
    *,
    rel_path: str = "model.joblib",
    keyring_path: Path | str | None = None,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
) -> tuple[VerifyReport, bytes]:
    """Atomically verify the bundle and return the exact verified bytes for ``rel_path``."""
    report, captured = _verify_bundle_impl(
        bundle_dir,
        keyring_path=keyring_path,
        require_signature=require_signature,
        now=now,
        capture_rel_paths=(rel_path,),
    )
    if not report.passed:
        raise BundleVerificationError(report.error or "Bundle verification failed.")
    artifact_bytes = captured.get(rel_path)
    if artifact_bytes is None:
        raise BundleVerificationError(f"Verified bundle does not declare or contain {rel_path!r}.")
    return report, artifact_bytes
