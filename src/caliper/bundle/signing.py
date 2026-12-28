"""Ed25519 signing and pinned-keyring verification for Caliper release bundles."""

from __future__ import annotations

import base64
import contextlib
import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from caliper.io.limits import MissingOptionalDependencyError


class BundleVerificationError(ValueError):
    """Raised when bundle integrity, signature, or keyring checks fail (CLI exit code 4)."""

    exit_code: int = 4


def _import_ed25519() -> tuple[Any, Any, Any]:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "Bundle signing and Ed25519 verification require the 'security' extra: pip install \"caliper[security]\""
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, (serialization, InvalidSignature)


def _parse_iso_utc(raw: str | None, field_name: str) -> datetime.datetime | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise BundleVerificationError(f"Keyring timestamp {field_name!r} must be a non-empty ISO-8601 string.")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError as exc:
        raise BundleVerificationError(f"Invalid ISO-8601 timestamp for {field_name!r}: {raw!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.astimezone(datetime.UTC)


@dataclass(frozen=True)
class TrustedKeyEntry:
    """Single public key entry parsed from a Caliper keyring file."""

    key_id: str
    public_key_b64: str
    algorithm: str = "ed25519"
    not_before: str | None = None
    not_after: str | None = None
    revoked: bool = False


def generate_ed25519_keypair(
    key_id: str,
    private_key_path: Path | str,
    *,
    keyring_path: Path | str | None = None,
    not_before: str | None = None,
    not_after: str | None = None,
) -> TrustedKeyEntry:
    """Generate an Ed25519 signing keypair outside any bundle directory.

    Writes an unencrypted PKCS#8 PEM private key (``0o600`` where supported) and optionally
    registers the corresponding base64 raw public key into ``keyring_path``.

    Args:
        key_id: Unique key identifier recorded in bundle manifests and signatures.
        private_key_path: Destination PEM file path (must remain outside release bundles).
        keyring_path: Optional ``trusted-keys.json`` keyring updated with the public key.
        not_before: Optional ISO-8601 UTC validity start timestamp.
        not_after: Optional ISO-8601 UTC validity expiration timestamp.

    Returns:
        :class:`TrustedKeyEntry` describing the public key.

    Raises:
        ValueError: If ``key_id`` is empty.
        MissingOptionalDependencyError: If ``caliper[security]`` (``cryptography``) is not installed.
    """
    if not key_id or not key_id.strip():
        raise ValueError("key_id must be a non-empty string.")
    Ed25519PrivateKey, _, (serialization, _) = _import_ed25519()

    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    priv_path = Path(private_key_path)
    if priv_path.exists():
        raise FileExistsError(f"Private key already exists at '{priv_path}'; refusing to overwrite.")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(priv_path, flags, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(priv_pem)
    with contextlib.suppress(OSError):
        os.chmod(priv_path, 0o600)

    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    entry = TrustedKeyEntry(
        key_id=key_id.strip(),
        public_key_b64=base64.b64encode(pub_raw).decode("ascii"),
        not_before=not_before,
        not_after=not_after,
        revoked=False,
    )
    if keyring_path is not None:
        add_key_to_keyring(keyring_path, entry)
    return entry


def add_key_to_keyring(keyring_path: Path | str, entry: TrustedKeyEntry) -> Path:
    """Insert or update a public key entry in a pinned JSON keyring."""
    kr_path = Path(keyring_path)
    existing_keys: list[dict[str, Any]] = []
    if kr_path.is_file():
        data = json.loads(kr_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("keys"), list):
            existing_keys = [k for k in data["keys"] if isinstance(k, dict) and k.get("key_id") != entry.key_id]

    rec: dict[str, Any] = {
        "key_id": entry.key_id,
        "algorithm": entry.algorithm,
        "public_key": entry.public_key_b64,
        "revoked": bool(entry.revoked),
    }
    if entry.not_before is not None:
        rec["not_before"] = entry.not_before
    if entry.not_after is not None:
        rec["not_after"] = entry.not_after
    existing_keys.append(rec)

    kr_path.parent.mkdir(parents=True, exist_ok=True)
    kr_path.write_text(
        json.dumps({"schema_version": "1.0", "keys": existing_keys}, indent=2) + "\n",
        encoding="utf-8",
    )
    return kr_path


def load_private_signing_key(
    private_key_path: Path | str | None = None,
    *,
    bundle_dir: Path | None = None,
) -> Any:
    """Load an Ed25519 private key from file or env var, ensuring it lives outside the bundle."""
    _, _, (serialization, _) = _import_ed25519()

    pem_bytes: bytes | None = None
    resolved_src: Path | None = None
    if private_key_path is not None:
        resolved_src = Path(private_key_path).resolve()
        if not resolved_src.is_file():
            raise FileNotFoundError(f"Signing private key file not found: {resolved_src}")
        pem_bytes = resolved_src.read_bytes()
    elif env_path := os.environ.get("CALIPER_SIGNING_PRIVATE_KEY_PATH"):
        resolved_src = Path(env_path).resolve()
        if not resolved_src.is_file():
            raise FileNotFoundError(f"CALIPER_SIGNING_PRIVATE_KEY_PATH does not exist: {resolved_src}")
        pem_bytes = resolved_src.read_bytes()
    elif env_pem := os.environ.get("CALIPER_SIGNING_PRIVATE_KEY"):
        pem_bytes = env_pem.encode("utf-8")
    else:
        raise ValueError(
            "No signing private key provided. Supply --key / private_key_path or set CALIPER_SIGNING_PRIVATE_KEY_PATH."
        )

    if resolved_src is not None and bundle_dir is not None:
        bundle_resolved = bundle_dir.resolve()
        if resolved_src.is_relative_to(bundle_resolved):
            raise ValueError("Signing private key must live outside the release bundle directory.")

    key = serialization.load_pem_private_key(pem_bytes, password=None)
    Ed25519PrivateKey, _, _ = _import_ed25519()
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Signing key must be an Ed25519 private key.")
    return key


def sign_manifest_bytes(manifest_bytes: bytes, private_key: Any, *, key_id: str) -> bytes:
    """Produce detached JSON signature envelope bytes (`manifest.sig`) over canonical manifest bytes."""
    sig_raw = private_key.sign(manifest_bytes)
    payload = {
        "schema_version": "1.0",
        "algorithm": "ed25519",
        "key_id": key_id,
        "signature": base64.b64encode(sig_raw).decode("ascii"),
    }
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def load_keyring(keyring_path: Path | str) -> dict[str, TrustedKeyEntry]:
    """Load and validate a pinned Ed25519 JSON keyring mapping ``key_id`` -> :class:`TrustedKeyEntry`.

    Args:
        keyring_path: Path to a ``trusted-keys.json`` file with a top-level ``keys`` array.

    Returns:
        Dictionary mapping ``key_id`` strings to :class:`TrustedKeyEntry` records.

    Raises:
        BundleVerificationError: If the file is missing, malformed, missing key fields, or
            uses an algorithm other than ``ed25519``.
    """
    kr_path = Path(keyring_path)
    if not kr_path.is_file():
        raise BundleVerificationError(f"Keyring file not found: {kr_path}")
    try:
        raw = json.loads(kr_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleVerificationError(f"Invalid JSON in keyring {kr_path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("keys"), list):
        raise BundleVerificationError(f"Invalid keyring format in {kr_path}: expected object with 'keys' list.")

    entries: dict[str, TrustedKeyEntry] = {}
    for item in raw["keys"]:
        if not isinstance(item, dict):
            raise BundleVerificationError(f"Malformed key entry in {kr_path}.")
        kid = str(item.get("key_id", "")).strip()
        pub = str(item.get("public_key", "")).strip()
        alg = str(item.get("algorithm", "ed25519")).strip().lower()
        if not kid or not pub:
            raise BundleVerificationError(f"Keyring entry in {kr_path} missing key_id or public_key.")
        if alg != "ed25519":
            raise BundleVerificationError(f"Unsupported keyring algorithm {alg!r} for key {kid!r}.")
        if kid in entries:
            raise BundleVerificationError(f"Duplicate key_id {kid!r} in keyring {kr_path}.")
        entries[kid] = TrustedKeyEntry(
            key_id=kid,
            public_key_b64=pub,
            algorithm="ed25519",
            not_before=item.get("not_before"),
            not_after=item.get("not_after"),
            revoked=bool(item.get("revoked", False)),
        )
    return entries


def _load_ed25519_public_key(raw_or_pem: str) -> Any:
    _, Ed25519PublicKey, (serialization, _) = _import_ed25519()
    text = raw_or_pem.strip()
    if text.startswith("-----BEGIN "):
        key = serialization.load_pem_public_key(text.encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            raise BundleVerificationError("Keyring public key is not Ed25519.")
        return key
    try:
        raw_bytes = base64.b64decode(text, validate=True)
        return Ed25519PublicKey.from_public_bytes(raw_bytes)
    except Exception as exc:
        raise BundleVerificationError(f"Invalid base64 Ed25519 public key: {exc}") from exc


def verify_manifest_signature(
    manifest_bytes: bytes,
    sig_bytes: bytes,
    *,
    manifest_key_id: str | None,
    keyring_path: Path | str,
    now: datetime.datetime | None = None,
) -> str:
    """Verify Ed25519 manifest signature against a trusted keyring; return verified key_id."""
    _, _, (_, InvalidSignature) = _import_ed25519()

    try:
        sig_doc = json.loads(sig_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleVerificationError(f"Malformed manifest.sig file: {exc}") from exc

    if not isinstance(sig_doc, dict) or sig_doc.get("algorithm") != "ed25519":
        raise BundleVerificationError("manifest.sig must declare algorithm='ed25519'.")
    if sig_doc.get("schema_version") != "1.0":
        raise BundleVerificationError("manifest.sig must declare schema_version='1.0'.")
    expected_keys = {"schema_version", "algorithm", "key_id", "signature"}
    if set(sig_doc.keys()) != expected_keys:
        raise BundleVerificationError("manifest.sig contains unexpected or missing envelope keys.")
    expected_canonical = (json.dumps(sig_doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if sig_bytes != expected_canonical:
        raise BundleVerificationError("manifest.sig is not in canonical byte form.")
    sig_key_id = str(sig_doc.get("key_id", "")).strip()
    if not sig_key_id:
        raise BundleVerificationError("manifest.sig missing key_id.")
    if not manifest_key_id or not str(manifest_key_id).strip():
        raise BundleVerificationError("manifest.json missing signing key_id for signed bundle.")
    if sig_key_id != str(manifest_key_id).strip():
        raise BundleVerificationError(
            f"Signature key_id {sig_key_id!r} does not match manifest key_id {manifest_key_id!r}."
        )

    sig_b64 = sig_doc.get("signature")
    if not isinstance(sig_b64, str) or not sig_b64:
        raise BundleVerificationError("manifest.sig missing base64 signature.")
    try:
        sig_raw = base64.b64decode(sig_b64, validate=True)
    except Exception as exc:
        raise BundleVerificationError(f"Invalid base64 signature encoding: {exc}") from exc
    if base64.b64encode(sig_raw).decode("ascii") != sig_b64:
        raise BundleVerificationError("Non-canonical base64 signature encoding in manifest.sig.")

    keyring = load_keyring(keyring_path)
    entry = keyring.get(sig_key_id)
    if entry is None:
        raise BundleVerificationError(f"Untrusted signing key_id: {sig_key_id!r} not in keyring.")
    if entry.revoked:
        raise BundleVerificationError(f"Signing key_id {sig_key_id!r} is revoked.")

    check_time = (now or datetime.datetime.now(datetime.UTC)).astimezone(datetime.UTC)
    nb = _parse_iso_utc(entry.not_before, "not_before")
    na = _parse_iso_utc(entry.not_after, "not_after")
    if nb is not None and check_time < nb:
        raise BundleVerificationError(f"Signing key_id {sig_key_id!r} is not valid before {entry.not_before}.")
    if na is not None and check_time > na:
        raise BundleVerificationError(f"Signing key_id {sig_key_id!r} expired at {entry.not_after}.")

    pub_key = _load_ed25519_public_key(entry.public_key_b64)
    try:
        pub_key.verify(sig_raw, manifest_bytes)
    except InvalidSignature as exc:
        raise BundleVerificationError(f"Ed25519 signature verification failed for key_id {sig_key_id!r}.") from exc

    return sig_key_id
