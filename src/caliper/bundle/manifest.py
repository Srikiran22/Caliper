"""RFC 8785 canonical JSON serialization and SHA-256 release bundle manifest."""

from __future__ import annotations

import datetime
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import rfc8785

from caliper.fingerprint import sha256_file

_MANIFEST_EXCLUDED = frozenset({"manifest.json", "manifest.sig"})


def _normalize_legacy_v1_jcs(value: Any) -> Any:
    """Normalize objects using Caliper's pre-RFC-8785 (schema_version 1.0) layout."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} cannot be serialized in canonical JSON.")
        if value == 0.0:
            return 0
        if value.is_integer() and abs(value) <= 9007199254740991:
            return int(value)
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): _normalize_legacy_v1_jcs(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_legacy_v1_jcs(item) for item in value]
    raise TypeError(f"Unsupported type for canonical JSON: {type(value).__name__}")


def legacy_v1_canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object using the legacy schema_version='1.0' canonical byte layout.

    Kept strictly isolated for verifying previously signed schema_version='1.0' bundles;
    new manifests must use :func:`canonical_json_bytes`.
    """
    normalized = _normalize_legacy_v1_jcs(obj)
    text = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to compliant RFC 8785 (JCS) canonical UTF-8 JSON bytes."""
    return rfc8785.dumps(obj)


def build_manifest_payload(
    bundle_dir: Path,
    *,
    key_id: str | None = None,
    file_names: Sequence[str] | None = None,
    include_timestamp: bool = True,
    signed_at: str | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 hashes for bundle files and build a deterministic manifest dictionary."""
    root = bundle_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {bundle_dir}")

    if file_names is not None:
        targets = [root / name for name in file_names]
    else:
        targets = [p for p in root.rglob("*") if p.is_file()]

    entries: list[dict[str, Any]] = []
    for path in targets:
        if path.is_symlink():
            raise ValueError(f"Bundle cannot contain symlinked files: {path}")
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Bundle file escapes bundle root: {path}")
        rel = resolved.relative_to(root).as_posix()
        if rel in _MANIFEST_EXCLUDED:
            continue
        if not resolved.is_file():
            raise FileNotFoundError(f"Expected bundle file missing: {rel}")
        entries.append(
            {
                "path": rel,
                "size": int(resolved.stat().st_size),
                "sha256": sha256_file(resolved),
            }
        )

    entries.sort(key=lambda item: item["path"])

    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "canonicalization": "RFC8785",
        "hash_algorithm": "sha256",
        "signing": {
            "algorithm": "ed25519" if key_id else None,
            "key_id": key_id,
        },
        "files": entries,
    }
    if include_timestamp:
        payload["created_at"] = signed_at or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return payload


def write_canonical_manifest(bundle_dir: Path, payload: dict[str, Any]) -> tuple[Path, bytes]:
    """Write canonical RFC 8785 bytes to ``manifest.json`` and return (path, raw_bytes)."""
    manifest_bytes = canonical_json_bytes(payload)
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    return manifest_path, manifest_bytes
