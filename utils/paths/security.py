"""Path component sanitization, upload hashing, size limits, and archive guards."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable
from typing import Any

from caliper.io import security as _core_security
from utils import limits

WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def safe_stem(value: str, fallback: str = "model", max_len: int = 100) -> str:
    """Reduce a user-supplied name to a single safe path component.

    Keeps letters/digits/space/-/_ only, guards against Windows reserved
    device names, and bounds component length.
    """
    cleaned = "".join(ch for ch in str(value) if ch.isalnum() or ch in "-_ ").strip()
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-_ ") or fallback
    if cleaned.upper() in WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned}_safe"
    return cleaned


def compute_upload_signature(files: Iterable[Any]) -> tuple[tuple[str, int, str], ...]:
    """Compute deterministic SHA-256 signature tuples for uploaded file buffers."""
    sigs = []
    for f in files:
        if hasattr(f, "seek"):
            f.seek(0)
        hasher = hashlib.sha256()
        total_size = 0
        while True:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            hasher.update(chunk)
            total_size += len(chunk)
        if hasattr(f, "seek"):
            f.seek(0)
        size = getattr(f, "size", total_size)
        sigs.append((getattr(f, "name", "file"), size, hasher.hexdigest()))
    return tuple(sigs)


def enforce_size_limit(size_in_bytes: int | None, label: str = "File") -> None:
    """Enforce the centralized MAX_UPLOAD_BYTES ceiling."""
    _core_security.enforce_size_limit(size_in_bytes, label=label, limits_mod=limits)


def _check_zip_bomb(
    buffer: io.BytesIO | io.IOBase | Any,
    max_uncompressed_bytes: int | None = None,
    max_ratio: float = 100.0,
) -> None:
    """Inspect zip archive members (e.g. XLSX) using both headers and bounded streaming decompression."""
    _core_security._check_zip_bomb(
        buffer,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_ratio=max_ratio,
        limits_mod=limits,
    )
