"""Path component sanitization, upload hashing, size limits, and archive guards."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Iterable
from typing import Any

from utils.limits import MAX_UPLOAD_BYTES
from utils.paths._compat import _limit_attr

_ORIG_MAX_UPLOAD_BYTES = MAX_UPLOAD_BYTES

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
    if size_in_bytes is not None and size_in_bytes < 0:
        raise ValueError(f"{label} reported invalid negative size ({size_in_bytes} bytes).")
    max_bytes = _limit_attr("MAX_UPLOAD_BYTES", _ORIG_MAX_UPLOAD_BYTES)
    if size_in_bytes is not None and size_in_bytes > max_bytes:
        raise ValueError(
            f"{label} is {size_in_bytes / (1024 * 1024):.1f} MB; the limit is "
            f"{max_bytes // (1024 * 1024)} MB. Split or trim the file."
        )


def _check_zip_bomb(
    buffer: io.BytesIO | io.IOBase | Any,
    max_uncompressed_bytes: int | None = None,
    max_ratio: float = 100.0,
) -> None:
    """Inspect zip archive members (e.g. XLSX) for dangerous expansion ratios."""
    limit_bytes = (
        max_uncompressed_bytes
        if max_uncompressed_bytes is not None
        else _limit_attr("MAX_UPLOAD_BYTES", _ORIG_MAX_UPLOAD_BYTES)
    )
    try:
        if hasattr(buffer, "seek"):
            buffer.seek(0)
        with zipfile.ZipFile(buffer, "r") as zf:
            total_compressed = 0
            total_uncompressed = 0
            for info in zf.infolist():
                total_compressed += info.compress_size
                total_uncompressed += info.file_size
                if total_uncompressed > limit_bytes:
                    raise ValueError(
                        f"Decompressed archive size ({total_uncompressed / (1024 * 1024):.1f} MB) "
                        f"exceeds safety limit of {limit_bytes // (1024 * 1024)} MB."
                    )
            if total_uncompressed > 0 and total_compressed == 0:
                raise ValueError(
                    "Archive reports non-zero uncompressed data with zero compressed size (possible zip bomb)."
                )
            if total_compressed > 0 and (total_uncompressed / total_compressed) > max_ratio:
                raise ValueError(
                    f"Decompressed archive expansion ratio ({total_uncompressed / total_compressed:.1f}x) "
                    "exceeds safety limit (possible zip bomb)."
                )
    except (zipfile.BadZipFile, OSError):
        pass
    finally:
        if hasattr(buffer, "seek"):
            buffer.seek(0)
