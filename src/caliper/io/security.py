"""Size-limit and ZIP decompression-bomb guards for Caliper ingestion."""

from __future__ import annotations

import io
import zipfile
from typing import Any

from caliper.io import limits as default_limits

_ZIP_RATIO_FLOOR_BYTES = 50 * 1024 * 1024


def enforce_size_limit(
    size_in_bytes: int | None,
    label: str = "File",
    *,
    limits_mod: Any = None,
) -> None:
    """Enforce the centralized MAX_UPLOAD_BYTES ceiling."""
    active_limits = limits_mod or default_limits
    if size_in_bytes is not None and size_in_bytes < 0:
        raise ValueError(f"{label} reported invalid negative size ({size_in_bytes} bytes).")
    max_bytes = active_limits.MAX_UPLOAD_BYTES
    if size_in_bytes is not None and size_in_bytes > max_bytes:
        raise ValueError(
            f"{label} is {size_in_bytes / (1024 * 1024):.1f} MB; the limit is "
            f"{max_bytes // (1024 * 1024)} MB. Split or trim the file."
        )


def check_zip_bomb(
    buffer: io.BytesIO | io.IOBase | Any,
    max_uncompressed_bytes: int | None = None,
    max_ratio: float = 100.0,
    max_members: int | None = None,
    *,
    limits_mod: Any = None,
) -> None:
    """Inspect zip archive members (e.g. XLSX) using member count, headers, and bounded streaming decompression."""
    active_limits = limits_mod or default_limits
    limit_bytes = max_uncompressed_bytes if max_uncompressed_bytes is not None else active_limits.MAX_UPLOAD_BYTES
    member_limit = (
        max_members
        if max_members is not None
        else getattr(active_limits, "MAX_ZIP_MEMBERS", default_limits.MAX_ZIP_MEMBERS)
    )
    try:
        if hasattr(buffer, "seek"):
            buffer.seek(0)
        with zipfile.ZipFile(buffer, "r") as zf:
            total_compressed = 0
            total_declared_uncompressed = 0
            infolist = zf.infolist()
            if len(infolist) > member_limit:
                raise ValueError(
                    f"Archive contains {len(infolist):,} entries, exceeding the maximum allowed member limit "
                    f"of {member_limit:,}."
                )
            for info in infolist:
                total_compressed += info.compress_size
                total_declared_uncompressed += info.file_size
                if total_declared_uncompressed > limit_bytes:
                    raise ValueError(
                        f"Decompressed archive size ({total_declared_uncompressed / (1024 * 1024):.1f} MB) "
                        f"exceeds safety limit of {limit_bytes // (1024 * 1024)} MB."
                    )

            total_actual_uncompressed = 0
            chunk_size = 64 * 1024
            for info in infolist:
                if info.is_dir():
                    continue
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(chunk_size)
                        if not chunk:
                            break
                        total_actual_uncompressed += len(chunk)
                        if total_actual_uncompressed > limit_bytes:
                            raise ValueError(
                                f"Decompressed archive size ({total_actual_uncompressed / (1024 * 1024):.1f} MB) "
                                f"exceeds safety limit of {limit_bytes // (1024 * 1024)} MB."
                            )

            effective_uncompressed = max(total_declared_uncompressed, total_actual_uncompressed)
            if effective_uncompressed > 0 and total_compressed == 0:
                raise ValueError(
                    "Archive reports non-zero uncompressed data with zero compressed size (possible zip bomb)."
                )
            if (
                effective_uncompressed >= _ZIP_RATIO_FLOOR_BYTES
                and total_compressed > 0
                and (effective_uncompressed / total_compressed) > max_ratio
            ):
                raise ValueError(
                    f"Decompressed archive expansion ratio ({effective_uncompressed / total_compressed:.1f}x) "
                    f"exceeds safety limit of {max_ratio:.0f}x (possible zip bomb)."
                )
    except zipfile.BadZipFile as error:
        raise ValueError("Invalid or corrupt ZIP/XLSX archive.") from error
    finally:
        if hasattr(buffer, "seek"):
            buffer.seek(0)


_check_zip_bomb = check_zip_bomb
