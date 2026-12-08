"""Atomic file writes and safe dataset deletion."""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from pathlib import Path
from typing import Any

from workbench.config import limits
from workbench.config.limits import WINDOWS_RESERVED_NAMES
from workbench.config.paths import _FILENAME_LOCK, _RESERVED_FILENAMES


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync after os.replace on filesystems that support directory fds."""
    open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(str(directory), open_flags)
    except (OSError, AttributeError):
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)


def atomic_write(target_path: Path | str, content: Any, mode: str = "w", encoding: str = "utf-8") -> None:
    """Atomically write content to ``target_path`` via durable temp-file sync and ``os.replace``."""
    p = Path(target_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_name(f"{p.name}.tmp.{uuid.uuid4().hex}")
    try:
        if "b" in mode:
            with open(tmp_path, mode) as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
        else:
            with open(tmp_path, mode, encoding=encoding) as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
        for attempt in range(10):
            try:
                os.replace(tmp_path, p)
                _fsync_directory(p.parent)
                with _FILENAME_LOCK:
                    dir_key = str(p.parent.resolve()) if p.parent.exists() else str(p.parent)
                    _RESERVED_FILENAMES.pop((dir_key, p.name), None)
                    with contextlib.suppress(OSError):
                        (p.parent / f".{p.name}.reserve").unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.005 * (2**attempt))
    except Exception:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def delete_dataset(filename: str, directory: Path | str | None = None) -> bool:
    """Safely delete a dataset file."""
    base_dir = directory if directory is not None else limits.DATASETS_DIR
    target_dir = Path(base_dir).resolve()
    fn_path = Path(filename)
    if (
        ".." in fn_path.parts
        or fn_path.is_absolute()
        or bool(fn_path.drive)
        or ":" in str(filename)
        or len(fn_path.parts) != 1
        or fn_path.name != str(filename)
    ):
        raise ValueError(
            f"Security boundary rejection: Path traversal, drive, nested path, or Invalid character ':' detected in filename: {filename}"
        )
    safe_name = fn_path.name
    if Path(safe_name).stem.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Security boundary rejection: Windows reserved device name in filename: {filename}")
    candidate = target_dir / safe_name
    if candidate.is_symlink():
        raise ValueError(f"Security boundary rejection: Refusing to delete symlink dataset path: {filename}")
    target_path = candidate.resolve()
    if not target_path.is_relative_to(target_dir):
        raise ValueError(f"Filename {filename} escapes target directory {target_dir}.")
    if target_path.is_file():
        target_path.unlink()
        return True
    return False
