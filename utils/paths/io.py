"""Atomic file writes and safe dataset deletion."""

from __future__ import annotations

import contextlib
import os
import time
import uuid
from pathlib import Path
from typing import Any

from utils.limits import DATASETS_DIR
from utils.paths._compat import _limit_attr
from utils.paths.resolution import _FILENAME_LOCK, _RESERVED_FILENAMES
from utils.paths.security import WINDOWS_RESERVED_NAMES

_ORIG_DATASETS_DIR = DATASETS_DIR


def atomic_write(
    target_path: Path | str, content: Any, mode: str = "w", encoding: str = "utf-8"
) -> None:
    """Atomically write content to ``target_path`` via a temporary file and ``os.replace``."""
    p = Path(target_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_name(f"{p.name}.tmp.{uuid.uuid4().hex}")
    try:
        if "b" in mode:
            with open(tmp_path, mode) as f:
                f.write(content)
        else:
            with open(tmp_path, mode, encoding=encoding) as f:
                f.write(content)
        for attempt in range(10):
            try:
                os.replace(tmp_path, p)
                with _FILENAME_LOCK:
                    dir_key = str(p.parent.resolve()) if p.parent.exists() else str(p.parent)
                    _RESERVED_FILENAMES.pop((dir_key, p.name), None)
                    with contextlib.suppress(OSError):
                        (p.parent / f".{p.name}.reserve").unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.005 * (2 ** attempt))
    except Exception:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def delete_dataset(filename: str, directory: Path | str | None = None) -> bool:
    """Safely delete a dataset file."""
    base_dir = directory if directory is not None else _limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)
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
    target_path = (target_dir / safe_name).resolve()
    if not target_path.is_relative_to(target_dir):
        raise ValueError(f"Filename {filename} escapes target directory {target_dir}.")
    if target_path.is_file():
        target_path.unlink()
        return True
    return False


def save_and_activate_dataset(df: Any, filename: str, sanitize: bool = True) -> Path:
    """Delegate to ``utils.dataset_ui.save_and_activate_dataset``."""
    from utils.dataset_ui import save_and_activate_dataset as _save_and_activate

    return _save_and_activate(df, filename, sanitize=sanitize)
