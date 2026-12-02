"""Atomic file writes, retention pruning, and safe dataset deletion."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from utils.limits import DATASETS_DIR
from utils.logsys import get_logger
from utils.paths._compat import _limit_attr
from utils.paths.conversions import _MANIFEST_LOCK
from utils.paths.resolution import _FILENAME_LOCK, _RESERVED_FILENAMES
from utils.paths.security import WINDOWS_RESERVED_NAMES

logger = get_logger("Paths")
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


def cleanup_storage(
    directory: Path | str | None = None,
    max_age_seconds: float | int | None = None,
    max_age_days: float | int | None = None,
    max_files: int | None = None,
    preserve_names: Iterable[str] | None = None,
    include_temp_only: bool = False,
) -> list[str]:
    """Prune expired, excess, or orphaned temporary files from a managed directory."""
    base_dir = directory if directory is not None else _limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)
    target_dir = Path(base_dir)
    if not target_dir.exists():
        return []

    if max_age_days is not None and max_age_seconds is None:
        max_age_seconds = max_age_days * 86400

    preserve = set(preserve_names or [])
    preserve.add(".conversions.json")
    preserve.add(".gitkeep")
    preserve.add(".model_signing_key")

    removed_files: list[str] = []
    now = time.time()
    try:
        files = [p for p in target_dir.iterdir() if p.is_file() and p.name not in preserve]
    except OSError:
        return []

    def _is_temp_artifact(p: Path) -> bool:
        name = p.name
        if re.search(r"\.tmp\.[0-9a-fA-F]+$", name):
            return True
        return bool(name.startswith(".") and name.endswith(".reserve"))

    def _safe_unlink(p_to_del: Path) -> None:
        try:
            p_to_del.unlink(missing_ok=True)
            removed_files.append(str(p_to_del))
            if p_to_del.name.endswith(".joblib"):
                sig = p_to_del.with_name(f"{p_to_del.name}.sig")
                if sig.is_file():
                    sig.unlink(missing_ok=True)
                    removed_files.append(str(sig))
        except OSError:
            pass

    dir_key = str(target_dir.resolve()) if target_dir.exists() else str(target_dir)
    with _FILENAME_LOCK:
        active_reservations = {cand for (d, cand) in _RESERVED_FILENAMES if d == dir_key}

    for p in files:
        if _is_temp_artifact(p):
            if p.name.startswith(".") and p.name.endswith(".reserve"):
                candidate_name = p.name[1:-8]
                if candidate_name in active_reservations and (now - p.stat().st_mtime) <= 60.0:
                    continue
            _safe_unlink(p)
        elif p.name.endswith(".joblib.sig"):
            companion = p.with_name(p.name[:-4])
            if not companion.exists():
                _safe_unlink(p)

    if include_temp_only:
        return removed_files

    try:
        remaining_files = [
            p for p in target_dir.iterdir()
            if (
                p.is_file()
                and p.name not in preserve
                and not p.name.startswith(".")
                and not _is_temp_artifact(p)
                and not p.name.endswith(".joblib.sig")
            )
        ]
    except OSError:
        return removed_files

    if max_age_seconds is not None:
        for p in remaining_files:
            try:
                if (now - p.stat().st_mtime) > max_age_seconds:
                    _safe_unlink(p)
            except OSError:
                pass

    if max_files is not None and max_files > 0:
        try:
            valid = [
                p for p in target_dir.iterdir()
                if (
                    p.is_file()
                    and p.name not in preserve
                    and not p.name.startswith(".")
                    and not _is_temp_artifact(p)
                    and not p.name.endswith(".joblib.sig")
                )
            ]
            if len(valid) > max_files:
                valid.sort(key=lambda p: p.stat().st_mtime)
                for p in valid[: len(valid) - max_files]:
                    _safe_unlink(p)
        except OSError:
            pass

    manifest_file = target_dir / ".conversions.json"
    if manifest_file.is_file():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict):
                current_names = {p.name for p in target_dir.iterdir() if p.is_file()}
                pruned_manifest = {k: v for k, v in manifest_data.items() if k in current_names}
                if len(pruned_manifest) != len(manifest_data):
                    atomic_write(manifest_file, json.dumps(pruned_manifest, indent=2), mode="w", encoding="utf-8")
        except Exception as exc:
            logger.debug("suppressed error in %s: %s", "cleanup_storage", exc)

    return removed_files


def delete_dataset(filename: str, directory: Path | str | None = None) -> bool:
    """Safely delete a dataset file and prune any matching conversion manifest record."""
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
        manifest_file = target_dir / ".conversions.json"
        if manifest_file.exists():
            with _MANIFEST_LOCK:
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and safe_name in data:
                        del data[safe_name]
                        tmp_manifest = manifest_file.with_name(f"{manifest_file.name}.tmp.{uuid.uuid4().hex}")
                        try:
                            tmp_manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
                            os.replace(tmp_manifest, manifest_file)
                        except Exception:
                            if tmp_manifest.exists():
                                with contextlib.suppress(OSError):
                                    tmp_manifest.unlink()
                            raise
                except Exception as exc:
                    logger.debug("suppressed error in %s: %s", "delete_dataset", exc)
        return True
    return False


def save_and_activate_dataset(df: Any, filename: str, sanitize: bool = True) -> Path:
    """Delegate to ``utils.dataset_ui.save_and_activate_dataset``."""
    from utils.dataset_ui import save_and_activate_dataset as _save_and_activate

    return _save_and_activate(df, filename, sanitize=sanitize)
