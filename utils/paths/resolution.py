"""Directory initialization, collision-safe filename allocation, and sandboxed path resolution."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from utils.limits import (
    DATASETS_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SUPPORTED_DATASET_EXTENSIONS,
    TABULAR_EXTENSIONS,
)
from utils.paths._compat import _limit_attr, _paths_attr
from utils.paths.security import WINDOWS_RESERVED_NAMES

_ORIG_DATASETS_DIR = DATASETS_DIR
_ORIG_REPORTS_DIR = REPORTS_DIR
_ORIG_MODELS_DIR = MODELS_DIR

_FILENAME_LOCK = threading.Lock()
_RESERVED_FILENAMES: dict[tuple[str, str], float] = {}


def ensure_project_directories() -> None:
    Path(_limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)).mkdir(parents=True, exist_ok=True)
    Path(_limit_attr("REPORTS_DIR", _ORIG_REPORTS_DIR)).mkdir(parents=True, exist_ok=True)
    Path(_limit_attr("MODELS_DIR", _ORIG_MODELS_DIR)).mkdir(parents=True, exist_ok=True)


def release_filename_reservation(filename: str, directory: Path | str | None = None) -> None:
    """Explicitly release an in-flight filename reservation."""
    base_dir = directory if directory is not None else _limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)
    with _FILENAME_LOCK:
        target_dir = Path(base_dir)
        dir_key = str(target_dir.resolve()) if target_dir.exists() else str(target_dir)
        safe_name = Path(filename).name
        _RESERVED_FILENAMES.pop((dir_key, safe_name), None)
        with contextlib.suppress(OSError):
            (target_dir / f".{safe_name}.reserve").unlink(missing_ok=True)


def get_unique_filename(
    filename: str,
    directory: Path | str | None = None,
    extra_names: Iterable[str] | None = None,
) -> str:
    """Allocate a non-colliding filename using in-memory and atomic filesystem reservations."""
    base_dir = directory if directory is not None else _limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)
    with _FILENAME_LOCK:
        now = time.monotonic()
        epoch_now = time.time()
        expired = [k for k, exp in list(_RESERVED_FILENAMES.items()) if now > exp]
        for k in expired:
            _RESERVED_FILENAMES.pop(k, None)

        target_dir = Path(base_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        dir_key = str(target_dir.resolve()) if target_dir.exists() else str(target_dir)
        extra = set(extra_names or [])
        name = Path(filename).name
        stem = Path(name).stem
        suffix = Path(name).suffix
        if stem.upper() in WINDOWS_RESERVED_NAMES:
            stem = f"{stem}_safe"
            name = f"{stem}{suffix}"

        candidate = name
        counter = 1
        while True:
            if counter > 10_000:
                raise OSError(
                    f"Failed to allocate a unique filename for '{name}' after {counter} attempts. "
                    "Check directory permissions and reservation limits."
                )
            if (
                (target_dir / candidate).exists()
                or candidate in extra
                or (dir_key, candidate) in _RESERVED_FILENAMES
            ):
                candidate = f"{stem}_{counter}{suffix}"
                counter += 1
                continue

            res_file = target_dir / f".{candidate}.reserve"
            if res_file.exists():
                try:
                    if (epoch_now - res_file.stat().st_mtime) > 60.0:
                        res_file.unlink(missing_ok=True)
                    else:
                        candidate = f"{stem}_{counter}{suffix}"
                        counter += 1
                        continue
                except OSError:
                    candidate = f"{stem}_{counter}{suffix}"
                    counter += 1
                    continue

            try:
                fd = os.open(str(res_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(epoch_now).encode("ascii"))
                finally:
                    os.close(fd)
                _RESERVED_FILENAMES[(dir_key, candidate)] = now + 60.0
                return candidate
            except (FileExistsError, PermissionError):
                candidate = f"{stem}_{counter}{suffix}"
                counter += 1
                continue


def list_dataset_files(
    directory: Path | str | None = None, tabular_only: bool = False
) -> list[str]:
    if directory is None:
        _paths_attr("ensure_project_directories", ensure_project_directories)()
        target_dir = Path(_limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR))
    else:
        target_dir = Path(directory)
    datasets_root = target_dir.resolve()
    valid_files = []
    allowed_exts = TABULAR_EXTENSIONS if tabular_only else SUPPORTED_DATASET_EXTENSIONS
    if target_dir.exists():
        for path in target_dir.iterdir():
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in allowed_exts:
                try:
                    if path.resolve().parent == datasets_root:
                        valid_files.append(path.name)
                except OSError:
                    continue
    return sorted(valid_files)


def list_ready_datasets(directory: Path | str | None = None) -> list[str]:
    """Return tabular datasets ready for immediate analytical querying and modeling."""
    return list_dataset_files(directory=directory, tabular_only=True)


def list_source_documents(directory: Path | str | None = None) -> list[str]:
    """Return unstructured or source documents that require AI extraction before analysis."""
    all_files = list_dataset_files(directory=directory, tabular_only=False)
    tabular = set(list_dataset_files(directory=directory, tabular_only=True))
    return [f for f in all_files if f not in tabular]


def resolve_dataset_path(dataset: str) -> Path:
    path = Path(dataset)
    if ".." in path.parts:
        raise ValueError(
            f"Security boundary rejection: Path traversal detected in dataset path: {dataset}; "
            "must stay in Datasets directory"
        )
    if ":" in path.name:
        raise ValueError(
            f"Security boundary rejection: Alternate Data Stream / Invalid character ':' detected in dataset filename: {dataset}"
        )
    if bool(path.drive) and not path.is_absolute():
        raise ValueError(f"Security boundary rejection: Drive-relative path detected in dataset path: {dataset}")
    if Path(path.name).stem.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Security boundary rejection: Windows reserved device name in dataset filename: {dataset}")

    datasets_root = Path(_limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)).resolve()
    candidate = path.resolve() if path.is_absolute() else (datasets_root / path).resolve()

    if not candidate.is_relative_to(datasets_root) or candidate == datasets_root or candidate.parent != datasets_root:
        raise ValueError("Datasets must be read from the project's Datasets directory.")

    return candidate
