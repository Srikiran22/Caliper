"""AI conversion provenance hashing and manifest state management."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

from utils.limits import CONVERSIONS_MANIFEST, DATASETS_DIR
from utils.paths._compat import _limit_attr, _paths_attr
from utils.paths.resolution import ensure_project_directories

_ORIG_DATASETS_DIR = DATASETS_DIR
_ORIG_CONVERSIONS_MANIFEST = CONVERSIONS_MANIFEST

CONVERSION_MANIFEST_VERSION = "v2"
PARSER_POLICY_VERSION = "2.0"
PROMPT_POLICY_VERSION = "2.0"
RECONCILIATION_POLICY_VERSION = "2.0"

_MANIFEST_LOCK = threading.Lock()


def compute_conversion_provenance(
    raw_text: str,
    model_name: str | None = None,
    extra_instructions: str | None = None,
) -> str:
    """Compute a deterministic hash binding source text, model, instructions, and policy versions."""
    norm_model = (model_name or "").strip().lower()
    norm_instr = (extra_instructions or "").strip()
    hasher = hashlib.sha256()
    hasher.update(raw_text.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(norm_model.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(norm_instr.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(
        f"{CONVERSION_MANIFEST_VERSION}:{PARSER_POLICY_VERSION}:{PROMPT_POLICY_VERSION}:{RECONCILIATION_POLICY_VERSION}".encode()
    )
    return hasher.hexdigest()[:32]


def record_conversion(
    converted_name: str,
    source_name: str,
    raw_text: str,
    model_name: str | None = None,
    extra_instructions: str | None = None,
    manifest_path: Path | str | None = None,
    datasets_dir: Path | str | None = None,
) -> None:
    """Record provenance metadata for an AI-converted file in the conversion manifest."""
    _paths_attr("ensure_project_directories", ensure_project_directories)()
    default_manifest = _limit_attr("CONVERSIONS_MANIFEST", _ORIG_CONVERSIONS_MANIFEST)
    default_datasets = Path(_limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR))
    manifest_file = Path(manifest_path) if manifest_path is not None else Path(default_manifest)
    prov_hash = compute_conversion_provenance(raw_text, model_name=model_name, extra_instructions=extra_instructions)
    target_dir = Path(datasets_dir) if datasets_dir is not None else (
        manifest_file.parent if (manifest_file.parent / converted_name).is_file()
        else (manifest_file.parent / "Datasets" if (manifest_file.parent / "Datasets" / converted_name).is_file() else default_datasets)
    )
    conv_path = target_dir / converted_name
    output_hash = ""
    if conv_path.is_file():
        hasher = hashlib.sha256()
        with conv_path.open("rb") as f:
            while chunk := f.read(64 * 1024):
                hasher.update(chunk)
        output_hash = hasher.hexdigest()

    with _MANIFEST_LOCK:
        manifest = {}
        if manifest_file.exists():
            try:
                loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    manifest = loaded
            except Exception:
                manifest = {}

        manifest[converted_name] = {
            "source_name": source_name,
            "provenance_hash": prov_hash,
            "model_name": (model_name or "").strip(),
            "extra_instructions": (extra_instructions or "").strip(),
            "extra_instructions_hash": (
                hashlib.sha256((extra_instructions or "").strip().encode("utf-8")).hexdigest()[:16]
                if extra_instructions
                else ""
            ),
            "output_hash": output_hash,
            "version": CONVERSION_MANIFEST_VERSION,
            "source_length": len(raw_text),
        }
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            for stale in manifest_file.parent.glob(f"{manifest_file.name}.tmp.*"):
                if stale.is_file() and (time.time() - stale.stat().st_mtime) > 60:
                    stale.unlink(missing_ok=True)
        except OSError:
            pass
        tmp_manifest = manifest_file.with_name(f"{manifest_file.name}.tmp.{uuid.uuid4().hex}")
        try:
            tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            os.replace(tmp_manifest, manifest_file)
        except Exception:
            if tmp_manifest.exists():
                with contextlib.suppress(OSError):
                    tmp_manifest.unlink()
            raise


def get_valid_conversion(
    source_name: str,
    raw_text: str,
    model_name: str | None = None,
    extra_instructions: str | None = None,
    manifest_path: Path | str | None = None,
    datasets_dir: Path | str | None = None,
) -> str | None:
    """Return an existing converted filename when content, model, instructions, and output hash match."""
    default_manifest = _limit_attr("CONVERSIONS_MANIFEST", _ORIG_CONVERSIONS_MANIFEST)
    default_datasets = _limit_attr("DATASETS_DIR", _ORIG_DATASETS_DIR)
    manifest_file = Path(manifest_path) if manifest_path is not None else Path(default_manifest)
    target_dir = Path(datasets_dir) if datasets_dir is not None else Path(default_datasets)
    if not manifest_file.exists():
        return None
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return None
    except Exception:
        return None

    norm_source = Path(source_name).name
    req_instr = (extra_instructions or "").strip()
    req_model = (model_name or "").strip().lower() if model_name is not None else None
    prov_hash = compute_conversion_provenance(raw_text, model_name=model_name, extra_instructions=extra_instructions)

    for conv_name, meta in manifest.items():
        if not isinstance(meta, dict):
            continue
        if meta.get("version") != CONVERSION_MANIFEST_VERSION:
            continue
        meta_source = meta.get("source_name", "")
        meta_ext = Path(meta_source).suffix.lower()
        req_ext = Path(source_name).suffix.lower()
        if meta_ext and req_ext and meta_ext != req_ext:
            continue

        is_name_match = meta_source in (norm_source, source_name)
        is_prov_match = bool(meta.get("provenance_hash") and meta.get("provenance_hash") == prov_hash)
        if not (is_name_match or is_prov_match):
            continue

        meta_model = (meta.get("model_name") or "").strip().lower()
        if req_model is not None and meta_model != req_model:
            continue

        if (meta.get("extra_instructions") or "").strip() != req_instr:
            continue

        entry_model = meta.get("model_name", "")
        expected_prov = compute_conversion_provenance(raw_text, model_name=entry_model, extra_instructions=req_instr)
        if meta.get("provenance_hash") != expected_prov:
            continue

        conv_file = target_dir / conv_name
        if not conv_file.is_file():
            continue

        expected_out_hash = meta.get("output_hash")
        if expected_out_hash:
            hasher = hashlib.sha256()
            with conv_file.open("rb") as f:
                while chunk := f.read(64 * 1024):
                    hasher.update(chunk)
            if hasher.hexdigest() != expected_out_hash:
                continue
        return str(conv_name)
    return None
