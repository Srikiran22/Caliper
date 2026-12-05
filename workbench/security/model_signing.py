"""Model security, cryptographic artifact signing, and HMAC verification."""

from __future__ import annotations

import contextlib
import datetime
import errno
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path

from workbench.config import limits
from workbench.config.logging import get_logger, log_event
from workbench.config.storage import atomic_write

logger = get_logger("model_security")

MODEL_SIGNING_KEY_FILENAME = ".model_signing_key"
MODEL_SIGNATURE_SUFFIX = ".joblib.sig"
_KEY_BYTES_LEN = 32

_MODEL_KEY_PATH = limits.MODELS_DIR / MODEL_SIGNING_KEY_FILENAME
_MODEL_KEY_LOCK = threading.Lock()
_CACHED_MODEL_KEY: bytes | None = None
_CACHED_MODEL_KEY_PATH: Path | None = None


def _models_dir() -> Path:
    """Return the configured model artifact directory."""
    return Path(limits.MODELS_DIR)


def _read_validated_key(key_path: Path) -> bytes:
    """Read an existing signing key and reject corrupt/non-32-byte files."""
    key = key_path.read_bytes()
    if len(key) != _KEY_BYTES_LEN:
        raise RuntimeError(
            f"Invalid model signing key at {key_path}: expected {_KEY_BYTES_LEN} bytes, got {len(key)}."
        )
    return key


def _read_existing_signing_key(directory: Path) -> bytes | None:
    """Read an existing signing key without creating one as a side effect."""
    key_path = directory / MODEL_SIGNING_KEY_FILENAME
    if not key_path.is_file():
        return None
    return _read_validated_key(key_path)


def _wait_and_read_validated_key(key_path: Path) -> bytes | None:
    """Wait briefly for an in-flight key file to reach 32 bytes, then validate."""
    for attempt in range(25):
        if key_path.is_file():
            try:
                if key_path.stat().st_size == _KEY_BYTES_LEN:
                    return _read_validated_key(key_path)
            except OSError:
                pass
        time.sleep(0.005 * (1.5 ** min(attempt, 8)))
    if key_path.is_file():
        return _read_validated_key(key_path)
    return None


def _cache_default_key(key: bytes, resolved_key_path: Path) -> None:
    global _CACHED_MODEL_KEY, _CACHED_MODEL_KEY_PATH
    with _MODEL_KEY_LOCK:
        _CACHED_MODEL_KEY = key
        _CACHED_MODEL_KEY_PATH = resolved_key_path


def _get_or_create_model_signing_key(directory: Path | str | None = None) -> bytes:
    """Thread-safe and cross-process atomic acquisition of the HMAC model signing key.

    Writes the key to a private temp file, fsyncs, and publishes via ``os.link``
    (falling back to ``O_CREAT | O_EXCL`` where hardlinks are unsupported) so
    concurrent readers never observe a zero-byte file and converge on one key.
    """
    key_dir = Path(directory) if directory is not None else _models_dir()
    key_path = key_dir / MODEL_SIGNING_KEY_FILENAME
    resolved_key_path = key_path.resolve()

    if directory is None:
        with _MODEL_KEY_LOCK:
            if (
                _CACHED_MODEL_KEY is not None
                and resolved_key_path == _CACHED_MODEL_KEY_PATH
                and key_path.is_file()
            ):
                return _CACHED_MODEL_KEY

    key_dir.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
        existing = _wait_and_read_validated_key(key_path)
        if existing is not None:
            if directory is None:
                _cache_default_key(existing, resolved_key_path)
            return existing

    new_key = secrets.token_bytes(_KEY_BYTES_LEN)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=key_dir,
            prefix=f"{MODEL_SIGNING_KEY_FILENAME}.tmp.",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(new_key)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)

        try:
            os.link(tmp_path, key_path)
            if directory is None:
                _cache_default_key(new_key, resolved_key_path)
            return new_key
        except FileExistsError as err:
            existing = _wait_and_read_validated_key(key_path)
            if existing is not None:
                if directory is None:
                    _cache_default_key(existing, resolved_key_path)
                return existing
            raise RuntimeError(f"Failed to initialize or read model signing key at {key_path}") from err
        except OSError as link_err:
            if link_err.errno not in {errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EACCES}:
                raise
            # Fallback for filesystems without hardlink support (or transient Windows lock).
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            try:
                fd = os.open(str(key_path), flags, 0o600)
                try:
                    os.write(fd, new_key)
                    with contextlib.suppress(OSError):
                        os.fsync(fd)
                finally:
                    os.close(fd)
                with contextlib.suppress(OSError):
                    os.chmod(key_path, 0o600)
                if directory is None:
                    _cache_default_key(new_key, resolved_key_path)
                return new_key
            except (FileExistsError, OSError) as err:
                existing = _wait_and_read_validated_key(key_path)
                if existing is not None:
                    if directory is None:
                        _cache_default_key(existing, resolved_key_path)
                    return existing
                raise RuntimeError(f"Failed to initialize or read model signing key at {key_path}") from err
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _resolve_signing_key_dir(model_path: Path, key_dir: Path | str | None = None) -> Path:
    """Resolve the authoritative key directory without trusting subdirectories inside MODELS_DIR."""
    if key_dir is not None:
        return Path(key_dir).resolve()
    models_root = _models_dir().resolve()
    if model_path.is_relative_to(models_root):
        return models_root
    if (model_path.parent / MODEL_SIGNING_KEY_FILENAME).is_file():
        return model_path.parent.resolve()
    return models_root


def sign_model_artifact(model_path: Path | str, key_dir: Path | str | None = None) -> Path:
    """Compute and atomically store an HMAC-SHA256 signature for a saved model file."""
    p = Path(model_path).resolve()
    if not p.is_file():
        raise ValueError(f"Model file not found to sign: {model_path}")

    models_root = _models_dir().resolve()
    if key_dir is None and p.is_relative_to(models_root) and p.parent != models_root:
        raise ValueError(
            f"Security boundary rejection: Model artifact '{p.name}' must reside directly in '{models_root}'."
        )

    resolved_key_dir = _resolve_signing_key_dir(p, key_dir=key_dir)
    key = _get_or_create_model_signing_key(directory=resolved_key_dir)
    content = p.read_bytes()
    sig = hmac.new(key, content, hashlib.sha256).hexdigest()
    sig_path = p.with_suffix(MODEL_SIGNATURE_SUFFIX)
    sig_data = {
        "model_file": p.name,
        "algo": "hmac-sha256",
        "signature": sig,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    atomic_write(sig_path, json.dumps(sig_data, indent=2), mode="w", encoding="utf-8")
    log_event(logger, "INFO", "model_signature_created", model_file=p.name, algo="hmac-sha256")
    return sig_path


def verify_model_artifact_signature(
    model_path: Path | str,
    content: bytes | None = None,
    key_dir: Path | str | None = None,
) -> bool:
    """Verify cryptographic authenticity and integrity of a model file before deserialization."""
    p = Path(model_path).resolve()
    models_root = _models_dir().resolve()
    if key_dir is None and p.is_relative_to(models_root) and p.parent != models_root:
        return False

    sig_path = p.with_suffix(MODEL_SIGNATURE_SUFFIX)
    if not sig_path.is_file():
        return False
    try:
        sig_data = json.loads(sig_path.read_text(encoding="utf-8"))
        if not isinstance(sig_data, dict):
            return False
        if sig_data.get("algo") != "hmac-sha256":
            return False
        if sig_data.get("model_file") != p.name:
            return False
        expected_sig = sig_data.get("signature", "")
        if not isinstance(expected_sig, str) or not expected_sig:
            return False
        resolved_key_dir = _resolve_signing_key_dir(p, key_dir=key_dir)
        key = _read_existing_signing_key(resolved_key_dir)
        if key is None:
            log_event(
                logger,
                "WARNING",
                "model_signature_rejected",
                model_file=p.name,
                hmac_verified=False,
                reason="missing_signing_key",
            )
            return False
        if content is None:
            content = p.read_bytes()
        actual_sig = hmac.new(key, content, hashlib.sha256).hexdigest()
        matched = hmac.compare_digest(actual_sig, expected_sig)
        log_event(
            logger,
            "INFO" if matched else "WARNING",
            "model_signature_verified" if matched else "model_signature_rejected",
            model_file=p.name,
            hmac_verified=matched,
        )
        return matched
    except Exception as exc:
        log_event(
            logger,
            "WARNING",
            "model_signature_rejected",
            model_file=p.name,
            hmac_verified=False,
            error_type=type(exc).__name__,
        )
        return False
