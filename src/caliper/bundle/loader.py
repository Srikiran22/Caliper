"""Fail-closed model loader verifying release bundles before deserialization."""

from __future__ import annotations

import datetime
import io
import logging
from pathlib import Path
from typing import Any

import joblib

from caliper.bundle.signing import BundleVerificationError
from caliper.bundle.verify import MAX_BUNDLE_FILE_BYTES, assert_verified_bundle

logger = logging.getLogger("caliper.bundle")


def load_model(
    bundle_or_path: Path | str,
    keyring: Path | str | None = None,
    *,
    trusted: bool = False,
    require_signature: bool = True,
    now: datetime.datetime | None = None,
) -> Any:
    """Safely load a serialized model only after release-bundle verification passes.

    For a release bundle directory, verifies resource bounds, Ed25519 manifest signature
    against ``keyring``, and all SHA-256 file hashes before reading or calling ``joblib.load()``.
    For a raw standalone ``.joblib`` file without a bundle manifest, refuses unless
    ``trusted=True`` is explicitly passed and emits a warning.
    """
    target = Path(bundle_or_path)
    if not target.exists():
        raise FileNotFoundError(f"Model bundle or file not found: {target}")

    if target.is_dir():
        assert_verified_bundle(
            target,
            keyring_path=keyring,
            require_signature=require_signature,
            now=now,
        )
        model_path = target / "model.joblib"
        if not model_path.is_file():
            raise BundleVerificationError(f"Verified bundle does not contain model.joblib: {target}")
        raw_bytes = model_path.read_bytes()
        return joblib.load(io.BytesIO(raw_bytes))

    if not trusted:
        raise BundleVerificationError(
            f"Refusing to deserialize unbundled legacy file {target.name!r} without a verified "
            "release bundle. Pass trusted=True only for artifacts from a trusted local source."
        )

    size = int(target.stat().st_size)
    if size > MAX_BUNDLE_FILE_BYTES:
        raise BundleVerificationError(f"Model file {target} exceeds {MAX_BUNDLE_FILE_BYTES} bytes limit.")

    logger.warning(
        "Loading legacy unbundled joblib artifact %s with trusted=True; pickle deserialization executes arbitrary Python types.",
        target,
    )
    return joblib.load(io.BytesIO(target.read_bytes()))
