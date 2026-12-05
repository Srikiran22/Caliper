"""Fail-closed model loader verifying release bundles before deserialization."""

from __future__ import annotations

import datetime
import io
import logging
from pathlib import Path
from typing import Any

import joblib

from caliper.bundle.signing import BundleVerificationError
from caliper.bundle.verify import MAX_BUNDLE_FILE_BYTES, read_verified_artifact_bytes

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

    For a release bundle directory, atomically reads ``model.joblib`` once into memory,
    verifies resource bounds, Ed25519 manifest signature against ``keyring``, and
    SHA-256 digests against the exact in-memory buffer before calling ``joblib.load()``.
    Note: Ed25519 + SHA-256 verification establishes integrity and trusted-signer provenance,
    not sandboxed or harmless execution of arbitrary pickle types.

    For a raw standalone ``.joblib`` file without a bundle manifest, refuses unless
    ``trusted=True`` is explicitly passed and emits a warning.
    """
    target = Path(bundle_or_path)
    if not target.exists():
        raise FileNotFoundError(f"Model bundle or file not found: {target}")

    if target.is_dir():
        _, raw_bytes = read_verified_artifact_bytes(
            target,
            rel_path="model.joblib",
            keyring_path=keyring,
            require_signature=require_signature,
            now=now,
        )
        return joblib.load(io.BytesIO(raw_bytes))

    if not trusted:
        raise BundleVerificationError(
            f"Refusing to deserialize unbundled legacy file {target.name!r} without a verified "
            "release bundle. Pass trusted=True only for artifacts from a trusted local source."
        )

    with target.open("rb") as handle:
        raw_bytes = handle.read(MAX_BUNDLE_FILE_BYTES + 1)
    if len(raw_bytes) > MAX_BUNDLE_FILE_BYTES:
        raise BundleVerificationError(f"Model file {target} exceeds {MAX_BUNDLE_FILE_BYTES} bytes limit.")

    logger.warning(
        "Loading legacy unbundled joblib artifact %s with trusted=True; pickle deserialization executes arbitrary Python types.",
        target,
    )
    return joblib.load(io.BytesIO(raw_bytes))
