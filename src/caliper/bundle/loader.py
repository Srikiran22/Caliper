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
    """Safely deserialize a model only after single-read release-bundle verification passes.

    For a release bundle directory, atomically captures ``model.joblib`` bytes in the exact
    pass that verifies resource limits, the Ed25519 signature against ``keyring``, and
    manifest SHA-256 digests, then loads directly from ``io.BytesIO``, preventing
    verify-to-load TOCTOU swaps.

    Security caveat:
        ``joblib`` relies on Python ``pickle``. A valid Ed25519 signature proves byte integrity
        and trusted-signer provenance; it does not sandbox arbitrary pickle opcodes.

    Args:
        bundle_or_path: Release bundle directory (recommended) or legacy ``.joblib`` path.
        keyring: Pinned ``trusted-keys.json`` keyring required when verifying signed bundles.
        trusted: Required explicit opt-in before loading an unbundled ``.joblib`` file.
        require_signature: Fail if ``manifest.sig`` is missing in a bundle directory.
        now: Optional UTC timestamp override for keyring validity window evaluation.

    Returns:
        Deserialized Python estimator or pipeline object.

    Raises:
        FileNotFoundError: If ``bundle_or_path`` does not exist.
        BundleVerificationError: If signature/hash/bounds fail or ``trusted=False`` for unbundled files.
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
