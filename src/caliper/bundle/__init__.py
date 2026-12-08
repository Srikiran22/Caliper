"""Verifiable release bundles, canonical manifests, Ed25519 signing, and safe model loading."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from caliper.bundle.manifest import (
    build_manifest_payload,
    canonical_json_bytes,
    write_canonical_manifest,
)
from caliper.bundle.model_card import build_model_card
from caliper.bundle.signing import (
    BundleVerificationError,
    TrustedKeyEntry,
    add_key_to_keyring,
    generate_ed25519_keypair,
    load_keyring,
    load_private_signing_key,
    sign_manifest_bytes,
    verify_manifest_signature,
)
from caliper.bundle.verify import (
    VerifyReport,
    assert_verified_bundle,
    read_verified_artifact_bytes,
    verify_bundle,
    verify_bundle_with_evidence,
)

if TYPE_CHECKING:
    from caliper.bundle.loader import load_model
    from caliper.bundle.packager import package_bundle
else:
    _LAZY_EXPORTS: dict[str, tuple[str, str]] = {
        "load_model": ("caliper.bundle.loader", "load_model"),
        "package_bundle": ("caliper.bundle.packager", "package_bundle"),
    }

    def __getattr__(name: str) -> Any:
        target = _LAZY_EXPORTS.get(name)
        if target is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        mod_name, attr_name = target
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value


__all__ = [
    "BundleVerificationError",
    "TrustedKeyEntry",
    "VerifyReport",
    "add_key_to_keyring",
    "assert_verified_bundle",
    "build_manifest_payload",
    "build_model_card",
    "canonical_json_bytes",
    "generate_ed25519_keypair",
    "load_keyring",
    "load_model",
    "load_private_signing_key",
    "package_bundle",
    "read_verified_artifact_bytes",
    "sign_manifest_bytes",
    "verify_bundle",
    "verify_bundle_with_evidence",
    "verify_manifest_signature",
    "write_canonical_manifest",
]
