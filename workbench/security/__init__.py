"""Workbench local security: HMAC artifact signing, persistence, privacy screening, and upload guards."""

from __future__ import annotations

from workbench.security.model_signing import (
    _CACHED_MODEL_KEY,
    _MODEL_KEY_LOCK,
    _MODEL_KEY_PATH,
    MODEL_SIGNATURE_SUFFIX,
    MODEL_SIGNING_KEY_FILENAME,
    _get_or_create_model_signing_key,
    sign_model_artifact,
    verify_model_artifact_signature,
)
from workbench.security.persistence import (
    _sklearn_version,
    list_saved_models,
    load_trained_model,
    save_trained_model,
)
from workbench.security.privacy import detect_sensitive_columns
from workbench.security.upload_guards import (
    WINDOWS_RESERVED_NAMES,
    _check_zip_bomb,
    compute_upload_signature,
    enforce_size_limit,
    safe_stem,
)

__all__ = [
    "MODEL_SIGNATURE_SUFFIX",
    "MODEL_SIGNING_KEY_FILENAME",
    "WINDOWS_RESERVED_NAMES",
    "_CACHED_MODEL_KEY",
    "_MODEL_KEY_LOCK",
    "_MODEL_KEY_PATH",
    "_check_zip_bomb",
    "_get_or_create_model_signing_key",
    "_sklearn_version",
    "compute_upload_signature",
    "detect_sensitive_columns",
    "enforce_size_limit",
    "list_saved_models",
    "load_trained_model",
    "safe_stem",
    "save_trained_model",
    "sign_model_artifact",
    "verify_model_artifact_signature",
]
