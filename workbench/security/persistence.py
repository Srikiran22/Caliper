"""Signed model bundle persistence and trust-boundary loading."""

from __future__ import annotations

import datetime
import io
import sys
from pathlib import Path
from typing import Any, Literal, cast, overload

import joblib
import numpy as np
import pandas as pd
import sklearn

import workbench.ml.contracts as contracts
from workbench.config import atomic_write, get_unique_filename
from workbench.config.logging import get_logger, log_event, timed_operation
from workbench.ml.contracts import (
    MODEL_BUNDLE_VERSION,
    ModelArtifactBundle,
)
from workbench.security.model_signing import (
    MODEL_SIGNING_KEY_FILENAME,
    _get_or_create_model_signing_key,
    _models_dir,
    sign_model_artifact,
    verify_model_artifact_signature,
)
from workbench.security.upload_guards import safe_stem

logger = get_logger("ML")

_SAVED_METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "f1_macro",
    "positive_class",
    "positive_precision",
    "positive_recall",
    "positive_f1",
    "positive_support",
    "r2_score",
    "rmse",
    "mae",
    "cv_accuracy_mean",
    "cv_accuracy_std",
    "cv_f1_macro_mean",
    "cv_f1_macro_std",
    "cv_r2_mean",
    "cv_r2_std",
    "cv_rmse_mean",
    "cv_rmse_std",
    "baseline_accuracy",
    "baseline_f1_macro",
    "baseline_r2",
    "baseline_rmse",
    "baseline_mae",
)


def _sklearn_version() -> str | None:
    """Return the active scikit-learn version string if available."""
    try:
        return str(sklearn.__version__)
    except Exception:
        return None


def save_trained_model(
    res: dict[str, Any],
    model_name: str,
    directory: Path | str | None = None,
) -> Path:
    """Serialize a trained model bundle atomically and sign it with HMAC-SHA256."""
    if not res or "pipeline" not in res:
        raise ValueError("No trained model is available to save.")

    target_dir = Path(directory) if directory is not None else _models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = safe_stem(model_name)
    unique_filename = get_unique_filename(f"{safe_name}.joblib", directory=target_dir)
    path = target_dir / unique_filename

    prob_type_str = str(res.get("problem_type") or "").lower()
    canonical_task: Literal["classification", "regression"] = (
        "classification" if "classif" in prob_type_str else "regression"
    )
    raw_classes = res.get("classes")

    bundle: ModelArtifactBundle = {
        "model": res["pipeline"],
        "scaler": None,
        "features": res.get("feature_cols", []),
        "target": str(res.get("target_col") or res.get("target_column") or ""),
        "task": canonical_task,
        "model_name": model_name,
        "model_id": safe_name,
        "bundle_version": MODEL_BUNDLE_VERSION,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": _sklearn_version(),
        "python_version": sys.version.split()[0],
        "pandas_version": str(pd.__version__),
        "numpy_version": str(np.__version__),
        "random_state": res.get("random_state"),
        "test_size": res.get("test_size"),
        "train_rows": res.get("train_size") or res.get("train_rows"),
        "test_rows": res.get("test_size") or res.get("test_rows"),
        "pipeline": res["pipeline"],
        "problem_type": res.get("problem_type"),
        "algorithm": res.get("model_name"),
        "target_col": res.get("target_col") or res.get("target_column"),
        "target_column": res.get("target_column") or res.get("target_col"),
        "feature_cols": res.get("feature_cols", []),
        "numeric_features": res.get("numeric_features", []),
        "decision_threshold": res.get("decision_threshold", 0.50),
        "positive_class": res.get("positive_class"),
        "classes": list(raw_classes) if raw_classes is not None else None,
        "categorical_features": res.get("categorical_features", []),
        "feature_dtypes": res.get("feature_dtypes", {}),
        "categories": res.get("categories", {}),
        "nullable": res.get("nullable", {}),
        "importance_type": res.get("importance_type"),
        "grouped_feature_importances": res.get("grouped_feature_importances", {}),
        "dataset_name": res.get("dataset_name"),
        "dataset_fingerprint": res.get("dataset_fingerprint"),
        "hyperparameters": res.get("hyperparameters", {}),
        "training_config": {
            "problem_type": res.get("problem_type"),
            "algorithm": res.get("model_name"),
            "target_col": res.get("target_col") or res.get("target_column"),
            "target_column": res.get("target_column") or res.get("target_col"),
            "feature_cols": res.get("feature_cols", []),
            "random_state": res.get("random_state"),
            "test_size": res.get("test_size"),
            "test_size_fraction": res.get("test_size_fraction"),
            "test_rows": res.get("test_rows"),
            "cv_scope": res.get("cv_scope", "train_population"),
        },
        "metrics": {key: res[key] for key in _SAVED_METRIC_KEYS if key in res},
    }

    with timed_operation(
        logger,
        "model_save",
        model_file=path.name,
        problem_type=canonical_task,
        algorithm=bundle.get("algorithm"),
    ) as op_fields:
        buf = io.BytesIO()
        joblib.dump(bundle, buf)
        payload = buf.getvalue()
        atomic_write(path, payload, mode="wb")
        sign_dir = target_dir if directory is not None else _models_dir()
        _get_or_create_model_signing_key(directory=sign_dir)
        sign_model_artifact(path, key_dir=sign_dir)
        op_fields["size_bytes"] = len(payload)
    return path


def load_trained_model(
    path: Path | str,
    require_signature: bool = True,
    allowed_dir: Path | str | None = None,
    trusted: bool = False,
) -> ModelArtifactBundle:
    """Load a saved model bundle after enforcing containment, size, and HMAC checks."""
    raw_p = Path(path)
    if ".." in raw_p.parts:
        raise ValueError(f"Security boundary rejection: Path traversal detected in model path: {path}")
    if ":" in raw_p.name or (not raw_p.is_absolute() and (bool(raw_p.drive) or ":" in str(path))):
        raise ValueError(f"Security boundary rejection: Invalid character ':' in model filename: {path}")

    effective_allowed = (Path(allowed_dir) if allowed_dir is not None else _models_dir()).resolve()
    p = raw_p.resolve() if raw_p.is_absolute() else (effective_allowed / raw_p).resolve()

    if not p.is_relative_to(effective_allowed):
        if not trusted:
            raise ValueError(
                f"Security boundary rejection: Model path '{raw_p}' escapes allowed directory '{effective_allowed}'."
            )
        logger.warning(
            "AUDIT OVERRIDE: Loading model bundle '%s' outside allowed directory '%s' with explicit trusted override",
            raw_p.name,
            effective_allowed,
        )
    elif p.parent != effective_allowed and not trusted:
        raise ValueError(
            f"Security boundary rejection: Model artifact '{raw_p}' must reside directly in "
            f"'{effective_allowed}' (subdirectories are not permitted)."
        )

    if not p.exists() or not p.is_file():
        raise ValueError(f"Model file not found: {path}")

    max_file_size = contracts.MAX_MODEL_FILE_SIZE
    size = p.stat().st_size
    if size > max_file_size:
        raise ValueError(
            f"Model file size ({size / (1024 * 1024):.1f} MB) exceeds maximum allowed size "
            f"of {max_file_size / (1024 * 1024):.0f} MB."
        )

    content = p.read_bytes()
    size = len(content)
    if size > max_file_size:
        raise ValueError(
            f"Model file size ({size / (1024 * 1024):.1f} MB) exceeds maximum allowed size "
            f"of {max_file_size / (1024 * 1024):.0f} MB."
        )

    sig_path = p.with_suffix(".joblib.sig")
    authoritative_key_dir = (
        effective_allowed if (effective_allowed / MODEL_SIGNING_KEY_FILENAME).is_file() else _models_dir()
    )
    if not trusted:
        if require_signature:
            if not sig_path.is_file():
                raise ValueError(
                    f"Security trust boundary rejection: Untrusted model file '{p.name}'. "
                    "The model lacks a cryptographic authenticity signature from this application. "
                    "Joblib/pickle deserialization is blocked to protect against arbitrary code execution."
                )
            if not verify_model_artifact_signature(p, content=content, key_dir=authoritative_key_dir):
                raise ValueError(
                    f"Security integrity violation: Cryptographic signature verification failed for model '{p.name}'. "
                    "The file has been modified, tampered with, or signed with an untrusted key. "
                    "Deserialization blocked."
                )
        elif sig_path.is_file() and not verify_model_artifact_signature(
            p, content=content, key_dir=authoritative_key_dir
        ):
            raise ValueError(
                f"Security integrity violation: Cryptographic signature verification failed for model '{p.name}'. "
                "The file has been modified, tampered with, or signed with an untrusted key. "
                "Deserialization blocked."
            )
    else:
        logger.warning("AUDIT OVERRIDE: Loading model bundle '%s' with explicit trusted override", p.name)

    # Deserializing verified in-memory bytes prevents TOCTOU swaps between signature check and load.
    bundle = joblib.load(io.BytesIO(content))
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("The selected file is not a valid Caliper model bundle.")

    bundle_ver = bundle.get("bundle_version", 1)
    if not isinstance(bundle_ver, int) or bundle_ver < 1 or bundle_ver > MODEL_BUNDLE_VERSION:
        raise ValueError(
            f"Model bundle version {bundle_ver} is newer than supported version {MODEL_BUNDLE_VERSION}."
            if isinstance(bundle_ver, int) and bundle_ver > MODEL_BUNDLE_VERSION
            else f"Model bundle version {bundle_ver} is unsupported."
        )

    saved_version = bundle.get("sklearn_version")
    if saved_version and saved_version != _sklearn_version():
        bundle["sklearn_version_mismatch"] = True
        log_event(
            logger,
            "WARNING",
            "model_sklearn_version_mismatch",
            model_file=p.name,
            saved_version=saved_version,
            runtime_version=_sklearn_version(),
        )
    log_event(
        logger,
        "INFO",
        "model_loaded",
        model_file=p.name,
        size_bytes=size,
        trusted_override=trusted,
        problem_type=bundle.get("problem_type"),
    )
    return cast(ModelArtifactBundle, bundle)


@overload
def list_saved_models(include_trust_status: Literal[False] = False) -> list[str]: ...


@overload
def list_saved_models(include_trust_status: Literal[True]) -> list[tuple[str, str]]: ...


@overload
def list_saved_models(include_trust_status: bool = False) -> list[str] | list[tuple[str, str]]: ...


def list_saved_models(include_trust_status: bool = False) -> list[str] | list[tuple[str, str]]:
    """List saved `.joblib` model files in `MODELS_DIR`, newest first."""
    models_dir = _models_dir()
    if not models_dir.exists():
        return []
    models = sorted(
        (p.name for p in models_dir.glob("*.joblib")),
        key=lambda name: -(models_dir / name).stat().st_mtime,
    )
    if not include_trust_status:
        return models

    results: list[tuple[str, str]] = []
    for name in models:
        p = models_dir / name
        sig_p = p.with_suffix(".joblib.sig")
        if not sig_p.is_file():
            status = "Unsigned"
        elif verify_model_artifact_signature(p, key_dir=models_dir):
            status = "Trusted"
        else:
            status = "Invalid signature"
        results.append((name, status))
    return results
