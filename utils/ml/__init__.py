"""Caliper ML package: leak-free training, evaluation, thresholds, drift, and signed export."""

from __future__ import annotations

from utils.ml.contracts import (
    MAX_MODEL_FILE_SIZE,
    ML_MAX_TRAIN_CELLS,
    MODEL_BUNDLE_VERSION,
    ModelArtifactBundle,
    ModelEvaluationMetrics,
)
from utils.ml.evaluation import (
    evaluate_classification,
    evaluate_regression,
)
from utils.ml.export import generate_standalone_inference_code
from utils.ml.features import (
    _datetime_to_epoch,
    _non_finite_columns,
    coerce_and_validate_inference_features,
    detect_problem_type,
    is_likely_id_column,
)
from utils.ml.importances import extract_feature_importances, extract_hyperparameters
from utils.ml.inference import detect_inference_category_drift, predict_with_model
from utils.ml.persistence import (
    _sklearn_version,
    list_saved_models,
    load_trained_model,
    save_trained_model,
)
from utils.ml.thresholds import (
    apply_binary_threshold,
    evaluate_threshold_metrics,
    infer_default_positive_class,
    resolve_positive_class,
)
from utils.ml.training import train_and_evaluate_model
from utils.model_security import (
    _CACHED_MODEL_KEY,
    _MODEL_KEY_LOCK,
    _MODEL_KEY_PATH,
    MODEL_SIGNATURE_SUFFIX,
    MODEL_SIGNING_KEY_FILENAME,
    _get_or_create_model_signing_key,
    sign_model_artifact,
    verify_model_artifact_signature,
)
from utils.paths import MODELS_DIR, get_unique_filename, safe_stem

__all__ = [
    "MAX_MODEL_FILE_SIZE",
    "ML_MAX_TRAIN_CELLS",
    "MODELS_DIR",
    "MODEL_BUNDLE_VERSION",
    "MODEL_SIGNATURE_SUFFIX",
    "MODEL_SIGNING_KEY_FILENAME",
    "ModelArtifactBundle",
    "ModelEvaluationMetrics",
    "_CACHED_MODEL_KEY",
    "_MODEL_KEY_LOCK",
    "_MODEL_KEY_PATH",
    "_datetime_to_epoch",
    "_get_or_create_model_signing_key",
    "_non_finite_columns",
    "_sklearn_version",
    "apply_binary_threshold",
    "coerce_and_validate_inference_features",
    "detect_inference_category_drift",
    "detect_problem_type",
    "evaluate_classification",
    "evaluate_regression",
    "evaluate_threshold_metrics",
    "extract_feature_importances",
    "extract_hyperparameters",
    "generate_standalone_inference_code",
    "get_unique_filename",
    "infer_default_positive_class",
    "is_likely_id_column",
    "list_saved_models",
    "load_trained_model",
    "predict_with_model",
    "resolve_positive_class",
    "safe_stem",
    "save_trained_model",
    "sign_model_artifact",
    "train_and_evaluate_model",
    "verify_model_artifact_signature",
]
