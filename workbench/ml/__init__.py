"""Workbench ML package: leak-free training, evaluation, thresholds, inference, and CLI export."""

from __future__ import annotations

from workbench.ml.contracts import (
    MAX_MODEL_FILE_SIZE,
    ML_MAX_TRAIN_CELLS,
    MODEL_BUNDLE_VERSION,
    ModelArtifactBundle,
    ModelEvaluationMetrics,
)
from workbench.ml.evaluation import evaluate_classification, evaluate_regression
from workbench.ml.export import generate_standalone_inference_code
from workbench.ml.features import (
    _datetime_to_epoch,
    _non_finite_columns,
    coerce_and_validate_inference_features,
    detect_problem_type,
    is_likely_id_column,
)
from workbench.ml.importances import extract_feature_importances, extract_hyperparameters
from workbench.ml.inference import detect_inference_category_drift, predict_with_model
from workbench.ml.thresholds import (
    apply_binary_threshold,
    evaluate_threshold_metrics,
    infer_default_positive_class,
    resolve_positive_class,
)
from workbench.ml.training import train_and_evaluate_model

__all__ = [
    "MAX_MODEL_FILE_SIZE",
    "ML_MAX_TRAIN_CELLS",
    "MODEL_BUNDLE_VERSION",
    "ModelArtifactBundle",
    "ModelEvaluationMetrics",
    "_datetime_to_epoch",
    "_non_finite_columns",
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
    "infer_default_positive_class",
    "is_likely_id_column",
    "predict_with_model",
    "resolve_positive_class",
    "train_and_evaluate_model",
]
