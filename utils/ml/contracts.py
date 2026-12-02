"""Typed contracts and resource limits for Caliper ML artifacts."""

from __future__ import annotations

import sys
from typing import Any, Literal, TypedDict

# joblib bundles unpickle arbitrary Python -- only ever load files you (or a
# trusted trainer) produced. See SECURITY.md and README.md.
MODEL_BUNDLE_VERSION = 1

# Training cells above this risk multi-minute hangs in a blocking spinner;
# users can sample or raise the constant consciously.
ML_MAX_TRAIN_CELLS = 5_000_000
MAX_MODEL_FILE_SIZE = 100 * 1024 * 1024  # 100 MB ceiling against decompression bombs


class ModelEvaluationMetrics(TypedDict, total=False):
    """Evaluation metrics dictionary recorded during model training and cross-validation."""

    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    f1_macro: float | None
    positive_class: str | None
    positive_precision: float | None
    positive_recall: float | None
    positive_f1: float | None
    positive_support: int | None
    r2_score: float | None
    rmse: float | None
    mae: float | None
    mse: float | None
    cv_accuracy_mean: float | None
    cv_accuracy_std: float | None
    cv_f1_macro_mean: float | None
    cv_f1_macro_std: float | None
    cv_r2_mean: float | None
    cv_r2_std: float | None
    cv_rmse_mean: float | None
    cv_rmse_std: float | None
    baseline_accuracy: float | None
    baseline_f1_macro: float | None
    baseline_r2: float | None
    baseline_rmse: float | None
    baseline_mae: float | None


class ModelArtifactBundle(TypedDict, total=False):
    """Typed contract for serialized and in-memory model bundles.

    Preserves canonical bundle keys alongside runtime keys consumed by
    the prediction UI, standalone inference export, and test suites.
    """

    model: Any
    scaler: Any | None
    features: list[str]
    target: str
    task: Literal["classification", "regression"]
    metrics: dict[str, float] | ModelEvaluationMetrics
    model_name: str
    model_id: str
    created_at: str

    bundle_version: int
    sklearn_version: str | None
    sklearn_version_mismatch: bool
    python_version: str
    pandas_version: str
    numpy_version: str
    random_state: int | None
    test_size: float | int | None
    test_size_fraction: float | None
    train_rows: int | None
    test_rows: int | None
    pipeline: Any
    problem_type: Literal["Classification", "Regression"] | str | None
    algorithm: str | None
    target_col: str | None
    target_column: str | None
    feature_cols: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    decision_threshold: float
    positive_class: Any
    classes: list[Any] | None
    feature_dtypes: dict[str, str]
    categories: dict[str, list[str]]
    nullable: dict[str, bool]
    importance_type: str | None
    feature_importances: dict[str, float]
    grouped_feature_importances: dict[str, float]
    dataset_name: str | None
    dataset_fingerprint: str | None
    hyperparameters: dict[str, Any]
    training_config: dict[str, Any]


def resolve_ml_limit(attr: str, default: int) -> int:
    """Read an ML limit from the `utils.ml` package namespace when monkeypatched."""
    pkg = sys.modules.get("utils.ml")
    if pkg is not None and hasattr(pkg, attr):
        return int(getattr(pkg, attr))
    return default
