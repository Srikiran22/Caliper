"""Batch inference execution with schema validation and category drift screening."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from workbench.config.logging import get_logger, log_event, timed_operation
from workbench.ml.contracts import ModelArtifactBundle
from workbench.ml.features import coerce_and_validate_inference_features
from workbench.ml.thresholds import apply_binary_threshold

logger = get_logger("ML")


def detect_inference_category_drift(
    X: pd.DataFrame,
    known_categories: Mapping[str, Sequence[Any]] | None,
) -> dict[str, list[str]]:
    """Return sorted unseen categorical levels per feature compared to training categories."""
    if not known_categories:
        return {}

    category_drift: dict[str, list[str]] = {}
    for col, known_vals in known_categories.items():
        if col not in X.columns:
            continue
        observed_vals = set(X[col].dropna().astype(str).unique())
        known_set = {str(v) for v in known_vals}
        unseen = sorted(observed_vals - known_set)
        if unseen:
            category_drift[col] = unseen
    return category_drift


def predict_with_model(
    bundle: ModelArtifactBundle | dict[str, Any],
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    threshold_override: float | None = None,
) -> pd.DataFrame:
    """Validate input features, score with threshold support, and annotate category drift."""
    problem_type = bundle.get("problem_type")
    algorithm = bundle.get("algorithm") or bundle.get("model_name")
    with timed_operation(
        logger,
        "batch_inference",
        problem_type=problem_type,
        algorithm=algorithm,
        row_count=len(df),
    ) as op_fields:
        X = coerce_and_validate_inference_features(df, bundle, feature_cols=feature_cols)

        pipeline = bundle["pipeline"]
        classes = bundle.get("classes")
        raw_threshold = (
            threshold_override if threshold_override is not None else bundle.get("decision_threshold", 0.50)
        )
        threshold = float(raw_threshold) if raw_threshold is not None else 0.50

        if (
            problem_type == "Classification"
            and classes is not None
            and len(classes) == 2
            and hasattr(pipeline, "predict_proba")
        ):
            predictions = apply_binary_threshold(
                pipeline,
                X,
                classes=classes,
                threshold=threshold,
                positive_class=bundle.get("positive_class"),
            )
        else:
            predictions = pipeline.predict(X)

        output = df.copy()
        category_drift = detect_inference_category_drift(X, bundle.get("categories"))
        op_fields["drifted_categorical_cols"] = len(category_drift)
        if category_drift:
            log_event(
                logger,
                "WARNING",
                "inference_category_drift",
                drifted_columns=sorted(category_drift.keys()),
                drifted_column_count=len(category_drift),
            )
            output.attrs["category_drift"] = category_drift

        label = "prediction"
        suffix = 2
        while label in output.columns:
            label = f"prediction_{suffix}"
            suffix += 1
        output[label] = predictions
        return output
