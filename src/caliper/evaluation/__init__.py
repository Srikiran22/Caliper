"""Leak-free model evaluation, probability calibration, worst-slice analysis, and split comparison."""

from __future__ import annotations

from caliper.evaluation.calibration import compute_calibration_metrics, evaluate_calibration_gate
from caliper.evaluation.classification import evaluate_classification_task
from caliper.evaluation.optimism import CompareSplitsReport, compare_splits
from caliper.evaluation.regression import evaluate_regression_task
from caliper.evaluation.runner import EvaluationReport, evaluate
from caliper.evaluation.slices import evaluate_slices
from caliper.evaluation.thresholds import (
    evaluate_classification_metrics,
    infer_default_positive_class,
    resolve_positive_class,
    select_oof_threshold,
    validate_binary_threshold,
    validate_probability_array,
)

__all__ = [
    "CompareSplitsReport",
    "EvaluationReport",
    "compare_splits",
    "compute_calibration_metrics",
    "evaluate",
    "evaluate_calibration_gate",
    "evaluate_classification_metrics",
    "evaluate_classification_task",
    "evaluate_regression_task",
    "evaluate_slices",
    "infer_default_positive_class",
    "resolve_positive_class",
    "select_oof_threshold",
    "validate_binary_threshold",
    "validate_probability_array",
]
