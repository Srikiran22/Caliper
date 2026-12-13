import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from workbench.ml import (
    evaluate_threshold_metrics,
    predict_with_model,
)


class TestDecisionThreshold(unittest.TestCase):
    def setUp(self):
        X = pd.DataFrame({"feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})
        y = np.array(["No", "No", "No", "No", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes"])
        pipe = Pipeline([("clf", LogisticRegression())])
        pipe.fit(X, y)
        self.bundle = {
            "pipeline": pipe,
            "feature_cols": ["feat1"],
            "target_column": "churn",
            "problem_type": "Classification",
            "classes": ["No", "Yes"],
            "positive_class": "Yes",
            "decision_threshold": 0.50,
        }
        self.X_test = X

    def test_predict_with_default_threshold(self):
        preds = predict_with_model(self.bundle, self.X_test)
        self.assertEqual(len(preds), len(self.X_test))

    def test_predict_with_threshold_override(self):
        preds_high = predict_with_model(self.bundle, self.X_test, threshold_override=0.95)
        preds_low = predict_with_model(self.bundle, self.X_test, threshold_override=0.10)
        yes_high = sum(1 for p in preds_high if p == "Yes")
        yes_low = sum(1 for p in preds_low if p == "Yes")
        self.assertLessEqual(yes_high, yes_low)

    def test_evaluate_threshold_metrics(self):
        y_true = np.array(["No", "No", "Yes", "Yes"])
        y_proba = np.array([0.1, 0.4, 0.6, 0.8])
        metrics = evaluate_threshold_metrics(
            y_true, y_proba, classes=["No", "Yes"], threshold=0.5, positive_class="Yes"
        )
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertIn("mcc", metrics)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["mcc"], 1.0)

    def test_threshold_metrics_imbalanced_mcc(self):
        y_true = np.array([0, 0, 0, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
        metrics_high = evaluate_threshold_metrics(y_true, y_proba, classes=[0, 1], threshold=0.8, positive_class=1)
        metrics_low = evaluate_threshold_metrics(y_true, y_proba, classes=[0, 1], threshold=0.2, positive_class=1)
        self.assertIn("mcc", metrics_high)
        self.assertIn("mcc", metrics_low)
        self.assertIsInstance(metrics_high["mcc"], float)

    def test_workbench_uses_sdk_positive_class_resolution_on_reversed_and_unknown_labels(self):
        from caliper.evaluation import resolve_positive_class as sdk_resolve
        from workbench.ml.thresholds import apply_binary_threshold
        from workbench.ml.thresholds import resolve_positive_class as wb_resolve

        self.assertEqual(wb_resolve(["yes", "no"]), sdk_resolve(["yes", "no"]))
        self.assertEqual(wb_resolve(["yes", "no"]), "yes")
        with self.assertRaises(ValueError):
            wb_resolve(["yes", "no"], positive_class="unknown")
        with self.assertRaises(ValueError):
            apply_binary_threshold(
                self.bundle["pipeline"], self.X_test, classes=["No", "Yes"], positive_class="unknown"
            )

    def test_apply_binary_threshold_aligns_with_estimator_classes_and_restricts_fallback(self):
        from workbench.ml.thresholds import apply_binary_threshold

        class _ReversedProbaEstimator:
            classes_ = np.array(["No", "Yes"])

            def predict_proba(self, X):
                # Column 0 = P("No") = 0.9, Column 1 = P("Yes") = 0.1
                return np.tile(np.array([[0.9, 0.1]]), (len(X), 1))

            def predict(self, X):
                return np.array(["No"] * len(X))

        # Caller passes classes in reversed order ["Yes", "No"]; probabilities must align to classes_ (["No", "Yes"]).
        preds = apply_binary_threshold(
            _ReversedProbaEstimator(),
            self.X_test.iloc[:3],
            classes=["Yes", "No"],
            threshold=0.2,
            positive_class="Yes",
        )
        self.assertEqual(preds.tolist(), ["No", "No", "No"])

        # Missing/unsupported predict_proba cleanly falls back to predict()
        class _NoProbaEstimator:
            classes_ = np.array(["No", "Yes"])

            def predict(self, X):
                return np.array(["Yes"] * len(X))

        self.assertEqual(
            apply_binary_threshold(_NoProbaEstimator(), self.X_test.iloc[:2], classes=["No", "Yes"]).tolist(),
            ["Yes", "Yes"],
        )

        class _UnsupportedProbaEstimator(_NoProbaEstimator):
            def predict_proba(self, X):
                raise NotImplementedError("probabilities unsupported")

        self.assertEqual(
            apply_binary_threshold(_UnsupportedProbaEstimator(), self.X_test.iloc[:2], classes=["No", "Yes"]).tolist(),
            ["Yes", "Yes"],
        )

        # Runtime/shape/value errors inside predict_proba or mismatched classes must NOT be swallowed
        class _BrokenProbaEstimator(_NoProbaEstimator):
            def predict_proba(self, X):
                raise ValueError("feature transform failure")

        with self.assertRaisesRegex(ValueError, "feature transform failure"):
            apply_binary_threshold(_BrokenProbaEstimator(), self.X_test.iloc[:2], classes=["No", "Yes"])

        class _BadShapeProbaEstimator(_NoProbaEstimator):
            def predict_proba(self, X):
                return np.ones((len(X), 3))

        with self.assertRaises(ValueError):
            apply_binary_threshold(_BadShapeProbaEstimator(), self.X_test.iloc[:2], classes=["No", "Yes"])

        with self.assertRaises(ValueError):
            apply_binary_threshold(_ReversedProbaEstimator(), self.X_test.iloc[:2], classes=["A", "B"])

    def test_evaluate_threshold_metrics_validates_threshold_and_probabilities(self):
        y_true = np.array(["No", "No", "Yes", "Yes"])
        y_proba = np.array([0.1, 0.4, 0.6, 0.8])

        # Inclusive 0.0 and 1.0 are valid
        self.assertIn("accuracy", evaluate_threshold_metrics(y_true, y_proba, ["No", "Yes"], threshold=0.0))
        self.assertIn("accuracy", evaluate_threshold_metrics(y_true, y_proba, ["No", "Yes"], threshold=1.0))

        for bad_thr in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                evaluate_threshold_metrics(y_true, y_proba, ["No", "Yes"], threshold=bad_thr)

        for bad_proba in (
            np.array([0.1, np.nan, 0.6, 0.8]),
            np.array([0.1, np.inf, 0.6, 0.8]),
            np.array([-0.1, 0.4, 0.6, 1.2]),
        ):
            with self.assertRaises(ValueError):
                evaluate_threshold_metrics(y_true, bad_proba, ["No", "Yes"], threshold=0.5)
