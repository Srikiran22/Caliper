"""Unit tests for feature engineering transforms, Mutual Information, VIF, and ANOVA."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from workbench.data.eda import calculate_anova, calculate_vif
from workbench.data.feature_engineering import (
    compute_mutual_information,
    create_interaction_feature,
    encode_features,
    scale_features,
    transform_power,
)


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.df = pd.DataFrame(
            {
                "num_a": [10.0, 20.0, 30.0, np.nan, 50.0, 60.0],
                "num_b": [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0],
                "cat_low": ["a", "b", "a", "c", "b", "a"],
                "cat_high": [f"lvl_{i}" for i in range(6)],
                "target_bin": ["no", "yes", "no", "yes", "no", "yes"],
                "target_num": rng.normal(10.0, 2.0, size=6),
            }
        )

    def test_scale_features_methods_and_validation(self):
        scaled_std, cols_std = scale_features(self.df, ["num_a"], "standard")
        self.assertEqual(cols_std, ["num_a_scaled"])
        self.assertNotIn("num_a_scaled", self.df.columns)
        self.assertAlmostEqual(float(scaled_std["num_a_scaled"].mean()), 0.0, places=6)

        scaled_mm, cols_mm = scale_features(self.df, ["num_a"], "minmax")
        self.assertEqual(cols_mm, ["num_a_scaled"])
        self.assertAlmostEqual(float(scaled_mm["num_a_scaled"].min()), 0.0, places=6)
        self.assertAlmostEqual(float(scaled_mm["num_a_scaled"].max()), 1.0, places=6)

        scaled_rob, cols_rob = scale_features(self.df, ["num_a"], "robust")
        self.assertEqual(cols_rob, ["num_a_scaled"])

        empty_df, empty_cols = scale_features(pd.DataFrame(), ["num_a"], "standard")
        self.assertTrue(empty_df.empty)
        self.assertEqual(empty_cols, [])

        with self.assertRaises(ValueError):
            scale_features(self.df, ["num_a"], "unknown-scaler")

    def test_encode_features_onehot_collapse_and_ordinal(self):
        onehot_df, onehot_cols = encode_features(self.df, ["cat_high"], "onehot", max_categories=3)
        self.assertEqual(len(onehot_cols), 3)
        self.assertEqual(len(onehot_df), len(self.df))

        ord_df, ord_cols = encode_features(self.df, ["cat_low"], "ordinal")
        self.assertEqual(ord_cols, ["cat_low_encoded"])
        self.assertEqual(len(ord_df["cat_low_encoded"]), len(self.df))

        with self.assertRaises(ValueError):
            encode_features(self.df, ["cat_low"], "target-encoding")

    def test_encode_features_preserves_missing_separately_from_literal_nan_string(self):
        df_nan = pd.DataFrame(
            {
                "cat": ["a", "nan", np.nan, None, pd.NA, "b"],
            }
        )
        oh_df, oh_cols = encode_features(df_nan, ["cat"], "onehot")
        self.assertIn("cat_nan", oh_cols)
        # Only row 1 (literal "nan") should have cat_nan == 1; actual missing rows 2..4 must be 0
        self.assertEqual(oh_df["cat_nan"].tolist(), [0, 1, 0, 0, 0, 0])

        ord_df, _ = encode_features(df_nan, ["cat"], "ordinal")
        encoded = ord_df["cat_encoded"].tolist()
        # Literal "nan" (row 1) has a distinct non-negative category code vs missing sentinel (-2.0) on rows 2..4
        self.assertGreaterEqual(encoded[1], 0.0)
        self.assertEqual(encoded[2], -2.0)
        self.assertEqual(encoded[3], -2.0)
        self.assertEqual(encoded[4], -2.0)

    def test_transform_power_handles_negative_values_and_methods(self):
        log_df, log_cols = transform_power(self.df, ["num_b"], "log1p")
        self.assertEqual(log_cols, ["num_b_log1p"])
        self.assertTrue(np.isfinite(log_df["num_b_log1p"]).all())

        sqrt_df, sqrt_cols = transform_power(self.df, ["num_b"], "sqrt")
        self.assertEqual(sqrt_cols, ["num_b_sqrt"])
        self.assertTrue(np.isfinite(sqrt_df["num_b_sqrt"]).all())

        yj_df, yj_cols = transform_power(self.df, ["num_b"], "yeo-johnson")
        self.assertEqual(yj_cols, ["num_b_yeojohnson"])
        self.assertTrue(np.isfinite(yj_df["num_b_yeojohnson"]).all())

        with self.assertRaises(ValueError):
            transform_power(self.df, ["num_b"], "boxcox-invalid")

    def test_create_interaction_feature_operations(self):
        mult_df, mult_col = create_interaction_feature(self.df, "num_a", "num_b", "multiplication")
        self.assertEqual(mult_col, "num_a_x_num_b")
        self.assertIn(mult_col, mult_df.columns)

        div_df, div_col = create_interaction_feature(self.df, "num_a", "num_b", "ratio")
        self.assertEqual(div_col, "num_a_div_num_b")
        self.assertEqual(float(div_df.loc[1, div_col]), 0.0)

        diff_df, diff_col = create_interaction_feature(self.df, "num_a", "num_b", "difference")
        self.assertEqual(diff_col, "num_a_minus_num_b")
        self.assertAlmostEqual(float(diff_df.loc[0, diff_col]), 15.0)

        sum_df, sum_col = create_interaction_feature(self.df, "num_a", "num_b", "sum")
        self.assertEqual(sum_col, "num_a_plus_num_b")
        self.assertAlmostEqual(float(sum_df.loc[0, sum_col]), 5.0)

        with self.assertRaises(KeyError):
            create_interaction_feature(self.df, "missing", "num_b", "sum")
        with self.assertRaises(ValueError):
            create_interaction_feature(self.df, "num_a", "num_b", "modulo")

    def test_compute_mutual_information_classification_and_regression(self):
        mi_clf = compute_mutual_information(self.df, "target_bin", ["num_a", "num_b"], "Classification")
        self.assertEqual(list(mi_clf.columns), ["Feature", "Mutual Information"])
        self.assertEqual(len(mi_clf), 2)

        mi_reg = compute_mutual_information(self.df, "target_num", ["num_a", "num_b"], "Regression")
        self.assertEqual(len(mi_reg), 2)

        empty_mi = compute_mutual_information(self.df, "missing_target", ["num_a"], "Regression")
        self.assertTrue(empty_mi.empty)


class EDAVIFAndAnovaTests(unittest.TestCase):
    def test_calculate_vif_detects_collinearity_and_handles_small_frames(self):
        df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "x2": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
                "x3": [5.0, 3.0, 7.0, 2.0, 8.0, 1.0],
                "const": [1.0] * 6,
            }
        )
        vif_df = calculate_vif(df, ["x1", "x2", "x3", "const"])
        self.assertEqual(set(vif_df["Feature"]), {"x1", "x2", "x3"})
        self.assertEqual(float(vif_df.loc[vif_df["Feature"] == "x1", "VIF"].iloc[0]), 999.99)
        self.assertIn("High", vif_df["Multicollinearity Severity"].iloc[0])

        self.assertTrue(calculate_vif(df, ["x1"]).empty)
        self.assertTrue(calculate_vif(pd.DataFrame(), ["x1", "x2"]).empty)

    def test_calculate_anova_groups_and_errors(self):
        df = pd.DataFrame(
            {
                "segment": ["A", "A", "A", "B", "B", "B", "C"],
                "spend": [10.0, 12.0, 11.0, 40.0, 42.0, 41.0, 99.0],
            }
        )
        f_stat, p_val, p_fmt, summary = calculate_anova(df, "segment", "spend")
        self.assertGreater(f_stat, 10.0)
        self.assertLess(p_val, 0.001)
        self.assertEqual(p_fmt, "< 0.001")
        self.assertEqual(set(summary["segment"]), {"A", "B"})

        with self.assertRaises(KeyError):
            calculate_anova(df, "missing", "spend")
        with self.assertRaises(ValueError):
            calculate_anova(pd.DataFrame({"segment": ["A", "A", "B"], "spend": [1.0, 2.0, 3.0]}), "segment", "spend")

    def test_calculate_anova_excludes_all_nan_target_groups(self):
        df = pd.DataFrame(
            {
                "segment": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
                "spend": [10.0, 12.0, 11.0, 40.0, 42.0, 41.0, float("nan"), float("nan"), float("nan")],
            }
        )
        f_stat, p_val, _p_fmt, summary = calculate_anova(df, "segment", "spend")
        self.assertFalse(pd.isna(f_stat))
        self.assertFalse(pd.isna(p_val))
        self.assertEqual(set(summary["segment"]), {"A", "B"})

        only_one_valid = pd.DataFrame(
            {
                "segment": ["A", "A", "A", "B", "B", "B"],
                "spend": [10.0, 12.0, 11.0, float("nan"), float("nan"), float("nan")],
            }
        )
        with self.assertRaises(ValueError):
            calculate_anova(only_one_valid, "segment", "spend")

    def test_calculate_vif_and_tukey_and_pdf_handle_non_finite_values(self):
        from workbench.data.eda import detect_tukey_outliers
        from workbench.pdf import generate_pdf_report

        df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0, np.inf],
                "x2": [2.0, 4.1, 5.9, 8.0, 10.1, 12.0],
                "x3": [5.0, 3.0, 7.0, 2.0, 8.0, -np.inf],
            }
        )
        vif_df = calculate_vif(df, ["x1", "x2", "x3"])
        self.assertEqual(len(vif_df), 3)
        self.assertTrue(np.isfinite(vif_df["VIF"]).all())

        tukey = detect_tukey_outliers(df, "x1")
        self.assertTrue(np.isfinite(tukey["q1"]))
        self.assertTrue(np.isfinite(tukey["q3"]))

        pdf_bytes = generate_pdf_report(
            df=df,
            dataset_name="inf_test.csv",
            report_title="Inf Test",
            author_name="Auditor",
            include_charts=False,
        )
        self.assertGreater(len(pdf_bytes), 500)
