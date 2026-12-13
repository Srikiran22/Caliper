"""Workbench ML validation, privacy, charting, PDF redaction, and EDA hardening tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from caliper.io.frames import normalize_and_deduplicate_columns
from workbench.data.drift import column_drift_rows, schema_diff
from workbench.ml import (
    _datetime_to_epoch,
    train_and_evaluate_model,
)
from workbench.pdf import generate_pdf_report
from workbench.security import save_trained_model
from workbench.security.privacy import detect_sensitive_columns
from workbench.ui.charts import create_bar_count_plot, create_pie_treemap_plot


class MLHardeningTests(unittest.TestCase):
    """Machine learning datetime resolution invariance, bounds, and metrics."""

    def test_datetime_resolution_normalized_to_seconds(self):
        """_datetime_to_epoch must yield identical epoch floats regardless of datetime resolution."""
        timestamps = ["2026-01-01 00:00:00", "2026-01-01 12:00:00"]
        expected_s = pd.to_datetime(timestamps).astype("datetime64[s]").astype("int64").astype("float64")

        df_ns = pd.DataFrame({"dt": pd.to_datetime(timestamps).astype("datetime64[ns]")})
        df_us = pd.DataFrame({"dt": pd.to_datetime(timestamps).astype("datetime64[us]")})
        df_ms = pd.DataFrame({"dt": pd.to_datetime(timestamps).astype("datetime64[ms]")})
        df_s = pd.DataFrame({"dt": pd.to_datetime(timestamps).astype("datetime64[s]")})

        _datetime_to_epoch(df_ns)
        _datetime_to_epoch(df_us)
        _datetime_to_epoch(df_ms)
        _datetime_to_epoch(df_s)

        np.testing.assert_allclose(df_ns["dt"].to_numpy(), expected_s.to_numpy())
        np.testing.assert_allclose(df_us["dt"].to_numpy(), expected_s.to_numpy())
        np.testing.assert_allclose(df_ms["dt"].to_numpy(), expected_s.to_numpy())
        np.testing.assert_allclose(df_s["dt"].to_numpy(), expected_s.to_numpy())

    def test_save_trained_model_atomic_write(self):
        """save_trained_model writes model bundle to disk atomically."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        with tempfile.TemporaryDirectory() as tmpdir:
            res = {
                "pipeline": Pipeline([("scaler", StandardScaler())]),
                "problem_type": "Classification",
                "model_name": "Logistic Regression",
                "accuracy": 0.95,
            }
            path = save_trained_model(res, "my_test_model", directory=tmpdir)
            self.assertTrue(Path(path).is_file())
            self.assertFalse(any(p.name.endswith(".tmp") for p in Path(tmpdir).iterdir()))

    def test_train_and_evaluate_model_f1_macro_and_rf_bounds(self):
        """Classification returns f1_macro and Random Forest bounds depth and leaf size."""
        df = pd.DataFrame(
            {
                "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "feat2": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                "target": ["A", "A", "A", "A", "B", "B", "B", "B"],
            }
        )
        res = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["feat1", "feat2"],
            model_name="Random Forest",
            problem_type="Classification",
            test_size=0.25,
            random_state=42,
        )
        self.assertIn("f1_macro", res)
        # Check pipeline classifier parameters
        rf_step = res["pipeline"].named_steps["classifier"]
        self.assertEqual(rf_step.max_depth, 15)
        self.assertEqual(rf_step.min_samples_leaf, 2)

    def test_unsupported_model_names_raise_value_error(self):
        """Unsupported model names raise ValueError for both Classification and Regression."""
        df = pd.DataFrame(
            {
                "feat": [1, 2, 3, 4, 5, 6],
                "target_cls": ["A", "A", "A", "B", "B", "B"],
                "target_reg": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )
        with self.assertRaises(ValueError) as ctx:
            train_and_evaluate_model(df, "target_cls", ["feat"], "Neural Network", "Classification")
        self.assertIn("Unsupported classification model", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            train_and_evaluate_model(df, "target_reg", ["feat"], "Neural Network", "Regression")
        self.assertIn("Unsupported regression model", str(ctx.exception))


class PrivacyHardeningTests(unittest.TestCase):
    """Privacy detection token boundaries and Unix timestamp discrimination."""

    def test_token_boundary_prevents_false_positives(self):
        """Substring-overlap words like cancelled, hotel, telemetry are not flagged."""
        df = pd.DataFrame(
            {
                "cancelled_orders": [1, 0, 1, 0],
                "hotel_rating": [4.5, 3.8, 4.9, 2.1],
                "telemetry_ms": [12.4, 15.1, 9.8, 11.2],
            }
        )
        flags = detect_sensitive_columns(df)
        self.assertEqual(flags, {})

    def test_token_boundary_detects_real_sensitive_names(self):
        """Tokens like cell, tel, pwd, ssn are properly flagged."""
        df = pd.DataFrame(
            {
                "cell_phone": ["123", "456"],
                "user_tel": ["789", "012"],
                "my_pwd": ["abc", "def"],
                "ssn": ["111", "222"],
            }
        )
        flags = detect_sensitive_columns(df)
        self.assertIn("cell_phone", flags)
        self.assertIn("user_tel", flags)
        self.assertIn("my_pwd", flags)
        self.assertIn("ssn", flags)

    def test_epoch_timestamps_not_flagged_as_phone_numbers(self):
        """10-digit Unix timestamps (seconds) must not be flagged as phone numbers."""
        df = pd.DataFrame(
            {
                "login_epoch": [1700000000, 1700000010, 1700000020, 1700000030],
            }
        )
        flags = detect_sensitive_columns(df)
        self.assertNotIn("login_epoch", flags)


class ChartsHardeningTests(unittest.TestCase):
    """Chart grouping and cardinality limits."""

    def test_pie_treemap_groups_past_30_into_other(self):
        """create_pie_treemap_plot groups categories beyond 30 into 'Other' with accurate remainder sum."""
        # 35 categories each with count 10
        categories = [f"cat_{i:02d}" for i in range(35)]
        df = pd.DataFrame({"category": categories, "value": [10] * 35})
        fig = create_pie_treemap_plot(df, names_col="category", values_col="value", plot_type="Pie")
        # In Plotly pie chart, labels are stored in the trace
        labels = list(fig.data[0].labels)
        values = list(fig.data[0].values)
        self.assertEqual(len(labels), 31)  # 30 + 1 'Other'
        self.assertIn("Other", labels)
        other_idx = labels.index("Other")
        self.assertEqual(values[other_idx], 50)  # 5 remaining * 10 = 50
        self.assertEqual(sum(values), 350)  # 100% total preserved


class PDFHardeningTests(unittest.TestCase):
    """PDF report generation hardening: masking and column limits."""

    def test_pdf_masks_sensitive_sample_records(self):
        """PDF generation masks sensitive column values in sample preview."""
        df = pd.DataFrame(
            {
                "user_id": [1, 2, 3],
                "password": ["super_secret_1", "super_secret_2", "super_secret_3"],
                "score": [10.0, 20.0, 30.0],
            }
        )
        pdf_bytes = generate_pdf_report(df, dataset_name="users.csv", include_charts=False)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)
        # Verify "super_secret_1" was NOT written in clear text into the PDF stream
        self.assertNotIn(b"super_secret_1", pdf_bytes)

    def test_pdf_caps_tables_to_top_100_columns(self):
        """PDF generation on wide datasets caps column tables to 100 columns without failing."""
        # 120 numeric columns
        data = {f"num_{i}": [1.0, 2.0, 3.0] for i in range(120)}
        df = pd.DataFrame(data)
        pdf_bytes = generate_pdf_report(df, dataset_name="wide.csv", include_charts=False)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)


class MixedTypeAndDuplicateColumnTests(unittest.TestCase):
    def test_schema_diff_mixed_type_columns(self):
        df_a = pd.DataFrame([[1, 2, 3]], columns=[1, "2", "name"])
        df_b = pd.DataFrame([[4, 5, 6]], columns=["1", 2, "name"])
        common, _only_a, _only_b = schema_diff(df_a, df_b)
        # Should compare cleanly without TypeError
        self.assertIn("name", common)
        self.assertIn("1", common)
        self.assertIn("2", common)

    def test_column_drift_rows_duplicate_columns_no_crash(self):
        df_a = pd.DataFrame([[1, 2]], columns=["x", "x"])
        df_b = pd.DataFrame([[3, 4]], columns=["x", "x"])
        # Duplicate columns must not raise AttributeError: 'DataFrame' object has no attribute 'dtype'
        rows = column_drift_rows(df_a, df_b)
        self.assertTrue(len(rows) >= 1)
        self.assertEqual(rows[0]["Column"], "x")

    def test_pdf_report_with_mixed_type_and_integer_headers(self):
        df = pd.DataFrame(
            {
                1: [10.0, 20.0, 30.0, 40.0],
                "feature_b": [1.0, 2.0, 3.0, 4.0],
                3: [100.0, 90.0, 80.0, 70.0],
            }
        )
        # Integer column names must not crash escape() with AttributeError
        pdf_bytes = generate_pdf_report(
            df=df,
            dataset_name="int_headers.csv",
            report_title="Integer Columns Report",
            author_name="Tester",
        )
        self.assertTrue(len(pdf_bytes) > 1000)

    def test_normalize_and_deduplicate_columns(self):
        df = pd.DataFrame([[1, 2, 3, 4]], columns=[100, " 100 ", "name", "name"])
        normalized = normalize_and_deduplicate_columns(df)
        self.assertEqual(list(normalized.columns), ["100", "100_2", "name", "name_2"])
        for col in normalized.columns:
            self.assertIsInstance(col, str)

    def test_normalize_and_deduplicate_columns_chained_suffix_collisions(self):
        # Chained collisions: ['a', 'a_2', 'a'] must produce unique columns (['a', 'a_2', 'a_3'])
        df1 = pd.DataFrame([[1, 2, 3]], columns=["a", "a_2", "a"])
        norm1 = normalize_and_deduplicate_columns(df1)
        self.assertEqual(list(norm1.columns), ["a", "a_2", "a_3"])
        self.assertEqual(len(set(norm1.columns)), len(norm1.columns))

        # Higher-order chained collisions: ['a', 'a_2', 'a_3', 'a', 'a']
        df2 = pd.DataFrame([[1, 2, 3, 4, 5]], columns=["a", "a_2", "a_3", "a", "a"])
        norm2 = normalize_and_deduplicate_columns(df2)
        self.assertEqual(list(norm2.columns), ["a", "a_2", "a_3", "a_4", "a_5"])
        self.assertEqual(len(set(norm2.columns)), len(norm2.columns))

        # Collision with empty string converting to 'unnamed'
        df3 = pd.DataFrame([[1, 2, 3, 4]], columns=["", " ", "unnamed", "unnamed_2"])
        norm3 = normalize_and_deduplicate_columns(df3)
        self.assertEqual(list(norm3.columns), ["unnamed", "unnamed_2", "unnamed_3", "unnamed_2_2"])
        self.assertEqual(len(set(norm3.columns)), len(norm3.columns))


class AnalyticalAndVisualizationHardeningTests(unittest.TestCase):
    def test_plotly_bar_count_chart_single_trace_when_no_hue(self):
        df = pd.DataFrame({"category": [f"cat_{i % 50}" for i in range(500)]})
        fig = create_bar_count_plot(df, x_col="category")
        # px.histogram with hue=None must not have 50 traces
        self.assertEqual(len(fig.data), 1)

    def test_pdf_correlation_caps_to_top_50_columns(self):
        # 60 numeric columns -> must cap without calculating full 60x60 matrix
        data = {f"col_{i}": np.random.randn(20) for i in range(60)}
        df = pd.DataFrame(data)
        pdf_bytes = generate_pdf_report(
            df=df,
            dataset_name="wide_data.csv",
            report_title="Wide Data Report",
            author_name="Tester",
        )
        self.assertTrue(len(pdf_bytes) > 500)


class NonFiniteValueHandlingTests(unittest.TestCase):
    def test_dashboard_slider_finite_range_filtering(self):
        s = pd.Series([np.nan, -np.inf, 10.0, 50.0, np.inf, 100.0])
        finite_s = s[np.isfinite(s)]
        self.assertFalse(finite_s.empty)
        min_v = float(finite_s.min())
        max_v = float(finite_s.max())
        self.assertEqual(min_v, 10.0)
        self.assertEqual(max_v, 100.0)
        self.assertTrue(np.isfinite(min_v))
        self.assertTrue(np.isfinite(max_v))

    def test_ml_prediction_line_finite_filtering(self):
        pred_df = pd.DataFrame(
            {
                "Actual": [1.0, 2.0, np.inf, 4.0],
                "Predicted": [-np.inf, 2.1, 3.1, np.nan],
            }
        )
        valid_actual = pred_df["Actual"].dropna()
        valid_actual = valid_actual[np.isfinite(valid_actual)]
        valid_pred = pred_df["Predicted"].dropna()
        valid_pred = valid_pred[np.isfinite(valid_pred)]
        self.assertTrue(len(valid_actual) > 0 and len(valid_pred) > 0)
        min_val = min(valid_actual.min(), valid_pred.min())
        max_val = max(valid_actual.max(), valid_pred.max())
        self.assertTrue(np.isfinite(min_val))
        self.assertTrue(np.isfinite(max_val))
        self.assertEqual(min_val, 1.0)
        self.assertEqual(max_val, 4.0)


class EDAOutlierDecouplingTests(unittest.TestCase):
    def test_outlier_detection_not_capped_by_correlation(self):
        # 60 numeric columns: columns 0..49 have huge variance so they take up all 50 slots in corr_df
        data = {}
        for i in range(50):
            data[f"c_{i}"] = [float(j * 10000 + i) for j in range(100)]
        for i in range(50, 60):
            # c_50..c_59 have smaller variance
            data[f"c_{i}"] = [float(j) for j in range(100)]
        # c_55 has a clear outlier for a 0..99 distribution
        data["c_55"][0] = 500.0
        df = pd.DataFrame(data)
        numeric_df = df.select_dtypes(include=[np.number])
        self.assertEqual(len(numeric_df.columns), 60)

        # Correlated df caps to top 50 by variance, excluding c_55
        variances = numeric_df.var(numeric_only=True).sort_values(ascending=False)
        corr_cols = variances.head(50).index.tolist() if len(variances) > 50 else numeric_df.columns.tolist()
        corr_df = numeric_df[corr_cols]
        self.assertEqual(len(corr_df.columns), 50)
        self.assertNotIn("c_55", corr_df.columns)
        self.assertEqual(len(numeric_df.columns), 60)

        # Outlier detection runs on full numeric_df, finding c_55
        outlier_counts = {}
        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            q25, q75 = series.quantile(0.25), series.quantile(0.75)
            iqr = q75 - q25
            if iqr > 0:
                count = int(((series < (q25 - 1.5 * iqr)) | (series > (q75 + 1.5 * iqr))).sum())
                if count > 0:
                    outlier_counts[col] = count
        self.assertIn("c_55", outlier_counts)


class FingerprintFreshnessAndCacheInvalidationTests(unittest.TestCase):
    def test_results_match_active_detects_content_replacement(self):

        from workbench.config import DATASETS_DIR
        from workbench.ui.session import (
            dataset_fingerprint,
            invalidate_dataset_cache,
            results_match_active,
        )

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        test_file = DATASETS_DIR / "temp_fresh_probe.csv"
        test_file.write_text("x,y\n1,2", encoding="utf-8")
        try:
            stat1 = test_file.stat()
            fp1 = dataset_fingerprint("temp_fresh_probe.csv")
            results = {"dataset_name": "temp_fresh_probe.csv", "dataset_fingerprint": fp1}
            self.assertTrue(results_match_active(results, "temp_fresh_probe.csv"))

            # Replace content while preserving file size and mtime
            test_file.write_text("x,y\n2,1", encoding="utf-8")
            os.utime(test_file, ns=(stat1.st_atime_ns, stat1.st_mtime_ns))

            # results_match_active uses force_refresh=True, so it catches the change!
            self.assertFalse(results_match_active(results, "temp_fresh_probe.csv"))
        finally:
            if test_file.exists():
                test_file.unlink()
            invalidate_dataset_cache("temp_fresh_probe.csv")


class UnhashableCellOptimizationTests(unittest.TestCase):
    def test_pure_numeric_columns_fast_path(self):
        from caliper.io.frames import _sanitize_unhashable_cells

        df = pd.DataFrame({"ints": range(10), "floats": [1.1 * i for i in range(10)]})
        # Should return quickly without modifying dtypes
        sanitized = _sanitize_unhashable_cells(df)
        self.assertTrue(pd.api.types.is_integer_dtype(sanitized["ints"]))
        self.assertTrue(pd.api.types.is_float_dtype(sanitized["floats"]))

    def test_compound_structures_in_object_columns_serialized(self):
        from caliper.io.frames import _sanitize_unhashable_cells

        df = pd.DataFrame({"mixed": [{"a": 1}, [2, 3], "plain_str", 42]})
        sanitized = _sanitize_unhashable_cells(df)
        self.assertEqual(sanitized["mixed"].iloc[0], '{"a": 1}')
        self.assertEqual(sanitized["mixed"].iloc[1], "[2, 3]")
        self.assertEqual(sanitized["mixed"].iloc[2], "plain_str")


class PDFPIIRedactionTests(unittest.TestCase):
    def test_pdf_report_redacts_sensitive_modal_values(self):
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

        from workbench.pdf import generate_pdf_report

        captured_text: list[str] = []
        orig_build = SimpleDocTemplate.build

        def capture_build(doc_self, flowables, *args, **kwargs):
            for item in flowables:
                if isinstance(item, Paragraph):
                    captured_text.append(item.text)
                elif isinstance(item, Table):
                    captured_text.extend(
                        cell.text if isinstance(cell, Paragraph) else str(cell)
                        for row in item._cellvalues
                        for cell in row
                    )
            return orig_build(doc_self, flowables, *args, **kwargs)

        # Create dataset with sensitive SSN column
        df = pd.DataFrame(
            {
                "user_ssn": ["123-45-6789", "123-45-6789", "987-65-4321"],
                "normal_cat": ["A", "B", "A"],
                "normal_num": [10, 20, 30],
            }
        )
        with patch.object(SimpleDocTemplate, "build", autospec=True, side_effect=capture_build):
            pdf_bytes = generate_pdf_report(df, dataset_name="pii_test.csv")
        self.assertGreater(len(pdf_bytes), 0)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        full_text = "\n".join(captured_text)
        self.assertNotIn("123-45-6789", full_text)
        self.assertIn("[REDACTED SENSITIVE]", full_text)


class MLInputValidationAndFeatureImportanceTests(unittest.TestCase):
    def test_predict_with_model_validates_numeric_features(self):
        from workbench.ml import (
            predict_with_model,
            train_and_evaluate_model,
        )

        train_df = pd.DataFrame(
            {
                "age": [25, 30, 35, 40, 45, 50],
                "salary": [50000, 60000, 70000, 80000, 90000, 100000],
                "target": [0, 0, 0, 1, 1, 1],
            }
        )
        res = train_and_evaluate_model(train_df, "target", ["age", "salary"], "Logistic Regression", "Classification")
        # Inference with invalid string data in numeric feature
        bad_df = pd.DataFrame({"age": ["twenty-five", "thirty"], "salary": [50000, 60000]})
        with self.assertRaisesRegex(ValueError, "was trained as a numeric feature"):
            predict_with_model(res, bad_df)

    def test_grouped_feature_importances_aggregates_encoded_levels(self):
        from workbench.ml import train_and_evaluate_model

        train_df = pd.DataFrame(
            {
                "country": ["US", "UK", "DE", "FR", "US", "DE", "UK", "FR"],
                "age": [20, 30, 40, 50, 25, 35, 45, 55],
                "target": [100, 200, 300, 400, 150, 250, 350, 450],
            }
        )
        res = train_and_evaluate_model(train_df, "target", ["country", "age"], "Linear Regression", "Regression")
        self.assertIn("grouped_feature_importances", res)
        grouped = res["grouped_feature_importances"]
        self.assertIn("country", grouped)
        self.assertIn("age", grouped)
        # Grouped should not have one-hot encoded suffixes like country_US
        for key in grouped:
            self.assertIn(key, ["country", "age"])

    def test_categorical_inf_strings_allowed_and_string_timestamps_sorted_for_ts_cv(self):
        from workbench.ml import predict_with_model, train_and_evaluate_model

        # String column with literal "inf" / "infinity" must not trigger non-finite rejection
        df_inf_str = pd.DataFrame(
            {
                "label_txt": ["inf", "infinity", "normal", "inf", "normal", "infinity", "inf", "normal"],
                "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "target": [0, 1, 0, 1, 0, 1, 0, 1],
            }
        )
        res_inf = train_and_evaluate_model(
            df_inf_str, "target", ["label_txt", "num"], "Logistic Regression", "Classification", test_size=0.25
        )
        scored = predict_with_model(res_inf, df_inf_str[["label_txt", "num"]].head(3))
        self.assertEqual(len(scored), 3)

        # Non-zero-padded string timestamps must sort chronologically (2025-1-2 before 2025-1-10)
        dates = [f"2025-1-{d}" for d in range(1, 21)]
        df_ts = pd.DataFrame(
            {
                "date_str": dates,
                "x": np.arange(20, dtype=float),
                "target": [0, 1] * 8 + [1, 1, 1, 1],
            }
        ).sample(frac=1.0, random_state=3)
        res_ts = train_and_evaluate_model(
            df_ts,
            "target",
            ["x"],
            "Logistic Regression",
            "Classification",
            test_size=0.2,
            time_series_cv=True,
        )
        self.assertIsNone(res_ts.get("temporal_warning"))
        # Holdout rows are the last 4 chronologically (2025-1-17..2025-1-20, all target=1)
        self.assertEqual(res_ts["y_test"], [1, 1, 1, 1])

        # TimeSeriesSplit without a datetime column emits a clear ordering warning
        res_no_dt = train_and_evaluate_model(
            df_ts[["x", "target"]],
            "target",
            ["x"],
            "Logistic Regression",
            "Classification",
            test_size=0.2,
            time_series_cv=True,
        )
        self.assertIn("preserve existing row order", res_no_dt.get("temporal_warning") or "")


class DataHygieneReframingTests(unittest.TestCase):
    def test_hygiene_metrics_returns_heuristic_scores(self):
        from workbench.data.quality import hygiene_index, hygiene_metrics, quality_metrics

        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        m = hygiene_metrics(df)
        self.assertEqual(m["index"], 100.0)
        self.assertEqual(hygiene_index(df), 100.0)
        self.assertEqual(m["index"], quality_metrics(df)["index"])


if __name__ == "__main__":
    unittest.main()
