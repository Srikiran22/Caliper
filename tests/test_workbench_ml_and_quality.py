"""Workbench ML pipeline, bundle versioning, quality index, preprocessing, and drift table tests."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from workbench.config import resolve_dataset_path
from workbench.data import read_tabular
from workbench.data.batch import merge_frames
from workbench.data.drift import column_drift_rows, schema_diff
from workbench.data.preprocessing import drop_missing_values, fill_missing_values, remove_duplicates
from workbench.data.quality import quality_index, quality_metrics
from workbench.ml import (
    detect_problem_type,
    predict_with_model,
    train_and_evaluate_model,
)
from workbench.pdf import generate_pdf_report
from workbench.security import (
    load_trained_model,
    save_trained_model,
)
from workbench.ui.charts import create_scatter_plot
from workbench.ui.session import (
    dataframe_fingerprint,
)


class CoreUtilityTests(unittest.TestCase):
    def test_problem_type_preserves_continuous_numeric_targets(self):
        df = pd.DataFrame({"target": [1, 2, 3, 4, 5, 6]})
        self.assertEqual(detect_problem_type(df, "target"), "Regression")

    def test_problem_type_identifies_repeated_numeric_labels(self):
        df = pd.DataFrame({"target": [0, 1, 0, 1, 0, 1]})
        self.assertEqual(detect_problem_type(df, "target"), "Classification")

    def test_regression_requires_numeric_target_values(self):
        df = pd.DataFrame(
            {
                "feature": [1, 2, 3, 4],
                "target": ["one", "two", "three", "four"],
            }
        )
        with self.assertRaisesRegex(ValueError, "numeric values"):
            train_and_evaluate_model(df, "target", ["feature"], "Linear Regression", "Regression", test_size=0.5)

    def test_scatter_ignores_bad_size_column(self):
        df = pd.DataFrame(
            {
                "label": ["A", "B", "C"],
                "value": [1, 2, 3],
                "size": [-1, 2, 3],
            }
        )
        figure = create_scatter_plot(df, "label", "value", size_col="size", add_trendline=True)
        self.assertEqual(len(figure.data), 1)

    def test_dataset_path_stays_in_datasets_dir(self):
        with self.assertRaisesRegex(ValueError, "Datasets"):
            resolve_dataset_path("../app.py")

    def test_sqlite_path_with_hash_and_question_mark_reads_tables(self):
        import sqlite3

        from workbench.data import (
            list_sqlite_tables,
            read_sqlite_query,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "data#1.db"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE items (id INTEGER, name TEXT)")
            conn.execute("INSERT INTO items VALUES (1, 'alpha'), (2, 'beta')")
            conn.commit()
            conn.close()

            self.assertEqual(list_sqlite_tables(db_path), ["items"])
            df = read_sqlite_query(db_path, "SELECT * FROM items")
            self.assertEqual(len(df), 2)

    def test_merge_frames_handles_duplicate_columns(self):
        df_a = pd.DataFrame([[1, 2]], columns=["x", "x"])
        df_b = pd.DataFrame({"x": [3]})
        merged = merge_frames([("a.csv", df_a), ("b.csv", df_b)])
        self.assertEqual(len(merged), 2)
        self.assertIn("source_file", merged.columns)


class ModelPersistenceTests(unittest.TestCase):
    def _train(self):
        df = pd.DataFrame(
            {
                "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "target": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        return train_and_evaluate_model(
            df, "target", ["feature"], "Logistic Regression", "Classification", test_size=0.5
        )

    def test_model_save_load_predict_round_trip(self):
        results = self._train()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_trained_model(results, "round trip model", directory=tmp)
            self.assertTrue(Path(path).exists())

            bundle = load_trained_model(path, allowed_dir=tmp)
            self.assertEqual(bundle["problem_type"], "Classification")
            self.assertEqual(bundle["target_col"], "target")

            scoring_df = pd.DataFrame({"feature": [2.5, 6.5], "extra": ["x", "y"]})
            predictions = predict_with_model(bundle, scoring_df)
            self.assertIn("prediction", predictions.columns)
            self.assertEqual(len(predictions), 2)

    def test_predict_rejects_missing_features(self):
        results = self._train()
        with tempfile.TemporaryDirectory() as tmp:
            path = save_trained_model(results, "strict", directory=tmp)
            bundle = load_trained_model(path, allowed_dir=tmp)
            with self.assertRaisesRegex(ValueError, "missing required features"):
                predict_with_model(bundle, pd.DataFrame({"unrelated": [1]}))


class AdversarialInputTests(unittest.TestCase):
    def test_html_duplicate_headers_are_deduplicated(self):
        payload = (
            b"<html><table>"
            b"<tr><th>city</th><th>city</th><th>pop</th></tr>"
            b"<tr><td>paris</td><td>11</td><td>fr</td></tr>"
            b"</table></html>"
        )
        df = read_tabular(payload, filename="dupes.html")
        cols = list(df.columns)
        self.assertEqual(len(cols), len(set(cols)))
        self.assertEqual(cols[0], "city")
        # each column selection must stay a Series with unique names
        self.assertIsInstance(df["city"], pd.Series)
        self.assertIsInstance(df["city_2"], pd.Series)
        self.assertEqual(df["city"].iloc[0], "paris")
        self.assertEqual(df["city_2"].iloc[0], "11")

    def test_merge_picks_free_provenance_name_when_both_taken(self):
        frames = [
            ("a.csv", pd.DataFrame({"source_file": ["x"], "uploaded_file": ["y"], "v": [1]})),
            ("b.csv", pd.DataFrame({"v": [2]})),
        ]
        merged = merge_frames(frames)
        cols = list(merged.columns)
        self.assertEqual(len(cols), len(set(cols)))
        self.assertTrue(cols[0].startswith("source_file"))
        # original data columns preserved untouched
        self.assertEqual(merged["uploaded_file"].iloc[0], "y")
        self.assertEqual(merged[cols[0]].tolist(), ["a.csv", "b.csv"])

    def test_ml_rejects_infinite_feature_values_with_column_names(self):
        df = pd.DataFrame(
            {
                "good": range(12),
                "hot": [1e308 * 10] * 2 + list(range(10)),
                "bin": [i % 2 for i in range(12)],
            }
        )
        with self.assertRaisesRegex(ValueError, "hot"):
            train_and_evaluate_model(
                df, "bin", ["good", "hot"], "Logistic Regression", "Classification", test_size=0.25
            )

    def test_ml_rejects_infinite_regression_target(self):
        df = pd.DataFrame(
            {
                "f": list(range(12)),
                "num": [float("inf")] * 2 + [float(i) for i in range(10)],
            }
        )
        with self.assertRaisesRegex(ValueError, "num"):
            train_and_evaluate_model(df, "num", ["f"], "Linear Regression", "Regression", test_size=0.25)

    def test_pdf_flags_high_cardinality_on_modern_string_dtype(self):
        # pandas >= 3 reads CSV text as StringDtype, not object; the flags
        # must still fire (regression guard for `s.dtype == object` checks)
        from unittest.mock import patch

        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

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

        rows = "id,mostly_empty\n" + "\n".join(f"u{i}," for i in range(30))
        with patch.object(SimpleDocTemplate, "build", autospec=True, side_effect=capture_build):
            pdf_bytes = generate_pdf_report(
                pd.read_csv(io.StringIO(rows)),
                "strings.csv",
                include_charts=False,
            )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        rendered = "\n".join(captured_text)
        self.assertIn("Possible ID/high-cardinality", rendered)
        self.assertIn("High missingness", rendered)

    def test_parquet_round_trip(self):
        source = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        buffer = io.BytesIO()
        source.to_parquet(buffer, index=False)
        df = read_tabular(buffer.getvalue(), filename="data.parquet")
        self.assertEqual(list(df.columns), ["a", "b"])


class QualityIndexTests(unittest.TestCase):
    def test_quality_metrics_math(self):
        df = pd.DataFrame(
            {
                "a": [1, 2, None, 4],
                "b": [None, None, None, None],
            }
        )
        metrics = quality_metrics(df)
        self.assertEqual(metrics["rows"], 4)
        self.assertEqual(metrics["cols"], 2)
        self.assertEqual(metrics["missing_cells"], 5)
        self.assertAlmostEqual(metrics["completeness"], 37.5)
        # all four rows are distinct
        self.assertAlmostEqual(metrics["uniqueness"], 100.0)
        self.assertAlmostEqual(metrics["index"], (37.5 + 100.0) / 2)

    def test_duplicate_rows_lower_uniqueness(self):
        df = pd.DataFrame({"a": [1, 1, 1, 1]})
        metrics = quality_metrics(df)
        self.assertAlmostEqual(metrics["uniqueness"], 25.0)

    def test_index_bounds_hold_for_degenerate_frames(self):
        empty = pd.DataFrame()
        for frame in (empty, pd.DataFrame({"a": [None]})):
            index = quality_index(frame)
            self.assertGreaterEqual(index, 0.0)
            self.assertLessEqual(index, 100.0)

    def test_dashboard_and_pdf_share_one_implementation(self):
        from pathlib import Path

        dashboard_source = Path("pages/dashboard.py").read_text(encoding="utf-8")
        pdf_source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path("workbench/pdf").glob("*.py")))
        self.assertIn("quality_metrics(", dashboard_source)
        self.assertIn("quality_metrics(", pdf_source)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "num": [1.0, np.nan, 3.0, 4.0],
                "cat": ["x", None, "x", "y"],
            }
        )

    def test_mean_imputation(self):
        filled = fill_missing_values(self.df, numeric_strategy="mean")
        self.assertEqual(filled["num"].iloc[1], (1 + 3 + 4) / 3)

    def test_median_and_zero_imputation(self):
        median_filled = fill_missing_values(self.df, numeric_strategy="median")
        self.assertEqual(median_filled["num"].iloc[1], 3.0)
        zero_filled = fill_missing_values(self.df, numeric_strategy="zero")
        self.assertEqual(zero_filled["num"].iloc[1], 0)

    def test_all_null_numeric_column_fills_with_zero(self):
        df = pd.DataFrame({"blank": [np.nan, np.nan]})
        filled = fill_missing_values(df, numeric_strategy="mean")
        self.assertTrue((filled["blank"] == 0).all())

    def test_categorical_mode_and_unknown(self):
        mode_filled = fill_missing_values(self.df, categorical_strategy="mode")
        self.assertEqual(mode_filled["cat"].iloc[1], "x")
        unknown_filled = fill_missing_values(self.df, categorical_strategy="unknown")
        self.assertEqual(unknown_filled["cat"].iloc[1], "Unknown")

    def test_invalid_strategies_raise(self):
        with self.assertRaisesRegex(ValueError, "numeric strategy"):
            fill_missing_values(self.df, numeric_strategy="bogus")
        with self.assertRaisesRegex(ValueError, "categorical strategy"):
            fill_missing_values(self.df, categorical_strategy="bogus")

    def test_remove_duplicates_and_drop_missing(self):
        duped = pd.concat([self.df, self.df], ignore_index=True)
        self.assertEqual(len(remove_duplicates(duped)), 4)
        dropped = drop_missing_values(self.df)
        self.assertEqual(len(dropped), 3)  # only the row with NaNs disappears
        self.assertEqual(list(dropped["num"]), [1.0, 3.0, 4.0])

    def test_fill_missing_values_handles_nullable_extension_dtypes(self):
        df = pd.DataFrame(
            {
                "flag": pd.Series([True, pd.NA, True, False], dtype="boolean"),
                "count": pd.Series([1, 2, pd.NA, 3], dtype="Int64"),
                "score": pd.Series([1.5, pd.NA, 2.5, 4.0], dtype="Float64"),
            }
        )
        filled = fill_missing_values(df, numeric_strategy="mean", categorical_strategy="mode")
        self.assertFalse(filled.isna().any().any())
        self.assertEqual(bool(filled["flag"].iloc[1]), True)
        self.assertAlmostEqual(float(filled["count"].iloc[2]), 2.0)

        frac_int_df = pd.DataFrame({"count": pd.Series([1, 2, pd.NA], dtype="Int64")})
        frac_filled = fill_missing_values(frac_int_df, numeric_strategy="mean")
        self.assertAlmostEqual(float(frac_filled["count"].iloc[2]), 1.5)

    def test_noop_on_empty_frame(self):
        empty = pd.DataFrame()
        self.assertTrue(fill_missing_values(empty).empty)
        self.assertTrue(remove_duplicates(empty).empty)


class CompareLogicTests(unittest.TestCase):
    def test_schema_diff_reports_common_added_removed(self):
        a = pd.DataFrame({"keep": [1], "dropped": [2]})
        b = pd.DataFrame({"keep": [1], "added": [3]})
        common, only_a, only_b = schema_diff(a, b)
        self.assertEqual(common, ["keep"])
        self.assertEqual(only_a, ["dropped"])
        self.assertEqual(only_b, ["added"])

    def test_identical_data_has_ok_flags(self):
        df = pd.DataFrame({"x": [1, 2, 3], "cat": ["a", "b", "a"]})
        rows = column_drift_rows(df, df.copy())
        self.assertTrue(all(row["Flags"] == "OK" for row in rows))

    def test_mean_shift_is_flagged(self):
        a = pd.DataFrame({"x": [10.0] * 5})
        b = pd.DataFrame({"x": [12.0] * 5})  # +20% relative shift
        flags = column_drift_rows(a, b)[0]["Flags"]
        self.assertIn("mean shift +20.0%", flags)

    def test_zero_mean_column_uses_absolute_delta(self):
        a = pd.DataFrame({"x": [-1.0, 1.0, -1.0, 1.0]})  # mean 0
        b = pd.DataFrame({"x": [0.5, 0.5, 0.5, 0.5]})  # mean shift of +1.5
        flags = column_drift_rows(a, b)[0]["Flags"]
        self.assertIn("mean shift", flags)

    def test_dtype_change_flagged(self):
        a = pd.DataFrame({"x": [1, 2, 3, 4]})
        b = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        row = column_drift_rows(a, b)[0]
        self.assertEqual(row["Dtype Match"], "no")
        self.assertIn("dtype", row["Flags"])

    def test_missingness_delta_flagged(self):
        a = pd.DataFrame({"x": [1, 2, 3, 4]})
        b = pd.DataFrame({"x": [1, None, 3, None]})
        flags = column_drift_rows(a, b)[0]["Flags"]
        self.assertIn("missingness Δ+50.0%", flags)

    def test_non_numeric_columns_have_no_mean_fields(self):
        a = pd.DataFrame({"cat": ["a", "b"]})
        row = column_drift_rows(a, a.copy())[0]
        self.assertIsNone(row["Mean A"])
        self.assertIsNone(row["Mean B"])


class MLResourceGuardTests(unittest.TestCase):
    def test_training_refuses_oversized_workloads_with_advice(self):
        from workbench import ml as ML
        from workbench.ml import contracts as ml_contracts

        rows = int(ml_contracts.ML_MAX_TRAIN_CELLS / 2) + 10  # half the limit, one feature
        df = pd.DataFrame(
            {
                "f": range(rows),
                "bin": [i % 2 for i in range(rows)],
            }
        )
        with (
            patch.object(ml_contracts, "ML_MAX_TRAIN_CELLS", rows // 2),
            self.assertRaisesRegex(ValueError, "safety limit"),
        ):
            ML.train_and_evaluate_model(
                df,
                "bin",
                ["f"],
                "Logistic Regression",
                "Classification",
                test_size=0.25,
            )

    def test_normal_sizes_train_unchanged(self):
        from workbench import ml as ML

        df = pd.DataFrame(
            {
                "f": range(40),
                "bin": [i % 2 for i in range(40)],
            }
        )
        results = ML.train_and_evaluate_model(
            df,
            "bin",
            ["f"],
            "Logistic Regression",
            "Classification",
            test_size=0.25,
        )
        self.assertIn("accuracy", results)


class ModelProvenanceTests(unittest.TestCase):
    def _train(self):
        df = pd.DataFrame(
            {
                "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "target": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        return train_and_evaluate_model(
            df, "target", ["feature"], "Logistic Regression", "Classification", test_size=0.5
        )

    def test_results_carry_provenance_metadata(self):
        results = self._train()
        self.assertIn("created_at", results)
        self.assertEqual(results["feature_cols"], ["feature"])
        self.assertEqual(results["target_col"], "target")

    def test_bundle_records_creation_and_sklearn_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_trained_model(self._train(), "meta", directory=tmp)
            bundle = load_trained_model(path, allowed_dir=tmp)
            self.assertIn(bundle["sklearn_version"].split(".")[0], {"1", "2"})
            self.assertIn("created_at", bundle)
            self.assertNotIn("sklearn_version_mismatch", bundle)

    def test_version_mismatch_is_flagged_on_load(self):
        from workbench.security import sign_model_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = save_trained_model(self._train(), "stale", directory=tmp)
            bundle = joblib.load(path)
            bundle["sklearn_version"] = "0.0-fake"
            stale_path = Path(tmp) / "stale_edited.joblib"
            joblib.dump(bundle, stale_path)
            sign_model_artifact(stale_path)

            reloaded = load_trained_model(stale_path, allowed_dir=tmp)
            self.assertTrue(reloaded.get("sklearn_version_mismatch"))

    def test_training_failures_are_value_errors_not_crashes(self):
        with self.assertRaises(ValueError):
            train_and_evaluate_model(pd.DataFrame(), "t", ["f"], "Random Forest", "Regression")


class MLTargetFeatureSeparationTests(unittest.TestCase):
    def test_target_in_features_is_rejected(self):
        df = pd.DataFrame(
            {
                "target": [0, 0, 1, 1],
                "feat1": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with self.assertRaisesRegex(ValueError, "cannot be included in feature columns"):
            train_and_evaluate_model(
                df,
                target_col="target",
                feature_cols=["feat1", "target"],
                model_name="Logistic Regression",
                problem_type="Classification",
                test_size=0.5,
            )

    def test_valid_separation_trains_successfully(self):
        df = pd.DataFrame(
            {
                "target": [0, 0, 1, 1],
                "feat1": [1.0, 2.0, 3.0, 4.0],
            }
        )
        res = train_and_evaluate_model(
            df,
            target_col="target",
            feature_cols=["feat1"],
            model_name="Logistic Regression",
            problem_type="Classification",
            test_size=0.5,
        )
        self.assertIn("accuracy", res)


class MLInMemoryDatasetTests(unittest.TestCase):
    def test_ml_results_match_in_memory_dataset_via_dataframe_fingerprint(self):
        from workbench.ui.session import results_match_active

        df = pd.DataFrame({"feat": [1, 2, 3], "target": [0, 1, 0]})
        fp = dataframe_fingerprint(df)
        results = {
            "dataset_name": "Active Session: working.csv",
            "dataset_fingerprint": fp,
        }
        self.assertTrue(results_match_active(results, "Active Session: working.csv", df=df))

        other_df = pd.DataFrame({"feat": [9, 9, 9], "target": [1, 1, 1]})
        self.assertFalse(results_match_active(results, "Active Session: working.csv", df=other_df))


class MLBundleVersionTests(unittest.TestCase):
    def test_newer_bundle_version_rejected(self):
        from workbench.security import load_trained_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            m_path = tmp_path / "future_model.joblib"
            import joblib

            joblib.dump({"bundle_version": 999, "pipeline": "mock_pipeline"}, m_path)
            with self.assertRaisesRegex(ValueError, "newer than supported version"):
                load_trained_model(m_path, allowed_dir=tmp_path, trusted=True)

    def test_legacy_bundle_without_version_defaults_to_v1_and_succeeds(self):
        from workbench.security import load_trained_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            m_path = tmp_path / "legacy_v1_model.joblib"
            import joblib

            joblib.dump({"pipeline": "mock_pipeline"}, m_path)
            bundle = load_trained_model(m_path, allowed_dir=tmp_path, trusted=True)
            self.assertIn("pipeline", bundle)

    def test_invalid_bundle_version_rejected(self):
        from workbench.security import load_trained_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            m_path = tmp_path / "invalid_model.joblib"
            import joblib

            for bad_ver in [0, -1, "v1", 2.5]:
                joblib.dump({"bundle_version": bad_ver, "pipeline": "mock_pipeline"}, m_path)
                with self.assertRaises(ValueError):
                    load_trained_model(m_path, allowed_dir=tmp_path, trusted=True)


if __name__ == "__main__":
    unittest.main()
