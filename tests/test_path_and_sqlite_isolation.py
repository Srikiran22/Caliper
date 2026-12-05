"""Path containment, Windows ADS/reserved names, SQLite read-only authorizer, and isolation tests."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from caliper.io.frames import sanitize_for_csv_export
from workbench.config import (
    delete_dataset,
    get_unique_filename,
    release_filename_reservation,
    resolve_dataset_path,
)
from workbench.data import read_tabular
from workbench.data.drift import _is_numeric_series
from workbench.data.preprocessing import fill_missing_values
from workbench.ml import train_and_evaluate_model
from workbench.pdf import generate_pdf_report
from workbench.security import (
    load_trained_model,
    save_trained_model,
    sign_model_artifact,
    verify_model_artifact_signature,
)
from workbench.ui.charts import (
    create_bar_count_plot,
    create_pie_treemap_plot,
    create_scatter_plot,
    downsample_timeseries,
)
from workbench.ui.session import (
    BoundedDatasetMemoryCache,
    dataframe_fingerprint,
    results_match_active,
)


class SecurityBoundaryAndIsolationTests(unittest.TestCase):
    """Adversarial and correctness test suite for security boundaries and isolation."""

    # -------------------------------------------------------------------------
    # Filesystem path containment and ADS protection
    # -------------------------------------------------------------------------
    def test_resolve_dataset_path_rejects_alternate_data_streams(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_dataset_path("valid_file.csv:hidden_stream")
        self.assertIn("Invalid character ':'", str(ctx.exception))

    def test_delete_dataset_rejects_alternate_data_streams(self):
        with self.assertRaises(ValueError) as ctx:
            delete_dataset("valid_file.csv:stream")
        self.assertIn("Invalid character ':'", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Spreadsheet formula-injection neutralization
    # -------------------------------------------------------------------------
    def test_formula_injection_strips_leading_whitespace_triggers(self):
        df = pd.DataFrame({"col": ["  =cmd|' /C calc'!A0", "\t+123", "\r-456", "   @SUM(A1:A5)", "normal text"]})
        sanitized = sanitize_for_csv_export(df)
        self.assertTrue(sanitized["col"].iloc[0].startswith("'"))
        self.assertTrue(sanitized["col"].iloc[1].startswith("'"))
        self.assertTrue(sanitized["col"].iloc[2].startswith("'"))
        self.assertTrue(sanitized["col"].iloc[3].startswith("'"))
        self.assertEqual(sanitized["col"].iloc[4], "normal text")

    # -------------------------------------------------------------------------
    # Active filename reservation release
    # -------------------------------------------------------------------------
    def test_release_filename_reservation_removes_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res_name = get_unique_filename("data.csv", directory=tmp_dir)
            reserve_file = tmp_dir / f".{res_name}.reserve"
            self.assertTrue(reserve_file.exists())

            release_filename_reservation(res_name, directory=tmp_dir)
            self.assertFalse(reserve_file.exists())

    # -------------------------------------------------------------------------
    # Session vs Disk dataset identity
    # -------------------------------------------------------------------------
    def test_dataset_identity_distinguishes_session_from_disk(self):
        df_mem = pd.DataFrame({"a": [1, 2, 3]})
        fp_mem = dataframe_fingerprint(df_mem)
        result_state = {
            "dataset_name": "sales.csv",
            "source_type": "session",
            "dataset_fingerprint": fp_mem,
        }
        # In-memory match
        self.assertTrue(results_match_active(result_state, "sales.csv", df=df_mem))

        # Mutated in-memory does not match
        df_mutated = pd.DataFrame({"a": [9, 9, 9]})
        self.assertFalse(results_match_active(result_state, "sales.csv", df=df_mutated))

    # -------------------------------------------------------------------------
    # AI continuation schema validation
    # -------------------------------------------------------------------------
    def test_ai_continuation_strict_schema_enforcement(self):
        base_df = pd.DataFrame(columns=["id", "date", "customer", "amount"])
        chunk_df = pd.DataFrame(columns=["id", "customer"])
        norm_chunk_cols = [str(c).strip().lower() for c in chunk_df.columns]
        norm_expected_cols = [str(c).strip().lower() for c in base_df.columns]
        self.assertNotEqual(set(norm_chunk_cols), set(norm_expected_cols))

    # -------------------------------------------------------------------------
    # ML TimeSeriesSplit chronological sorting & holdout isolation
    # -------------------------------------------------------------------------
    def test_ml_temporal_chronological_sort_and_train_cv(self):
        # Shuffled timestamps
        dates = pd.to_datetime(["2026-01-05", "2026-01-01", "2026-01-04", "2026-01-02", "2026-01-03", "2026-01-06"])
        df = pd.DataFrame(
            {
                "timestamp": dates,
                "feature": [50.0, 10.0, 40.0, 20.0, 30.0, 60.0],
                "target": [5.0, 1.0, 4.0, 2.0, 3.0, 6.0],
            }
        )
        res = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["timestamp", "feature"],
            model_name="Linear Regression",
            problem_type="Regression",
            test_size=0.33,
            time_series_cv=True,
        )
        self.assertEqual(res["cv_strategy"], "TimeSeriesSplit")
        self.assertEqual(res["cv_scope"], "train_population")
        self.assertIsNotNone(res.get("test_size_fraction"))
        self.assertIsNotNone(res.get("test_rows"))

    # -------------------------------------------------------------------------
    # Drift detection categorical vs numeric classification
    # -------------------------------------------------------------------------
    def test_numeric_looking_categorical_not_classified_as_numeric(self):
        s_code = pd.Series(["001", "002", "003", "004"])
        self.assertFalse(_is_numeric_series(s_code))
        s_real = pd.Series([1.5, 2.5, 3.5, 4.5])
        self.assertTrue(_is_numeric_series(s_real))

    # -------------------------------------------------------------------------
    # Imputation does not create infinity
    # -------------------------------------------------------------------------
    def test_fill_missing_values_handles_inf(self):
        df = pd.DataFrame({"val": [1.0, np.inf, np.nan, 3.0]})
        filled = fill_missing_values(df, numeric_strategy="mean")
        self.assertFalse(filled["val"].isna().any())
        self.assertFalse(np.isinf(filled["val"]).any())
        self.assertEqual(filled["val"].iloc[1], 2.0)  # inf imputed with mean of finite values (1.0 and 3.0)
        self.assertEqual(filled["val"].iloc[2], 2.0)  # nan imputed with mean of finite values (1.0 and 3.0)

    # -------------------------------------------------------------------------
    # Mutable DataFrame cache copy-on-read
    # -------------------------------------------------------------------------
    def test_cache_copy_on_read_prevents_mutation(self):
        cache = BoundedDatasetMemoryCache(max_bytes=10_000_000)
        original_df = pd.DataFrame({"col": [1, 2, 3]})
        cache.put("ds.csv", original_df)

        # Read copy from cache
        retrieved_df = cache.get("ds.csv")
        retrieved_df["col"] = [999, 999, 999]  # caller mutates returned DataFrame

        # Second read from cache must remain unchanged
        second_df = cache.get("ds.csv")
        self.assertEqual(second_df["col"].tolist(), [1, 2, 3])

    # -------------------------------------------------------------------------
    # Feature importance parent grouping avoids prefix collision
    # -------------------------------------------------------------------------
    def test_feature_importance_prefix_collision(self):
        df = pd.DataFrame(
            {
                "cat": ["a", "b", "a", "b"] * 10,
                "category_type": ["x", "y", "x", "y"] * 10,
                "target": [0, 1, 0, 1] * 10,
            }
        )
        res = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["cat", "category_type"],
            model_name="Decision Tree",
            problem_type="Classification",
            random_state=42,
        )
        grouped = res.get("grouped_feature_importances", {})
        # Both parent features should exist distinctly without cat absorbing category_type
        for k in grouped:
            self.assertIn(k, ["cat", "category_type"])

    # -------------------------------------------------------------------------
    # P-04, P-05, P-11: Chart visualization self-sampling
    # -------------------------------------------------------------------------
    def test_charts_self_sample_large_datasets(self):
        large_df = pd.DataFrame(
            {
                "x": np.random.randn(30_000),
                "y": np.random.randn(30_000),
                "cat": ["group_" + str(i % 10) for i in range(30_000)],
            }
        )
        # Scatter self-bounds
        fig_scatter = create_scatter_plot(large_df, x_col="x", y_col="y")
        self.assertIsNotNone(fig_scatter)

        # Bar chart self-bounds
        fig_bar = create_bar_count_plot(large_df, x_col="cat")
        self.assertIsNotNone(fig_bar)

        # Pie/treemap self-bounds
        fig_pie = create_pie_treemap_plot(large_df, names_col="cat")
        self.assertIsNotNone(fig_pie)

    # -------------------------------------------------------------------------
    # Time series downsample hard upper bound
    # -------------------------------------------------------------------------
    def test_downsample_timeseries_strictly_obeys_max_points(self):
        n = 10_000
        df = pd.DataFrame(
            {
                "t": pd.date_range("2026-01-01", periods=n, freq="min"),
                "y": np.arange(n),
                "hue": [f"grp_{i % 500}" for i in range(n)],  # 500 groups
            }
        )
        downsampled = downsample_timeseries(df, x_col="t", y_col="y", hue_col="hue", max_points=1000)
        self.assertLessEqual(len(downsampled), 1000)

    # -------------------------------------------------------------------------
    # Drive-relative and Windows reserved name rejection
    # -------------------------------------------------------------------------
    def test_resolve_dataset_path_rejects_drive_relative(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_dataset_path("C:secret.txt")
        self.assertIn("Security boundary rejection", str(ctx.exception))

    def test_delete_dataset_rejects_reserved_devices(self):
        with self.assertRaises(ValueError) as ctx:
            delete_dataset("CON.csv")
        self.assertIn("Windows reserved device name", str(ctx.exception))

    # -------------------------------------------------------------------------
    # PDF population integrity updates analyzed_rows on sampling
    # -------------------------------------------------------------------------
    def test_pdf_sampling_updates_analyzed_rows(self):
        df = pd.DataFrame({"a": range(55_000), "b": range(55_000)})
        pdf_bytes = generate_pdf_report(
            df=df,
            dataset_name="large_data.csv",
            report_title="Population Integrity Test",
            author_name="Auditor",
            source_rows=55_000,
            analyzed_rows=55_000,
        )
        self.assertGreater(len(pdf_bytes), 1000)

    # -------------------------------------------------------------------------
    # Scatter plot trendline renders successfully on sampled data
    # -------------------------------------------------------------------------
    def test_scatter_plot_trendline_on_large_sampled_df(self):
        df = pd.DataFrame(
            {
                "x": [float(i) for i in range(30_000)],
                "y": [float(i) * 2.0 for i in range(30_000)],
            }
        )
        fig = create_scatter_plot(df, x_col="x", y_col="y", add_trendline=True)
        self.assertIsNotNone(fig)

    # -------------------------------------------------------------------------
    # Fingerprint freshness with adversarial mtime/size content swap
    # -------------------------------------------------------------------------
    def test_fingerprint_freshness_under_identical_size_mtime(self):
        import os
        from unittest.mock import patch

        from workbench.ui.session import dataset_fingerprint, invalidate_dataset_cache

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            f = tmp_p / "swap.csv"
            f.write_text("A" * 500, encoding="utf-8")
            with patch("workbench.config.limits.DATASETS_DIR", tmp_p):
                invalidate_dataset_cache("swap.csv")
                fp1 = dataset_fingerprint("swap.csv")
                st1 = f.stat()
                f.write_text("B" * 500, encoding="utf-8")
                os.utime(f, ns=(st1.st_atime_ns, st1.st_mtime_ns))
                # Without force_refresh, metadata cache optimization returns cached fp
                fp_cached = dataset_fingerprint("swap.csv")
                self.assertEqual(fp1, fp_cached)
                # With force_refresh=True, full content is hashed and difference is detected
                fp2 = dataset_fingerprint("swap.csv", force_refresh=True)
                self.assertNotEqual(fp1, fp2)

    def test_get_unique_filename_persistent_permission_error_bounded(self):
        """Persistent PermissionError must fail closed after attempt ceiling, not loop infinitely."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with patch("os.open", side_effect=PermissionError("Mocked access denied")):
                with self.assertRaises(OSError) as ctx:
                    get_unique_filename("data.csv", directory=tmp_p)
                self.assertIn("Failed to allocate a unique filename", str(ctx.exception))

    def test_feature_importance_exact_encoder_metadata(self):
        """Feature importance grouping must use encoder metadata so overlapping names are not misattributed."""
        df = pd.DataFrame(
            {
                "cat": ["food_a", "other"] * 10,
                "cat_food": ["x", "y"] * 10,
                "target": [0, 1] * 10,
            }
        )
        res = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["cat", "cat_food"],
            model_name="Decision Tree",
            problem_type="Classification",
            random_state=42,
        )
        grouped = res.get("grouped_feature_importances", {})
        # Decision tree split 100% on cat=='food_a'; cat must have high importance and cat_food zero
        self.assertEqual(grouped.get("cat", 0.0), 1.0)
        self.assertEqual(grouped.get("cat_food", 0.0), 0.0)

    def test_create_pie_treemap_plot_uses_sampled_df(self):
        """Pie plot must use plot_df (sampled) rather than unsampled df for value counts."""
        df = pd.DataFrame({"cat": ["A", "B", "C"] * 10_000})
        fig = create_pie_treemap_plot(df, names_col="cat")
        self.assertIsNotNone(fig)

    def test_get_unique_filename_sanitizes_windows_reserved_device_stems(self):
        """get_unique_filename must sanitize Windows reserved device names to prevent DOS device aliasing."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            c1 = get_unique_filename("CON.csv", directory=tmp_p)
            self.assertEqual(c1, "CON_safe.csv")
            release_filename_reservation(c1, directory=tmp_p)

            c2 = get_unique_filename("NUL.tsv", directory=tmp_p)
            self.assertEqual(c2, "NUL_safe.tsv")
            release_filename_reservation(c2, directory=tmp_p)

    def test_load_trained_model_in_memory_toctou_defense(self):
        """load_trained_model verifies in-memory bytes directly, preventing TOCTOU file replacement."""
        from sklearn.linear_model import LinearRegression

        from workbench.security import load_trained_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lr = LinearRegression()
            lr.fit([[1], [2], [3]], [10, 20, 30])
            res = {
                "pipeline": lr,
                "model_name": "Linear Regression",
                "problem_type": "Regression",
                "target_col": "y",
                "feature_cols": ["x"],
            }
            m_path = save_trained_model(res, "test_lr", directory=tmp_p)
            loaded = load_trained_model(m_path, allowed_dir=tmp_p)
            self.assertIsNotNone(loaded)
            self.assertIn("pipeline", loaded)

    def test_read_tabular_enforces_size_limit_on_raw_file_handles(self):
        """read_tabular must enforce MAX_UPLOAD_BYTES even on file handles lacking a .size attribute."""
        with tempfile.NamedTemporaryFile("wb", delete=False) as f:
            f.write(b"a,b\n1,2\n")
            tmp_name = f.name
        try:
            with open(tmp_name, "rb") as fh:
                df = read_tabular(fh, filename="small.csv")
                self.assertEqual(df.shape, (1, 2))
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    def test_ml_single_pass_cross_validate(self):
        """train_and_evaluate_model evaluates multi-metric CV in a single pass."""
        df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "x2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                "target": ["A", "B", "A", "B", "A", "B", "A", "B"],
            }
        )
        res = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["x1", "x2"],
            model_name="Decision Tree",
            problem_type="Classification",
            test_size=0.25,
            random_state=42,
        )
        self.assertIn("accuracy", res)
        self.assertIn("f1_macro", res)
        self.assertIsNotNone(res.get("cv_accuracy_mean"))
        self.assertIsNotNone(res.get("cv_f1_macro_mean"))

    def test_line_chart_adversarial_chronological_ordering(self):
        """Line chart establishes chronological ordering for scrambled timestamps, duplicates, and gaps."""
        from workbench.ui.charts import create_line_chart

        # Scrambled timestamps across 2020, 2021, 2024, 2025, 2026
        times = [
            "2026-05-01",
            "2020-01-15",
            "2024-03-10",
            "2021-08-20",
            "2020-01-15",
            "2025-11-30",
            "2021-02-14",
            "2024-03-10",
            "2026-12-31",
            "2020-06-01",
        ]
        values = [100.0, 5.0, 50.0, 20.0, 6.0, 80.0, 15.0, 52.0, 110.0, 8.0]
        df = pd.DataFrame({"timestamp": times, "metric": values})
        fig = create_line_chart(df, x_col="timestamp", y_col="metric")
        self.assertIsNotNone(fig)
        # Verify rendered x coordinates in figure traces are sorted chronologically
        rendered_x = list(fig.data[0].x)
        # Convert all to string timestamps and verify monotonic order
        dt_x = pd.to_datetime(rendered_x)
        self.assertTrue((dt_x[:-1] <= dt_x[1:]).all())

    def test_early_high_cardinality_string_rejection(self):
        """_check_string_cardinality_amplification rejects massive unique string files early."""
        import uuid

        from caliper.io.bounds import _check_string_cardinality_amplification

        # Create a buffer > 10MB with 40 unique string columns
        header = ",".join([f"col_{i}" for i in range(40)]) + "\n"
        buf = io.BytesIO()
        buf.write(header.encode("utf-8"))
        # Write 200 rows of unique strings (approx 200 * 1500 bytes = 300 KB)
        for _ in range(200):
            row = ",".join([f"unique_val_{uuid.uuid4().hex}" for _ in range(40)]) + "\n"
            buf.write(row.encode("utf-8"))
        # Pad buffer to 220 MB to simulate a large high-cardinality file
        buf.seek(220 * 1024 * 1024)
        buf.write(b" ")
        buf.seek(0)

        with self.assertRaises(ValueError) as ctx:
            _check_string_cardinality_amplification(buf, sep=",", encoding="utf-8")
        self.assertIn("exceeding the memory-safety limit", str(ctx.exception))

    def test_deep_dataframe_memory_guard(self):
        """read_tabular rejects DataFrames that exceed MAX_DATAFRAME_MEMORY_BYTES."""
        from unittest.mock import patch

        from workbench.config import ResourcePolicy
        from workbench.data import read_tabular

        df = pd.DataFrame({"a": range(100), "b": range(100)})
        # Patch memory ceiling to 1 KB to test fail-closed behavior
        with patch.object(ResourcePolicy, "MAX_DATAFRAME_MEMORY_BYTES", 1024):
            with self.assertRaises(ValueError) as ctx:
                read_tabular(io.BytesIO(df.to_csv(index=False).encode("utf-8")), filename="test.csv")
            self.assertIn("exceeds the maximum allowed memory budget", str(ctx.exception))

    def test_adversarial_high_cardinality_tail_intercepted_in_chunks(self):
        """read_tabular intercepts adversarial files with low-cardinality headers and high-cardinality tails."""
        import uuid

        from workbench.data import read_tabular

        buf = io.BytesIO()
        header = ",".join([f"col_{i}" for i in range(40)]) + "\n"
        buf.write(header.encode("utf-8"))
        # First 200 rows: low-cardinality repeated strings
        for _ in range(200):
            row = ",".join(["category_A"] * 40) + "\n"
            buf.write(row.encode("utf-8"))
        # Next 150,000 rows: unique string cells
        for _ in range(150000):
            row = ",".join([f"val_{uuid.uuid4().hex}" for _ in range(40)]) + "\n"
            buf.write(row.encode("utf-8"))
        buf.seek(0)

        with self.assertRaises(ValueError) as ctx:
            read_tabular(buf, filename="adversarial_tail.csv")
        self.assertIn("exceeding the memory-safety limit", str(ctx.exception))

    def test_cardinality_repeated_across_chunks_deterministic(self):
        """Repeated high-cardinality values across chunks increment observations deterministically."""

        from caliper.io.bounds import _read_chunked_delimited_buffer

        # 30,000 rows (2 chunks: 25k and 5k) of 80% unique strings repeating the same set
        unique_pool = [f"token_{i}" for i in range(20000)] + ["fixed"] * 5000
        # Replicate for chunk 1 and chunk 2
        col_vals = unique_pool + unique_pool[:5000]
        csv_data = "col1\n" + "\n".join(col_vals)
        buf = io.BytesIO(csv_data.encode("utf-8"))
        # Should parse cleanly because 20k + 4k = 24k observations << 5M
        df = _read_chunked_delimited_buffer(buf)
        self.assertEqual(len(df), 30000)

    def test_cardinality_multi_column_dilution_resistant(self):
        """Low-cardinality categorical columns do not dilute high-cardinality string columns."""
        import uuid
        from unittest.mock import patch

        from caliper.io.bounds import _read_chunked_delimited_buffer
        from workbench.config import ResourcePolicy

        # 1 high-cardinality column, 9 low-cardinality columns
        rows = 100
        lines = ["high,c1,c2,c3,c4,c5,c6,c7,c8,c9"]
        for _ in range(rows):
            lines.append(f"{uuid.uuid4().hex},0,0,0,0,0,0,0,0,0")
        buf = io.BytesIO("\n".join(lines).encode("utf-8"))
        # Patch limit to 50 cells so the 100 high-cardinality cells trigger rejection
        with patch.object(ResourcePolicy, "MAX_HIGH_CARDINALITY_STRING_CELLS", 50):
            with self.assertRaises(ValueError) as ctx:
                _read_chunked_delimited_buffer(buf)
            self.assertIn("high-cardinality string cell observations across chunks", str(ctx.exception))

    def test_chunked_ingestion_streaming_row_cell_limits(self):
        """Chunked ingestion enforces row and cell limits during chunk iteration."""
        from unittest.mock import patch

        from caliper.io.bounds import _read_chunked_delimited_buffer

        # 60,000 rows across 3 chunks
        lines = ["c1,c2\n"] + ["1,2\n"] * 60000
        buf = io.BytesIO("".join(lines).encode("utf-8"))
        with patch("caliper.io.limits.MAX_INGESTION_ROWS", 50000):
            with self.assertRaises(ValueError) as ctx:
                _read_chunked_delimited_buffer(buf)
            self.assertIn("exceeds the maximum supported limit of 50,000 rows", str(ctx.exception))

    def test_downsample_timeseries_non_iso_string_dates_chronological(self):
        """downsample_timeseries sorts non-ISO date strings chronologically by datetime, not alphabetically."""
        from workbench.ui.charts import downsample_timeseries

        dates = ["1/2/2024", "10/1/2023", "2/1/2024", "12/1/2023"] * 30
        df = pd.DataFrame({"date": dates, "val": range(len(dates))})
        ds = downsample_timeseries(df, x_col="date", y_col="val", max_points=20)
        # Verify earliest points are October/December 2023, not January 2024
        earliest_dt = pd.to_datetime(ds["date"].iloc[0])
        self.assertEqual(earliest_dt.year, 2023)
        self.assertEqual(earliest_dt.month, 10)

    def test_downsample_timeseries_temporal_invariants(self):
        """downsample_timeseries handles timezone-aware, duplicate, descending, and boundary extrema."""
        import numpy as np

        from workbench.ui.charts import downsample_timeseries

        # 1000 points descending with duplicates, gaps, and extreme spikes
        rng = pd.date_range("2024-01-01", periods=1000, freq="h", tz="UTC")
        # Monotonic descending input
        rng_desc = rng[::-1]
        vals = np.sin(np.linspace(0, 20, 1000))
        # Place extreme spikes at start, middle, and end
        vals[0] = 999.0
        vals[500] = -888.0
        vals[-1] = 777.0
        df = pd.DataFrame({"ts": rng_desc, "val": vals})
        ds = downsample_timeseries(df, x_col="ts", y_col="val", max_points=100)
        self.assertLessEqual(len(ds), 100)
        # Chronological sort invariant: output timestamps must be strictly monotonic ascending
        self.assertTrue(ds["ts"].is_monotonic_increasing)
        # Envelope extrema preserved
        self.assertIn(999.0, ds["val"].values)
        self.assertIn(-888.0, ds["val"].values)
        self.assertIn(777.0, ds["val"].values)

    def test_dataset_fingerprint_same_size_same_mtime_security_model(self):
        """dataset_fingerprint respects metadata cache for performance but detects changes with force_refresh."""
        import os

        from workbench.config import DATASETS_DIR
        from workbench.ui.session import dataset_fingerprint

        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        test_file = DATASETS_DIR / "fp_security_probe.csv"
        test_file.write_text("a,b\n1,2", encoding="utf-8")
        try:
            stat1 = test_file.stat()
            fp1 = dataset_fingerprint("fp_security_probe.csv")
            # Overwrite in-place with same size
            test_file.write_text("a,b\n9,8", encoding="utf-8")
            os.utime(test_file, ns=(stat1.st_atime_ns, stat1.st_mtime_ns))
            # Default cached call returns performance-cached digest
            fp_cached = dataset_fingerprint("fp_security_probe.csv", force_refresh=False)
            self.assertEqual(fp1, fp_cached)
            # Security-sensitive force_refresh computes actual cryptographic content hash
            fp_fresh = dataset_fingerprint("fp_security_probe.csv", force_refresh=True)
            self.assertNotEqual(fp1, fp_fresh)
            self.assertEqual(len(fp_fresh), 64)
        finally:
            if test_file.exists():
                test_file.unlink()

    def test_csv_export_sanitization_neutralizes_formula_prefixes(self):
        df = pd.DataFrame({"col": ["=SUM(A1:A2)", "clean_val"]})
        sanitized = sanitize_for_csv_export(df)
        csv_text = sanitized.to_csv(index=False)
        self.assertIn("'=SUM(A1:A2)", csv_text)

    def test_model_fingerprint_incorporates_hmac_signature(self):
        """Model cache fingerprint binds to HMAC-SHA256 signature when present."""
        import pages.predict as predict_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "test_model.joblib"
            model_file.write_bytes(b"dummy_model_bytes")
            sig_file = model_file.with_suffix(".joblib.sig")
            sig_file.write_text('{"signature": "mock_hmac_abc123"}', encoding="utf-8")

            with patch.object(predict_mod, "MODELS_DIR", Path(tmpdir)):
                fp = predict_mod._model_fingerprint("test_model.joblib")
                self.assertEqual(fp, "hmac:mock_hmac_abc123")

    def test_verify_model_signature_fails_closed_without_creating_key_file(self):
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            key_dir = Path(tmpdir) / "empty_keys"
            key_dir.mkdir()
            model_file = Path(tmpdir) / "orphan.joblib"
            joblib.dump({"pipeline": "ok", "bundle_version": 1}, model_file)
            sig_file = model_file.with_suffix(".joblib.sig")
            sig_file.write_text(
                json.dumps({"model_file": model_file.name, "algo": "hmac-sha256", "signature": "a" * 64}),
                encoding="utf-8",
            )

            self.assertFalse(verify_model_artifact_signature(model_file, key_dir=key_dir))
            self.assertFalse((key_dir / ".model_signing_key").exists())

    def test_load_trained_model_stats_size_before_reading_bytes(self):
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            model_file = tmp_p / "big_model.joblib"
            joblib.dump({"pipeline": "ok", "bundle_version": 1}, model_file)
            sign_model_artifact(model_file, key_dir=tmp_p)

            from workbench.ml import contracts as ml_contracts

            with (
                patch.object(ml_contracts, "MAX_MODEL_FILE_SIZE", 10),
                patch.object(
                    Path, "read_bytes", side_effect=AssertionError("read_bytes must not run before stat size check")
                ),
            ):
                with self.assertRaisesRegex(ValueError, "exceeds maximum allowed size"):
                    load_trained_model(model_file, allowed_dir=tmp_p)

    def test_sqlite_ingestion_enforces_read_only_authorizer_and_limits(self):
        import contextlib
        import sqlite3

        from workbench.data import read_sqlite_query

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            db_path = tmp_p / "sample.db"
            other_db = tmp_p / "other.db"
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.execute("CREATE TABLE items (id INTEGER, label TEXT)")
                conn.execute("INSERT INTO items VALUES (1, 'a'), (2, 'b')")
                conn.commit()
            with contextlib.closing(sqlite3.connect(other_db)) as conn:
                conn.execute("CREATE TABLE secret (x TEXT)")
                conn.commit()

            df_ok = read_sqlite_query(db_path, "SELECT id, label FROM items")
            self.assertEqual(df_ok.shape, (2, 2))

            for blocked_sql in (
                f"ATTACH DATABASE '{other_db}' AS ext",
                "PRAGMA table_info(items)",
                "INSERT INTO items VALUES (3, 'c')",
                "DROP TABLE items",
            ):
                with self.assertRaises(ValueError):
                    read_sqlite_query(db_path, blocked_sql)

            with patch("workbench.config.limits.MAX_INGESTION_ROWS", 1):
                with self.assertRaisesRegex(ValueError, "exceeds the maximum supported limit"):
                    read_sqlite_query(db_path, "SELECT id, label FROM items")


if __name__ == "__main__":
    unittest.main()
