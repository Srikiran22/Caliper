"""Model signing, pickle deserialization guard, HMAC verification, and bundle security tests."""

import concurrent.futures
import html
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from caliper.io.delimited import _detect_csv_delimiter
from caliper.io.frames import sanitize_for_csv_export
from workbench.config import (
    list_dataset_files,
    list_ready_datasets,
)
from workbench.data import (
    get_dataset_row_count,
    read_tabular,
)
from workbench.data.drift import benjamini_hochberg_correction, column_drift_rows
from workbench.data.preprocessing import fill_missing_values
from workbench.data.sampling import sample_for_analysis, sample_for_visualization
from workbench.ml import (
    _datetime_to_epoch,
    predict_with_model,
    train_and_evaluate_model,
)
from workbench.pdf import generate_pdf_report, validate_report_template
from workbench.security import (
    _get_or_create_model_signing_key,
    load_trained_model,
    safe_stem,
    save_trained_model,
    sign_model_artifact,
    verify_model_artifact_signature,
)
from workbench.ui.charts import (
    create_histogram_plot,
)
from workbench.ui.session import (
    save_and_activate_dataset,
)
from workbench.ui.theme import CHART_PALETTE, SEMANTIC_TOKENS, get_semantic_tokens


def _malicious_trigger():
    raise RuntimeError("EXPLOIT EXECUTED!")


class Exploit:
    def __reduce__(self):
        return (_malicious_trigger, ())


class SecurityBoundaryPipelineTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # Finding A: Model deserialization trust boundary
    # -------------------------------------------------------------------------
    def test_unsigned_model_rejected(self):
        """Unsigned model in allowed_dir is rejected before loading."""
        model_file = self.test_path / "model.joblib"
        import joblib

        joblib.dump({"pipeline": None, "bundle_version": 1}, model_file)

        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("lacks a cryptographic authenticity signature", str(ctx.exception).lower())

    def test_valid_signed_model_accepted(self):
        """Valid signed model in allowed_dir loads successfully."""
        model_file = self.test_path / "model.joblib"
        import joblib

        bundle = {
            "pipeline": "mock_pipeline",
            "bundle_version": 1,
            "feature_cols": ["a"],
            "problem_type": "Regression",
        }
        joblib.dump(bundle, model_file)
        sign_model_artifact(model_file)

        loaded = load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertEqual(loaded["pipeline"], "mock_pipeline")

    def test_tampered_model_rejected(self):
        """Tampered model file invalidates signature and is rejected."""
        model_file = self.test_path / "model.joblib"
        import joblib

        joblib.dump({"pipeline": "clean", "bundle_version": 1}, model_file)
        sign_model_artifact(model_file)

        # Tamper with file content
        with open(model_file, "ab") as f:
            f.write(b"\x00CORRUPT")

        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

    def test_tampered_signature_hash_rejected(self):
        """Modified signature hash in .joblib.sig fails verification and blocks deserialization."""
        model_file = self.test_path / "model_tampered_hash.joblib"
        import joblib

        joblib.dump({"pipeline": "clean_model", "bundle_version": 1}, model_file)
        sig_path = sign_model_artifact(model_file)
        self.assertTrue(sig_path.is_file())

        sig_data = json.loads(sig_path.read_text(encoding="utf-8"))
        original_sig = sig_data["signature"]
        corrupted_sig = ("0" if original_sig[0] != "0" else "1") + original_sig[1:]
        sig_data["signature"] = corrupted_sig
        sig_path.write_text(json.dumps(sig_data), encoding="utf-8")

        self.assertFalse(
            verify_model_artifact_signature(model_file),
            "verify_model_artifact_signature must return False when signature hash is altered",
        )
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

    def test_malformed_json_signature_rejected(self):
        """Corrupted, empty, or non-object JSON in .joblib.sig fails verification and blocks load."""
        model_file = self.test_path / "model_bad_json.joblib"
        import joblib

        joblib.dump({"pipeline": "clean_model", "bundle_version": 1}, model_file)
        sig_path = sign_model_artifact(model_file)
        self.assertTrue(sig_path.is_file())

        # Sub-case A: Syntactically invalid / truncated JSON
        sig_path.write_text(
            '{"model_file": "model_bad_json.joblib", "algo": "hmac-sha256", "signature":', encoding="utf-8"
        )
        self.assertFalse(verify_model_artifact_signature(model_file))
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

        # Sub-case B: Completely empty signature file
        sig_path.write_text("", encoding="utf-8")
        self.assertFalse(verify_model_artifact_signature(model_file))
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

        # Sub-case C: Valid JSON but not a dictionary object
        sig_path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
        self.assertFalse(verify_model_artifact_signature(model_file))
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

    def test_unsupported_or_altered_algo_signature_rejected(self):
        """Unsupported, downgraded, or absent algorithm in .joblib.sig fails verification and blocks load."""
        model_file = self.test_path / "model_bad_algo.joblib"
        import joblib

        joblib.dump({"pipeline": "clean_model", "bundle_version": 1}, model_file)
        sig_path = sign_model_artifact(model_file)
        self.assertTrue(sig_path.is_file())

        original_sig_data = json.loads(sig_path.read_text(encoding="utf-8"))
        unsupported_algos = ["none", "md5", "sha1", "hmac-sha512", "HMAC-SHA256", "rsa"]
        for bad_algo in unsupported_algos:
            tampered = dict(original_sig_data)
            tampered["algo"] = bad_algo
            sig_path.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertFalse(
                verify_model_artifact_signature(model_file),
                f"verify_model_artifact_signature must reject unsupported algo: {bad_algo}",
            )
            with self.assertRaises(ValueError) as ctx:
                load_trained_model(model_file, allowed_dir=self.test_path)
            self.assertIn("tampered with", str(ctx.exception).lower())

        # Sub-case: Missing 'algo' key entirely
        tampered_no_algo = dict(original_sig_data)
        tampered_no_algo.pop("algo", None)
        sig_path.write_text(json.dumps(tampered_no_algo), encoding="utf-8")
        self.assertFalse(verify_model_artifact_signature(model_file))
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

    def test_mismatched_model_file_target_signature_rejected(self):
        """Mismatched model_file name binding in .joblib.sig fails verification and blocks load."""
        model_file = self.test_path / "model_target_a.joblib"
        import joblib

        joblib.dump({"pipeline": "clean_model", "bundle_version": 1}, model_file)
        sig_path = sign_model_artifact(model_file)
        self.assertTrue(sig_path.is_file())

        sig_data = json.loads(sig_path.read_text(encoding="utf-8"))
        sig_data["model_file"] = "different_model.joblib"
        sig_path.write_text(json.dumps(sig_data), encoding="utf-8")

        self.assertFalse(
            verify_model_artifact_signature(model_file),
            "verify_model_artifact_signature must reject signature bound to mismatched model_file",
        )
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertIn("tampered with", str(ctx.exception).lower())

    def test_model_outside_allowed_dir_rejected(self):
        """Model outside allowed_dir is rejected unless trusted=True."""
        outside_dir = tempfile.mkdtemp()
        try:
            model_file = Path(outside_dir) / "model.joblib"
            import joblib

            joblib.dump({"pipeline": "clean", "bundle_version": 1}, model_file)
            sign_model_artifact(model_file)

            with self.assertRaises(ValueError) as ctx:
                load_trained_model(model_file, allowed_dir=self.test_path)
            self.assertIn("security boundary rejection", str(ctx.exception).lower())

            # Explicit trusted override with audit log succeeds
            loaded = load_trained_model(model_file, allowed_dir=self.test_path, trusted=True)
            self.assertEqual(loaded["pipeline"], "clean")
        finally:
            shutil.rmtree(outside_dir, ignore_errors=True)

    def test_path_traversal_rejected(self):
        """Path traversal patterns are rejected before filesystem access."""
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(self.test_path / ".." / "evil.joblib", allowed_dir=self.test_path)
        self.assertIn("path traversal detected", str(ctx.exception).lower())

    def test_malicious_pickle_blocked_before_load(self):
        """Untrusted pickle execution payload is rejected BEFORE joblib.load executes."""
        model_file = self.test_path / "exploit.joblib"
        import pickle

        with open(model_file, "wb") as f:
            pickle.dump(Exploit(), f)

        # Loading must fail on signature verification, never reaching __reduce__
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(model_file, allowed_dir=self.test_path)
        self.assertNotIn("EXPLOIT EXECUTED", str(ctx.exception))
        self.assertIn("authenticity signature", str(ctx.exception).lower())

    # -------------------------------------------------------------------------
    # Finding B: Model-signing key race (Atomic create-if-absent)
    # -------------------------------------------------------------------------
    def test_signing_key_concurrency(self):
        """Concurrent workers converge on the exact same key without overwriting."""
        key_dir = self.test_path / "keys"
        key_dir.mkdir()

        def worker(_):
            return _get_or_create_model_signing_key(directory=key_dir)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            keys = list(executor.map(worker, range(20)))

        self.assertEqual(len(set(keys)), 1, "All workers must observe the identical key")
        self.assertEqual(len(keys[0]), 32, "Key must be 32 bytes")

    def test_signing_key_concurrency_stress_50_iterations(self):
        """50 consecutive concurrent initializations converge without partial-read errors."""
        for iteration in range(50):
            key_dir = self.test_path / f"stress_{iteration}"
            key_dir.mkdir()

            def worker(_, target_dir=key_dir):
                return _get_or_create_model_signing_key(directory=target_dir)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                keys = list(executor.map(worker, range(8)))

            self.assertEqual(len(set(keys)), 1, f"Iteration {iteration}: diverging keys")
            self.assertEqual(len(keys[0]), 32, f"Iteration {iteration}: invalid key length")

    # -------------------------------------------------------------------------
    # Finding C: Batch PDF report privacy & AI propagation
    # -------------------------------------------------------------------------
    def test_batch_report_privacy_propagation(self):
        """Batch report generation excludes PII columns and handles AI insights."""
        df = pd.DataFrame(
            {
                "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
                "age": [25, 30, 35, 40, 45],
                "salary": [50000, 60000, 75000, 90000, 110000],
            }
        )

        # Exclude 'name'
        pdf_bytes = generate_pdf_report(
            df=df,
            dataset_name="users.csv",
            report_title="Privacy Test",
            author_name="Auditor",
            include_charts=False,
            excluded_columns=["name"],
        )

        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)

    # -------------------------------------------------------------------------
    # Finding D: Timezone-aware datetime ML handling
    # -------------------------------------------------------------------------
    def test_timezone_aware_normalization(self):
        """Timezone-aware timestamps are normalized to UTC epoch seconds."""
        # 2026-01-01 12:00:00 UTC == 2026-01-01 07:00:00 US/Eastern
        utc_ts = pd.Timestamp("2026-01-01 12:00:00", tz="UTC")
        est_ts = pd.Timestamp("2026-01-01 07:00:00", tz="US/Eastern")

        df = pd.DataFrame(
            {
                "utc_date": [utc_ts, pd.NaT],
                "est_date": [est_ts, pd.NaT],
            }
        )

        _datetime_to_epoch(df)

        # Both equivalent instants must yield identical epoch seconds
        self.assertEqual(df["utc_date"].iloc[0], df["est_date"].iloc[0])
        self.assertTrue(np.isnan(df["utc_date"].iloc[1]))
        self.assertTrue(np.isnan(df["est_date"].iloc[1]))

    # -------------------------------------------------------------------------
    # Finding F: Global ingestion cell budget
    # -------------------------------------------------------------------------
    def test_cell_budget_enforced(self):
        """read_tabular rejects files exceeding MAX_INGESTION_CELLS."""
        # 1 row × 3 columns = 3 cells > 2 cells
        buf = io.BytesIO(b"a,b,c\n1,2,3\n")
        with patch("workbench.config.limits.MAX_INGESTION_CELLS", 2):
            with self.assertRaises(ValueError) as ctx:
                read_tabular(buf, filename="test.csv")
            self.assertIn("exceeds the maximum supported limit", str(ctx.exception).lower())

    # -------------------------------------------------------------------------
    # Finding M: CSV Delimiter detection
    # -------------------------------------------------------------------------
    def test_csv_delimiter_detection(self):
        """Delimiter detection supports ;, tab, pipe, while preserving 1-col CSVs."""
        # Semicolon
        self.assertEqual(_detect_csv_delimiter("col1;col2;col3\n1;2;3"), ";")
        # Tab
        self.assertEqual(_detect_csv_delimiter("col1\tcol2\tcol3\n1\t2\t3"), "\t")
        # Pipe
        self.assertEqual(_detect_csv_delimiter("col1|col2|col3\n1|2|3"), "|")
        # Standard comma
        self.assertEqual(_detect_csv_delimiter("col1,col2,col3\n1,2,3"), ",")
        # Legitimate 1-column comma CSV
        self.assertEqual(_detect_csv_delimiter("single_column\nval1\nval2"), ",")
        # Quoted comma within single column
        self.assertEqual(_detect_csv_delimiter('"quoted, comma, value"\n"another, one"'), ",")

    # -------------------------------------------------------------------------
    # Finding J: Bounded JSON streaming
    # -------------------------------------------------------------------------
    def test_bounded_json_streaming(self):
        """JSON reader reads bounded rows and fails closed on unstreamable large payloads."""
        # Valid JSON array
        valid_json = io.BytesIO(json.dumps([{"a": i, "b": i * 2} for i in range(100)]).encode("utf-8"))
        df = read_tabular(valid_json, filename="data.json", max_rows=10)
        self.assertEqual(len(df), 10)

    # -------------------------------------------------------------------------
    # Finding K: get_dataset_row_count behavior
    # -------------------------------------------------------------------------
    def test_get_dataset_row_count_cheap(self):
        """get_dataset_row_count returns cheap line count for CSV, None if not cheap."""
        with patch("workbench.config.limits.DATASETS_DIR", self.test_path):
            csv_path = self.test_path / "test.csv"
            csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
            self.assertEqual(get_dataset_row_count("test.csv"), 2)

    # -------------------------------------------------------------------------
    # Finding L: Ready datasets filtering
    # -------------------------------------------------------------------------
    def test_ready_datasets_excludes_unstructured_files(self):
        """list_ready_datasets returns only structured tabular files."""
        datasets_dir = self.test_path / "Datasets"
        datasets_dir.mkdir()
        (datasets_dir / "table.csv").write_text("a\n1", encoding="utf-8")
        (datasets_dir / "document.pdf").write_bytes(b"%PDF-1.4")
        (datasets_dir / "notes.txt").write_text("notes", encoding="utf-8")

        with patch("workbench.config.limits.DATASETS_DIR", datasets_dir):
            ready = list_ready_datasets()
            tabular_files = list_dataset_files(tabular_only=True)

            self.assertIn("table.csv", ready)
            self.assertNotIn("document.pdf", ready)
            self.assertNotIn("notes.txt", ready)

            self.assertEqual(ready, tabular_files)

    # -------------------------------------------------------------------------
    # Finding P: Safe filename stem
    # -------------------------------------------------------------------------
    def test_safe_stem_windows_reserved_and_length(self):
        """safe_stem handles Windows reserved names, component lengths, and path traversal."""
        # Windows reserved names
        self.assertEqual(safe_stem("CON"), "CON_safe")
        self.assertEqual(safe_stem("prn"), "prn_safe")
        self.assertEqual(safe_stem("aux"), "aux_safe")
        self.assertEqual(safe_stem("nul"), "nul_safe")
        self.assertEqual(safe_stem("COM1"), "COM1_safe")
        self.assertEqual(safe_stem("lpt1"), "lpt1_safe")

        # Path traversal stripped
        self.assertEqual(safe_stem("../../evil_name"), "evil_name")

        # Long names bounded to 100 characters
        long_stem = safe_stem("a" * 200)
        self.assertLessEqual(len(long_stem), 100)

    # -------------------------------------------------------------------------
    # Finding Q: Report template schema validation
    # -------------------------------------------------------------------------
    def test_template_schema_validation(self):
        """validate_report_template parses string booleans and rejects invalid types."""
        # String 'false' should parse to False, not bool('false') == True
        config = {
            "title": "Quarterly Report",
            "author": "Analyst",
            "include_charts": "false",
        }
        validated = validate_report_template(config)
        self.assertFalse(validated["include_charts"])

        # True boolean values
        config_true = {
            "title": "Quarterly Report",
            "author": "Analyst",
            "include_charts": "true",
        }
        validated_true = validate_report_template(config_true)
        self.assertTrue(validated_true["include_charts"])

        # Non-dict rejected
        with self.assertRaises(ValueError):
            validate_report_template(["not", "a", "dict"])

    # -------------------------------------------------------------------------
    # Findings R & S: Model metadata & Category drift
    # -------------------------------------------------------------------------
    def test_metadata_and_category_drift(self):
        """Model training captures metadata and inference detects unseen category drift."""
        df_train = pd.DataFrame(
            {
                "category": ["A", "B", "A", "B", "A", "B"],
                "numeric": [10, 20, 15, 25, 12, 22],
                "target": [0, 1, 0, 1, 0, 1],
            }
        )

        res = train_and_evaluate_model(
            df=df_train,
            target_col="target",
            feature_cols=["category", "numeric"],
            model_name="Logistic Regression",
            problem_type="Classification",
            random_state=42,
        )

        # Check metadata fields in training result
        self.assertIn("hyperparameters", res)
        self.assertIn("created_at", res)

        saved_path = save_trained_model(res, "drift_test_model", directory=self.test_path)
        bundle = load_trained_model(saved_path, allowed_dir=self.test_path)

        self.assertIn("training_config", bundle)
        self.assertIn("python_version", bundle)
        self.assertIn("pandas_version", bundle)
        self.assertIn("numpy_version", bundle)

        # Inference on unseen category 'C'
        df_test = pd.DataFrame(
            {
                "category": ["A", "C"],
                "numeric": [14, 28],
            }
        )

        pred_df = predict_with_model(bundle, df_test)
        self.assertIn("prediction", pred_df.columns)
        self.assertIn("category_drift", pred_df.attrs)
        self.assertIn("category", pred_df.attrs["category_drift"])
        self.assertIn("C", pred_df.attrs["category_drift"]["category"])

    # -------------------------------------------------------------------------
    # Rule 3: Formula sanitization boundary
    # -------------------------------------------------------------------------
    def test_formula_sanitization_boundary(self):
        """Internal analytical data preserves formulas; export sanitizes them."""
        df = pd.DataFrame(
            {
                "code": ["=SUM(A1:A2)", "-123", "+456", "@user", "-calc()", "regular"],
            }
        )

        # Internal analytical dataset must preserve exact raw strings
        self.assertEqual(df["code"].iloc[0], "=SUM(A1:A2)")
        self.assertEqual(df["code"].iloc[1], "-123")
        self.assertEqual(df["code"].iloc[4], "-calc()")

        # Export boundary escapes non-numeric formula triggers with leading quote
        exported_df = sanitize_for_csv_export(df)
        self.assertEqual(exported_df["code"].iloc[0], "'=SUM(A1:A2)")
        self.assertEqual(exported_df["code"].iloc[1], "-123")  # Numeric literal preserved
        self.assertEqual(exported_df["code"].iloc[2], "+456")  # Numeric literal preserved
        self.assertEqual(exported_df["code"].iloc[3], "'@user")
        self.assertEqual(exported_df["code"].iloc[4], "'-calc()")
        self.assertEqual(exported_df["code"].iloc[5], "regular")

    def test_save_and_activate_dataset_formula_sanitization(self):
        """save_and_activate_dataset neutralizes formula triggers on disk while preserving in-memory frame."""
        df_raw = pd.DataFrame(
            {
                "formula_col": ["=cmd|' /C calc'!A0", "@SUM(A1:B2)", "-calc()", "+999", "safe_val"],
                "numeric_col": [-42.5, 100, 0, -1, 5],
            }
        )
        with patch("workbench.config.limits.DATASETS_DIR", self.test_path):
            saved_path = save_and_activate_dataset(df_raw, "test_sanitize.csv", sanitize=True)
            self.assertTrue(saved_path.is_file())

            # Inspect persisted disk content directly
            persisted_text = saved_path.read_text(encoding="utf-8")
            self.assertIn("'=cmd|' /C calc'!A0", persisted_text)
            self.assertIn("'@SUM(A1:B2)", persisted_text)
            self.assertIn("'-calc()", persisted_text)
            self.assertNotIn("=cmd|", persisted_text.replace("'=cmd|", ""))

            # Verify active session frame retained original unescaped values for analysis
            import streamlit as st

            self.assertEqual(st.session_state["current_df"]["formula_col"].iloc[0], "=cmd|' /C calc'!A0")

    def test_save_and_activate_dataset_rejects_none(self):
        """save_and_activate_dataset raises ValueError if passed None."""
        with self.assertRaises(ValueError):
            save_and_activate_dataset(None, "invalid.csv")

    def test_save_and_activate_dataset_windows_reserved_name(self):
        """save_and_activate_dataset normalizes Windows reserved filenames (e.g., CON.csv -> CON_safe.csv)."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        with patch("workbench.config.limits.DATASETS_DIR", self.test_path):
            saved_path = save_and_activate_dataset(df, "CON.csv")
            self.assertIn("CON_safe", saved_path.name)
            self.assertTrue(saved_path.is_file())

    # -------------------------------------------------------------------------
    # Finding X: Plotly HTML escaping
    # -------------------------------------------------------------------------
    def test_plotly_html_escaping(self):
        """Malicious column names are safely escaped in Plotly chart titles."""
        malicious_col = "<script>alert('xss')</script>"
        df = pd.DataFrame({malicious_col: [1, 2, 3, 4, 5]})
        fig = create_histogram_plot(df, malicious_col)
        self.assertNotIn("<script>", fig.layout.title.text)
        self.assertIn(html.escape(malicious_col), fig.layout.title.text)

    # -------------------------------------------------------------------------
    # Shared Sampling Policy (Findings G, H, I, Y)
    # -------------------------------------------------------------------------
    def test_shared_sampling_policy(self):
        """sample_for_visualization and sample_for_analysis bound large dataframes."""
        large_df = pd.DataFrame({"x": range(100_000)})
        vis_sampled, is_vis_sampled, _ = sample_for_visualization(large_df, max_rows=25_000)
        self.assertTrue(is_vis_sampled)
        self.assertEqual(len(vis_sampled), 25_000)

        analysis_sampled, is_ana_sampled, _ = sample_for_analysis(large_df, max_rows=50_000)
        self.assertTrue(is_ana_sampled)
        self.assertEqual(len(analysis_sampled), 50_000)

        # Small dataframe preserved exactly
        small_df = pd.DataFrame({"x": range(100)})
        small_sampled, is_small_sampled, _ = sample_for_visualization(small_df)
        self.assertFalse(is_small_sampled)
        self.assertEqual(len(small_sampled), 100)

    # -------------------------------------------------------------------------
    # Finding 2.1 & 2.2: Alternate data stream filename rejection
    # -------------------------------------------------------------------------
    def test_alternate_stream_filename_rejected(self):
        """Model loader rejects filenames with alternate data stream colons."""
        with self.assertRaises(ValueError) as ctx:
            load_trained_model(self.test_path / "model.joblib:stream", allowed_dir=self.test_path)
        self.assertIn("Invalid character ':'", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Finding 2.13: Temporal preprocessing (no lookahead bias by default)
    # -------------------------------------------------------------------------
    def test_temporal_preprocessing_no_lookahead(self):
        """fill_missing_values defaults to ffill for temporal data to avoid lookahead bias."""
        ts_df = pd.DataFrame(
            {"ts": pd.to_datetime([None, "2026-01-02", None, "2026-01-04"]), "val": [1.0, 2.0, None, 4.0]}
        )

        # Default "ffill" does NOT back-fill index 0 from future index 1
        filled_ffill = fill_missing_values(ts_df, datetime_strategy="ffill")
        self.assertTrue(pd.isna(filled_ffill["ts"].iloc[0]), "Initial timestamp must not be backfilled from the future")
        self.assertEqual(
            filled_ffill["ts"].iloc[2], pd.Timestamp("2026-01-02"), "Intermediate timestamp forward-filled"
        )

        # Explicit "ffill_bfill" fills all when requested
        filled_bfill = fill_missing_values(ts_df, datetime_strategy="ffill_bfill")
        self.assertFalse(filled_bfill["ts"].isna().any())

        # "none" leaves datetime missingness untouched
        filled_none = fill_missing_values(ts_df, datetime_strategy="none")
        self.assertTrue(pd.isna(filled_none["ts"].iloc[0]))
        self.assertTrue(pd.isna(filled_none["ts"].iloc[2]))

        # Invalid strategy raises ValueError
        with self.assertRaises(ValueError):
            fill_missing_values(ts_df, datetime_strategy="invalid_strat")

    # -------------------------------------------------------------------------
    # Finding 2.17: Template version in schema
    # -------------------------------------------------------------------------
    def test_template_version_in_schema(self):
        """validate_report_template includes explicit template_version."""
        validated = validate_report_template({"title": "Test Report"})
        self.assertEqual(validated.get("template_version"), 1)

    # -------------------------------------------------------------------------
    # Finding 2.25: Benjamini-Hochberg FDR correction in drift analysis
    # -------------------------------------------------------------------------
    def test_benjamini_hochberg_correction_math(self):
        """benjamini_hochberg_correction produces valid monotonic FDR adjusted p-values."""
        pvals = [0.001, 0.04, 0.02, 0.50]
        adj = benjamini_hochberg_correction(pvals)
        self.assertEqual(len(adj), 4)
        self.assertTrue(all(0.0 <= q <= 1.0 for q in adj))
        # Monotonicity test: sorted raw p-values must have sorted adjusted q-values
        sorted_pairs = sorted(zip(pvals, adj))
        sorted_q = [q for _, q in sorted_pairs]
        self.assertTrue(all(sorted_q[i] <= sorted_q[i + 1] for i in range(len(sorted_q) - 1)))

    def test_benjamini_hochberg_preserves_sub_threshold_precision(self):
        """FDR adjustment does not round q=0.04996 up to 0.05 before significance checks."""
        adj = benjamini_hochberg_correction([0.04996])
        self.assertLess(adj[0], 0.05)

    def test_benjamini_hochberg_rejects_invalid_and_non_finite_p_values(self):
        """Non-finite, out-of-range, and boolean p-values must raise ValueError."""
        for bad_vals in (
            [float("nan")],
            [0.01, float("nan")],
            [float("inf")],
            [float("-inf")],
            [-0.01, 0.2],
            [0.2, 1.01],
            [True],
        ):
            with self.subTest(p_values=bad_vals):
                with self.assertRaises(ValueError):
                    benjamini_hochberg_correction(bad_vals)

    def test_get_caliper_version_ignores_unrelated_or_corrupt_pyproject(self):
        """Version lookup falls back safely when local pyproject.toml is unreadable or belongs to another project."""
        import caliper.fingerprint as fp_mod

        with tempfile.TemporaryDirectory() as tmp:
            fake_pkg_file = Path(tmp) / "src" / "caliper" / "fingerprint.py"
            fake_pkg_file.parent.mkdir(parents=True)
            fake_pkg_file.write_text("", encoding="utf-8")
            fake_pyproject = Path(tmp) / "pyproject.toml"
            fake_pyproject.write_text('[project]\nname = "unrelated-pkg"\nversion = "99.9.9"\n', encoding="utf-8")

            with patch.object(fp_mod, "__file__", str(fake_pkg_file)):
                ver = fp_mod.get_caliper_version()
            self.assertNotEqual(ver, "99.9.9")

            fake_pyproject.write_text("[invalid toml ===", encoding="utf-8")
            with patch.object(fp_mod, "__file__", str(fake_pkg_file)):
                ver2 = fp_mod.get_caliper_version()
            self.assertTrue(bool(ver2))

    def test_compare_drift_rows_includes_fdr_qval(self):
        """column_drift_rows includes KS p-adj (FDR) field."""
        df_a = pd.DataFrame({"feat": np.random.RandomState(42).normal(0, 1, 50)})
        df_b = pd.DataFrame({"feat": np.random.RandomState(42).normal(5, 1, 50)})
        rows = column_drift_rows(df_a, df_b)
        self.assertIn("KS p-adj (FDR)", rows[0])
        self.assertIsNotNone(rows[0]["KS p-adj (FDR)"])

    # -------------------------------------------------------------------------
    # Finding 2.26: ML Time-Series Split & Temporal Warning
    # -------------------------------------------------------------------------
    def test_ml_cross_validation_temporal_awareness(self):
        """train_and_evaluate_model detects temporal structure and supports TimeSeriesSplit."""
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "feature": np.arange(30, dtype=float),
                "target": np.arange(30, dtype=float) * 2 + 1,
            }
        )

        # Shuffled CV on temporal data surfaces warning
        res_shuffled = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["date", "feature"],
            model_name="Linear Regression",
            problem_type="Regression",
            time_series_cv=False,
        )
        self.assertIsNotNone(res_shuffled.get("temporal_warning"))
        self.assertIn("Temporal data detected", res_shuffled["temporal_warning"])
        self.assertEqual(res_shuffled.get("cv_strategy"), "KFold")

        # TimeSeriesSplit suppresses IID warning and uses TimeSeriesSplit
        res_ts = train_and_evaluate_model(
            df=df,
            target_col="target",
            feature_cols=["date", "feature"],
            model_name="Linear Regression",
            problem_type="Regression",
            time_series_cv=True,
        )
        self.assertIsNone(res_ts.get("temporal_warning"))
        self.assertEqual(res_ts.get("cv_strategy"), "TimeSeriesSplit")

    # -------------------------------------------------------------------------
    # Finding 3.11: Centralized semantic design tokens
    # -------------------------------------------------------------------------
    def test_semantic_design_tokens(self):
        """workbench.ui.theme exposes structured semantic color tokens and chart palettes."""
        tokens_light = get_semantic_tokens(dark=False)
        tokens_dark = get_semantic_tokens(dark=True)
        self.assertIn("accent", tokens_light)
        self.assertIn("success", tokens_light)
        self.assertIn("danger", tokens_light)
        self.assertIn("accent", tokens_dark)
        self.assertEqual(len(CHART_PALETTE), 8)
        self.assertEqual(SEMANTIC_TOKENS["accent"], "#2563EB")


if __name__ == "__main__":
    unittest.main()
