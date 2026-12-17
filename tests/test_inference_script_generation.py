import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from workbench.ml import generate_standalone_inference_code
from workbench.security import save_trained_model


class TestInferenceScriptGeneration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp_dir.name)

        X = pd.DataFrame({"age": [25, 45, 35, 50, 23, 40], "balance": [1000.0, 5000.0, 1500.0, 7000.0, 800.0, 3200.0]})
        y = np.array(["No", "Yes", "No", "Yes", "No", "Yes"])
        pipe = Pipeline([("clf", LogisticRegression())])
        pipe.fit(X, y)

        self.bundle = {
            "pipeline": pipe,
            "feature_cols": ["age", "balance"],
            "target_column": "churn",
            "problem_type": "Classification",
            "model_name": "Logistic Regression",
            "classes": ["No", "Yes"],
            "positive_class": "Yes",
            "decision_threshold": 0.60,
        }
        self.test_df = X

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_script_syntax_is_valid_python(self):
        code = generate_standalone_inference_code(self.bundle, model_rel_path="model.joblib")
        tree = ast.parse(code)
        self.assertIsNotNone(tree)
        self.assertIn("argparse", code)
        self.assertIn("joblib", code)
        self.assertIn("--input", code)
        self.assertIn("--output", code)
        self.assertIn("0.6", code)

    def test_standalone_script_executes_successfully(self):
        # Save model bundle
        model_path = save_trained_model(self.bundle, "test_churn_model", directory=self.path)

        # Save input data
        input_csv = self.path / "input.csv"
        self.test_df.to_csv(input_csv, index=False)
        output_csv = self.path / "output.csv"

        # Generate script pointing to saved model
        code = generate_standalone_inference_code(self.bundle, model_rel_path=model_path.name)
        script_path = self.path / "predict_standalone.py"
        script_path.write_text(code, encoding="utf-8")

        # Run script via subprocess
        res = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_csv), "--output", str(output_csv)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Script failed with: {res.stderr}\nOutput: {res.stdout}")
        self.assertTrue(output_csv.exists(), "Output CSV should have been created")

        scored_df = pd.read_csv(output_csv)
        self.assertEqual(len(scored_df), len(self.test_df))
        self.assertIn("prediction", scored_df.columns)

    def test_standalone_script_rejects_tampered_model(self):
        model_path = save_trained_model(self.bundle, "test_tamper_model", directory=self.path)
        input_csv = self.path / "input.csv"
        self.test_df.to_csv(input_csv, index=False)
        output_csv = self.path / "output_tamper.csv"

        code = generate_standalone_inference_code(self.bundle, model_rel_path=model_path.name)
        script_path = self.path / "predict_tamper.py"
        script_path.write_text(code, encoding="utf-8")

        # Tamper with the model file bytes
        with open(model_path, "ab") as f:
            f.write(b"CORRUPTED_BYTES")

        res = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_csv), "--output", str(output_csv)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0, "Script should fail on tampered model")
        self.assertIn("verification failed", res.stderr.lower())

    def test_standalone_script_rejects_invalid_threshold(self):
        model_path = save_trained_model(self.bundle, "test_thresh_model", directory=self.path)
        input_csv = self.path / "input.csv"
        self.test_df.to_csv(input_csv, index=False)
        output_csv = self.path / "output_thresh.csv"

        code = generate_standalone_inference_code(self.bundle, model_rel_path=model_path.name)
        script_path = self.path / "predict_thresh.py"
        script_path.write_text(code, encoding="utf-8")

        res = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--input",
                str(input_csv),
                "--output",
                str(output_csv),
                "--threshold",
                "1.5",
            ],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0, "Script should fail on threshold > 1.0")
        self.assertIn("must be within [0.0, 1.0]", res.stderr)

    def test_standalone_script_deserializes_verified_bytes_and_bounds_csv(self):
        code = generate_standalone_inference_code(self.bundle, model_rel_path="model.joblib")
        self.assertIn("joblib.load(io.BytesIO(content))", code)
        self.assertNotIn("joblib.load(model_path)", code)
        self.assertIn("chunksize=", code)

    def test_standalone_script_accepts_boundary_thresholds_and_rejects_unknown_positive_class(self):
        bad_pos_bundle = dict(self.bundle, positive_class="missing_label")
        model_path = save_trained_model(bad_pos_bundle, "test_bad_pos", directory=self.path)
        input_csv = self.path / "input_bad_pos.csv"
        self.test_df.to_csv(input_csv, index=False)
        output_csv = self.path / "output_bad_pos.csv"

        code = generate_standalone_inference_code(bad_pos_bundle, model_rel_path=model_path.name)
        script_path = self.path / "predict_bad_pos.py"
        script_path.write_text(code, encoding="utf-8")

        res_bad_pos = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_csv), "--output", str(output_csv)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_bad_pos.returncode, 0)
        self.assertIn("positive_class", res_bad_pos.stderr)

        # Inclusive 0.0 and 1.0 must succeed on a valid bundle
        good_model = save_trained_model(self.bundle, "test_boundary_thr", directory=self.path)
        good_script = self.path / "predict_boundary.py"
        good_script.write_text(
            generate_standalone_inference_code(self.bundle, model_rel_path=good_model.name),
            encoding="utf-8",
        )
        for thr in ("0.0", "1.0"):
            res_ok = subprocess.run(
                [
                    sys.executable,
                    str(good_script),
                    "--input",
                    str(input_csv),
                    "--output",
                    str(output_csv),
                    "--threshold",
                    thr,
                ],
                cwd=str(self.path),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)

    def test_standalone_script_datetime_roundtrip_parity_and_empty_csv(self):
        from workbench.ml import predict_with_model, train_and_evaluate_model

        df = pd.DataFrame(
            {
                "event_at": pd.date_range("2025-01-01", periods=16, freq="D"),
                "amount": np.linspace(10.0, 160.0, 16),
                "label": ["no", "yes"] * 8,
            }
        )
        trained = train_and_evaluate_model(
            df,
            target_col="label",
            feature_cols=["event_at", "amount"],
            model_name="Logistic Regression",
            problem_type="Classification",
            test_size=0.25,
            random_state=42,
        )
        model_path = save_trained_model(trained, "dt_parity_model", directory=self.path)

        score_csv_df = pd.DataFrame(
            {
                "event_at": ["2025-01-03", "2025-01-12", "2025-01-15"],
                "amount": [30.0, 120.0, 150.0],
            }
        )
        input_csv = self.path / "dt_input.csv"
        score_csv_df.to_csv(input_csv, index=False)
        output_csv = self.path / "dt_output.csv"

        script_path = self.path / "predict_dt.py"
        script_path.write_text(
            generate_standalone_inference_code(trained, model_rel_path=model_path.name),
            encoding="utf-8",
        )
        res = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_csv), "--output", str(output_csv)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        cli_out = pd.read_csv(output_csv)
        inproc_out = predict_with_model(trained, score_csv_df)
        self.assertEqual(cli_out["prediction"].tolist(), inproc_out["prediction"].tolist())

        # Empty CSV (header only) completes cleanly with prediction column
        empty_csv = self.path / "empty_dt.csv"
        empty_out = self.path / "empty_dt_out.csv"
        score_csv_df.iloc[:0].to_csv(empty_csv, index=False)
        res_empty = subprocess.run(
            [sys.executable, str(script_path), "--input", str(empty_csv), "--output", str(empty_out)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_empty.returncode, 0, msg=res_empty.stderr)
        self.assertIn("prediction", pd.read_csv(empty_out).columns)

    def test_standalone_script_preserves_categorical_dtypes_across_chunks_and_sanitizes_ws_tab_cr(self):
        from workbench.ml import predict_with_model, train_and_evaluate_model

        rng = np.random.default_rng(123)
        n_train = 120
        train_df = pd.DataFrame(
            {
                "cat_code": rng.choice(["1", "2", "unknown"], size=n_train),
                "amount": rng.normal(50.0, 10.0, size=n_train),
                "label": rng.choice(["No", "Yes"], size=n_train),
            }
        )
        # Ensure clean string/object categorical training
        train_df["cat_code"] = train_df["cat_code"].astype("object")
        trained = train_and_evaluate_model(
            train_df,
            target_col="label",
            feature_cols=["cat_code", "amount"],
            model_name="Logistic Regression",
            problem_type="Classification",
            test_size=0.25,
            random_state=42,
        )
        model_path = save_trained_model(trained, "chunk_dtype_model", directory=self.path)
        script_path = self.path / "predict_chunk_dtype.py"
        script_path.write_text(
            generate_standalone_inference_code(trained, model_rel_path=model_path.name),
            encoding="utf-8",
        )

        # >25,000 rows: first 25,000 rows only have numeric-looking strings ("1", "2"),
        # and rows after chunk 1 introduce non-numeric "unknown" plus leading-whitespace tab/cr payloads.
        n_first_chunk = 25_005
        n_second_chunk = 20
        score_df = pd.DataFrame(
            {
                "cat_code": (["1", "2"] * (n_first_chunk // 2 + 1))[:n_first_chunk]
                + ["unknown", "  \t=1+1", "  \r=cmd", "'=prefixed", "ordinary"] * (n_second_chunk // 5),
                "amount": np.linspace(10.0, 90.0, n_first_chunk + n_second_chunk),
            }
        )
        input_csv = self.path / "chunked_input.csv"
        output_csv = self.path / "chunked_output.csv"
        score_df.to_csv(input_csv, index=False)

        res = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_csv), "--output", str(output_csv)],
            cwd=str(self.path),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        chunked_out = pd.read_csv(output_csv, dtype={"cat_code": object})
        inproc_out = predict_with_model(trained, score_df)
        self.assertEqual(chunked_out["prediction"].tolist(), inproc_out["prediction"].tolist())
        self.assertEqual(chunked_out["cat_code"].iloc[-4], "'  \t=1+1")
        self.assertEqual(chunked_out["cat_code"].iloc[-3], "'  \r=cmd")
        self.assertEqual(chunked_out["cat_code"].iloc[-2], "'=prefixed")
        self.assertEqual(chunked_out["cat_code"].iloc[-1], "ordinary")


if __name__ == "__main__":
    unittest.main()
