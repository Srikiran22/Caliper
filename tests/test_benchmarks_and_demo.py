"""Unit tests for Caliper demo dataset generator, benchmark suite, and scripts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import benchmark, generate_demo_data
from workbench.data.drift import column_drift_rows

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestGenerateDemoData(unittest.TestCase):
    def test_deterministic_generation_and_schema(self):
        train_a, drift_a = generate_demo_data.generate_demo_datasets(n_rows=300, seed=7)
        train_b, drift_b = generate_demo_data.generate_demo_datasets(n_rows=300, seed=7)
        train_c, _ = generate_demo_data.generate_demo_datasets(n_rows=300, seed=99)

        self.assertTrue(train_a.equals(train_b))
        self.assertTrue(drift_a.equals(drift_b))
        self.assertFalse(train_a.equals(train_c))

        expected_cols = {
            "customer_id",
            "account_tenure_months",
            "monthly_spend_usd",
            "support_tickets_30d",
            "weekly_active_hours",
            "api_error_rate",
            "plan_tier",
            "acquisition_channel",
            "region",
            "churned",
        }
        self.assertEqual(set(train_a.columns), expected_cols)
        self.assertEqual(set(drift_a.columns), expected_cols)
        self.assertEqual(set(train_a["churned"].unique()), {0, 1})
        self.assertGreater(train_a["weekly_active_hours"].isna().sum(), 0)

    def test_validation_rejects_invalid_args(self):
        with self.assertRaises(ValueError):
            generate_demo_data.generate_demo_datasets(n_rows=10)
        with self.assertRaises(ValueError):
            generate_demo_data.generate_demo_datasets(n_rows=100, drift_intensity=-0.5)
        with self.assertRaises(ValueError):
            generate_demo_data.generate_demo_datasets(n_rows=100, drift_intensity=float("nan"))
        with self.assertRaises(ValueError):
            generate_demo_data.generate_demo_datasets(n_rows=100, drift_intensity=float("inf"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                generate_demo_data.write_demo_datasets(output_dir=tmp, n_rows=50, train_filename="../escape.csv")
            with self.assertRaises(ValueError):
                generate_demo_data.write_demo_datasets(output_dir=tmp, n_rows=50, drift_filename="sub/drift.csv")

    def test_generated_drift_triggers_ks_fdr_and_tvd_selectively(self):
        train_df, drift_df = generate_demo_data.generate_demo_datasets(n_rows=1000, seed=42, drift_intensity=1.0)
        rows = {row["Column"]: row for row in column_drift_rows(train_df, drift_df)}

        for shifted_num in ("monthly_spend_usd", "support_tickets_30d", "weekly_active_hours"):
            q_val = rows[shifted_num]["KS p-adj (FDR)"]
            self.assertIsNotNone(q_val)
            self.assertLess(q_val, 0.05, f"Expected KS+FDR drift on {shifted_num}")

        for shifted_cat in ("plan_tier", "acquisition_channel"):
            tvd_val = rows[shifted_cat]["Categorical TVD"]
            self.assertIsNotNone(tvd_val)
            self.assertGreaterEqual(tvd_val, 0.20, f"Expected TVD >= 0.20 on {shifted_cat}")

        self.assertEqual(rows["region"]["Flags"], "OK")
        self.assertGreaterEqual(rows["api_error_rate"]["KS p-adj (FDR)"], 0.05)

    def test_cli_writes_csv_files_into_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = generate_demo_data.main(
                ["--output-dir", tmp, "--rows", "100", "--seed", "11", "--verify-drift"]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "caliper_demo_train.csv").is_file())
            self.assertTrue((Path(tmp) / "caliper_demo_drifted.csv").is_file())


class TestBenchmarkSuite(unittest.TestCase):
    def test_environment_info(self):
        env = benchmark.collect_environment_info()
        self.assertIn("python_version", env)
        self.assertIn("os", env)
        self.assertGreaterEqual(env["cpu_count_logical"], 1)
        self.assertIn("scikit-learn", env["packages"])
        self.assertIn("streamlit", env["packages"])

    def test_format_markdown_report_handles_none_values(self):
        report = benchmark.format_markdown_report(
            {
                "environment": benchmark.collect_environment_info(),
                "training": {
                    "classification": [
                        {
                            "model": "Logistic Regression",
                            "rows": 100,
                            "train_eval_s": 0.1,
                            "oof_tune_ms": 1.0,
                            "cv_f1_macro": None,
                            "holdout_f1_macro": None,
                            "best_oof_threshold": None,
                        }
                    ],
                    "regression": [
                        {
                            "model": "Linear Regression",
                            "rows": 100,
                            "train_eval_s": 0.1,
                            "cv_r2": None,
                            "holdout_r2": None,
                            "holdout_rmse": None,
                        }
                    ],
                },
            }
        )
        self.assertIn("N/A", report)
        self.assertIn("streamlit==", report)

    def test_ingestion_benchmark_small(self):
        res = benchmark.run_ingestion_benchmark(row_counts=(1000,), repeats=1, seed=42)
        self.assertEqual(len(res["scales"]), 1)
        scale = res["scales"][0]
        self.assertEqual(scale["rows"], 1000)
        self.assertGreater(scale["median_parse_s"], 0.0)
        self.assertGreater(scale["peak_tracemalloc_mb"], 0.0)
        self.assertTrue(res["guardrails"]["oversized_upload_rejected"])
        self.assertTrue(res["guardrails"]["wide_schema_rejected"])

    def test_training_benchmark_small(self):
        res = benchmark.run_training_benchmark(n_rows=150, seed=42, repeats=1)
        clf_models = [item["model"] for item in res["classification"]]
        reg_models = [item["model"] for item in res["regression"]]
        self.assertEqual(clf_models, benchmark.CLASSIFICATION_MODELS)
        self.assertEqual(reg_models, benchmark.REGRESSION_MODELS)
        for item in res["classification"]:
            self.assertGreater(item["train_eval_s"], 0.0)
        for item in res["regression"]:
            self.assertGreater(item["train_eval_s"], 0.0)

    def test_drift_benchmark_small(self):
        res = benchmark.run_drift_benchmark(n_rows=200, n_trials=2, seed=42)
        self.assertIn("null_unshifted", res)
        self.assertEqual(len(res["numeric_mean_shifts"]), 5)
        self.assertEqual(len(res["numeric_variance_shifts"]), 2)
        self.assertEqual(len(res["categorical_tvd_shifts"]), 4)

    def test_cli_quick_json_and_markdown_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "bench.json"
            md_out = Path(tmp) / "bench.md"
            rc = benchmark.main(
                ["--suite", "drift", "--quick", "--json-out", str(json_out), "--markdown-out", str(md_out)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertIn("drift", parsed)
            self.assertIn("# Caliper Benchmarks", md_out.read_text(encoding="utf-8"))


class TestScriptsLayoutAndBranding(unittest.TestCase):
    def test_start_bat_moved_to_scripts_and_rebranded(self):
        self.assertFalse((PROJECT_ROOT / "start.bat").exists())
        start_bat = PROJECT_ROOT / "scripts" / "start.bat"
        self.assertTrue(start_bat.is_file())
        content = start_bat.read_text(encoding="utf-8")
        self.assertIn("Caliper", content)
        self.assertNotIn("TabuLens", content)
        self.assertIn('cd /d "%~dp0.."', content)

    def test_scripts_rebranded_to_caliper(self):
        for rel in ("scripts/verify_pipeline.py", "scripts/healthcheck.py"):
            text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("Caliper", text)
            self.assertNotIn("TabuLens", text)
            self.assertNotIn("CloudlnsightAl", text)


if __name__ == "__main__":
    unittest.main()
