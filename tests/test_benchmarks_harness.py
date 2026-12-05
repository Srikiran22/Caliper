"""Tests for the Phase 6 multi-dataset benchmark harness, Wilson CIs, and honesty checks."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.datasets import list_benchmark_datasets, load_benchmark_dataset
from benchmarks.run import render_benchmarks_markdown, run_benchmark_suite, wilson_ci
from tests._subprocess_env import build_subprocess_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BenchmarkHarnessTests(unittest.TestCase):
    def test_wilson_ci_bounds_and_dataset_checksums(self) -> None:
        rate, lo, hi = wilson_ci(20, 20)
        self.assertAlmostEqual(rate, 1.0, places=4)
        self.assertGreater(lo, 0.80)
        self.assertLessEqual(hi, 1.0)

        names = list_benchmark_datasets()
        self.assertGreaterEqual(len(names), 4)
        for name in names:
            ds = load_benchmark_dataset(name)
            self.assertGreater(len(ds.df), 100)
            self.assertGreater(len(ds.feature_cols), 3)
            self.assertTrue(ds.sha256_expected, f"Expected sha256 digest in spec for {name}")
            self.assertEqual(ds.sha256_actual, ds.sha256_expected)
            self.assertNotEqual(ds.feature_source, "unknown")
            self.assertNotEqual(ds.metadata_source, "unknown")

        from benchmarks.datasets import _verify_expected_sha256

        with self.assertRaises(ValueError):
            _verify_expected_sha256({}, "abc", label="dummy")
        with self.assertRaises(ValueError):
            _verify_expected_sha256({"sha256": "0" * 64}, "1" * 64, label="dummy")

    def test_pr_tier_benchmark_runs_cleanly_and_reports_honest_misses(self) -> None:
        results = run_benchmark_suite(tier="pr", seeds=3, include_timestamp=False)
        self.assertEqual(results["tier"], "pr")
        self.assertEqual(len(results["datasets"]), 3)
        self.assertIn("optimism_gap_parkinsons", results)
        self.assertGreater(results["optimism_gap_parkinsons"]["gap_mean"], 0.05)

        by_id = {f["fault_id"]: f for f in results["faults"]}
        self.assertIn("N1_iid_no_shift", by_id)
        self.assertIn("N2_grouped_temporal_clean_split", by_id)
        for fid, entry in by_id.items():
            if entry["expected_outcome"] == "should_detect":
                self.assertGreaterEqual(
                    entry["rate"],
                    0.85,
                    msg=f"Expected high recall for should_detect fault {fid}: {entry}",
                )
            elif entry["expected_outcome"] == "out_of_scope":
                self.assertEqual(
                    entry["rate"],
                    0.0,
                    msg=f"Expected documented miss for out_of_scope fault {fid}: {entry}",
                )
            elif entry["expected_outcome"].startswith("negative_control"):
                self.assertLessEqual(entry["rate"], 0.05)

        sweep = results.get("drift_effect_sweep", [])
        self.assertEqual([s["effect_sd"] for s in sweep], [0.25, 0.50, 1.00, 1.50])
        self.assertGreaterEqual(sweep[-1]["rate"], sweep[0]["rate"])

        md = render_benchmarks_markdown(results)
        self.assertIn("What Caliper Misses & Known Limitations", md)
        self.assertIn("Controlled Drift Effect-Size Sweep", md)
        self.assertIn("N1_iid_no_shift", md)
        self.assertIn("N2_grouped_temporal_clean_split", md)
        self.assertIn("F7_near_duplicate_noise", md)

    def test_committed_latest_results_trace_and_cli_execution(self) -> None:
        latest_path = PROJECT_ROOT / "benchmarks" / "results" / "latest.json"
        self.assertTrue(latest_path.is_file(), "benchmarks/results/latest.json must exist")
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        self.assertEqual(latest["tier"], "full")
        self.assertGreaterEqual(len(latest["datasets"]), 4)

        env = build_subprocess_env()
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "pr.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "benchmarks" / "run.py"),
                    "--tier",
                    "pr",
                    "--seeds",
                    "2",
                    "--no-timestamp",
                    "--output-json",
                    str(out_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue(out_json.is_file())
