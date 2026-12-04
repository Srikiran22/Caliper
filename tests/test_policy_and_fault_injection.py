"""Tests for caliper.toml policy loading, temporal leakage checks, and fault-injection detection rates."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class PolicyConfigTests(unittest.TestCase):
    def test_load_policy_reads_toml_thresholds_and_rejects_invalid_values(self):
        from caliper.policy import AuditPolicy, load_policy

        default_policy = load_policy(None)
        self.assertEqual(default_policy, AuditPolicy())

        with tempfile.TemporaryDirectory() as tmp:
            policy_path = Path(tmp) / "caliper.toml"
            policy_path.write_text(
                "[audit]\nmax_duplicate_overlap_rate = 0.05\nmax_shared_groups = 2\nmax_future_leak_rows = 1\n",
                encoding="utf-8",
            )
            loaded = load_policy(policy_path)
            self.assertAlmostEqual(loaded.max_duplicate_overlap_rate, 0.05)
            self.assertEqual(loaded.max_shared_groups, 2)
            self.assertEqual(loaded.max_future_leak_rows, 1)

            bad_policy = Path(tmp) / "bad.toml"
            bad_policy.write_text("[audit]\nmax_shared_groups = -3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(bad_policy)

    def test_cli_respects_policy_file_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_csv = tmp_dir / "train.csv"
            test_csv = tmp_dir / "test.csv"
            policy_toml = tmp_dir / "caliper.toml"

            # 1 shared group ('g2') out of 2 test rows -> fails default max_shared_groups=0, passes threshold=1
            pd.DataFrame({"grp": ["g1", "g2"], "x": [1.0, 2.0], "y": [0, 1]}).to_csv(train_csv, index=False)
            pd.DataFrame({"grp": ["g2", "g3"], "x": [8.0, 9.0], "y": [1, 0]}).to_csv(test_csv, index=False)
            policy_toml.write_text("[audit]\nmax_shared_groups = 1\n", encoding="utf-8")

            proc_default = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caliper",
                    "audit",
                    "--train",
                    str(train_csv),
                    "--test",
                    str(test_csv),
                    "--group-col",
                    "grp",
                    "--json",
                ],
                capture_output=True,
                text=True,
                cwd=str(tmp_dir),  # temporarily has policy_toml! Use non-policy dir or expect auto-load below
            )
            # With auto-discovered ./caliper.toml allowing max_shared_groups=1, it passes
            self.assertEqual(proc_default.returncode, 0, proc_default.stderr)
            payload = json.loads(proc_default.stdout)
            self.assertTrue(payload["passed"])


class TemporalAndFaultInjectionTests(unittest.TestCase):
    def test_temporal_leakage_catches_future_rows_in_train(self):
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        train_clean = pd.DataFrame({"ts": ["2025-01-01", "2025-01-02"], "x": [1, 2]})
        test_clean = pd.DataFrame({"ts": ["2025-01-03", "2025-01-04"], "x": [3, 4]})
        res_pass = check_temporal_leakage(train_clean, test_clean, time_col="ts")
        self.assertEqual(res_pass.status, CheckStatus.PASS)
        self.assertEqual(res_pass.metric, 0)

        train_leaked = pd.DataFrame({"ts": ["2025-01-01", "2025-01-05"], "x": [1, 2]})
        res_fail = check_temporal_leakage(train_leaked, test_clean, time_col="ts")
        self.assertEqual(res_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_fail.metric, 1)

    def test_fault_injection_benchmark_achieves_perfect_recall_and_zero_false_alarms(self):
        from scripts.evaluate_fault_injection import run_fault_injection_benchmark

        summary = run_fault_injection_benchmark(n_trials=10)
        self.assertEqual(summary["false_alarm_rate"], 0.0)
        self.assertEqual(summary["recall_exact_duplicate_overlap"], 1.0)
        self.assertEqual(summary["recall_group_leakage"], 1.0)
        self.assertEqual(summary["recall_temporal_leakage"], 1.0)


if __name__ == "__main__":
    unittest.main()
