"""Tests for caliper.audit checks and the `caliper audit` CLI entry point."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class AuditCheckUnitTests(unittest.TestCase):
    def test_exact_duplicate_overlap_detects_shared_rows_and_ignores_target(self):
        from caliper import CheckStatus
        from caliper.audit import check_exact_duplicate_overlap

        train_df = pd.DataFrame({
            "x1": [1.0, 2.0, 3.0],
            "x2": ["a", "b", "c"],
            "y": [0, 1, 0],
        })
        # Same feature vector as row 0 in train_df, even with a different label
        test_leaked = pd.DataFrame({
            "x1": [1.0, 9.0],
            "x2": ["a", "z"],
            "y": [1, 1],
        })
        res_fail = check_exact_duplicate_overlap(train_df, test_leaked, target_col="y")
        self.assertEqual(res_fail.check_id, "exact_duplicate_overlap")
        self.assertEqual(res_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_fail.details["overlap_rows"], 1)
        self.assertAlmostEqual(float(res_fail.metric), 0.5)

        test_clean = pd.DataFrame({
            "x1": [8.0, 9.0],
            "x2": ["y", "z"],
            "y": [0, 1],
        })
        res_pass = check_exact_duplicate_overlap(train_df, test_clean, target_col="y")
        self.assertEqual(res_pass.status, CheckStatus.PASS)
        self.assertEqual(res_pass.details["overlap_rows"], 0)

    def test_group_leakage_handles_overlap_clean_and_skipped(self):
        from caliper import CheckStatus
        from caliper.audit import check_group_leakage

        train_df = pd.DataFrame({"customer_id": ["c1", "c2", "c3"], "x": [1, 2, 3]})
        test_leaked = pd.DataFrame({"customer_id": ["c2", "c4"], "x": [4, 5]})
        test_clean = pd.DataFrame({"customer_id": ["c4", "c5"], "x": [4, 5]})

        res_skipped = check_group_leakage(train_df, test_leaked, group_col=None)
        self.assertEqual(res_skipped.status, CheckStatus.SKIPPED)

        res_fail = check_group_leakage(train_df, test_leaked, group_col="customer_id")
        self.assertEqual(res_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_fail.metric, 1)
        self.assertEqual(res_fail.details["leaked_test_rows"], 1)

        res_pass = check_group_leakage(train_df, test_clean, group_col="customer_id")
        self.assertEqual(res_pass.status, CheckStatus.PASS)
        self.assertEqual(res_pass.metric, 0)


class AuditCliSubprocessTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "caliper", *args],
            capture_output=True,
            text=True,
        )

    def test_cli_exits_0_when_clean_and_emits_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            pd.DataFrame({"customer_id": ["c1", "c2"], "x": [1.0, 2.0], "y": [0, 1]}).to_csv(train_csv, index=False)
            pd.DataFrame({"customer_id": ["c3", "c4"], "x": [3.0, 4.0], "y": [1, 0]}).to_csv(test_csv, index=False)

            proc = self._run_cli(
                "audit",
                "--train",
                str(train_csv),
                "--test",
                str(test_csv),
                "--group-col",
                "customer_id",
                "--target-col",
                "y",
                "--json",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["exit_code"], 0)
            self.assertEqual([c["status"] for c in payload["checks"]], ["PASS", "PASS", "SKIPPED"])

    def test_cli_exits_1_on_group_leakage_or_duplicate_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            pd.DataFrame({"customer_id": ["c1", "c2"], "x": [1.0, 2.0], "y": [0, 1]}).to_csv(train_csv, index=False)
            pd.DataFrame({"customer_id": ["c2", "c3"], "x": [9.0, 4.0], "y": [1, 0]}).to_csv(test_csv, index=False)

            proc = self._run_cli(
                "audit",
                "--train",
                str(train_csv),
                "--test",
                str(test_csv),
                "--group-col",
                "customer_id",
                "--target-col",
                "y",
                "--json",
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertFalse(payload["passed"])
            statuses = {c["check_id"]: c["status"] for c in payload["checks"]}
            self.assertEqual(statuses["exact_duplicate_overlap"], "PASS")
            self.assertEqual(statuses["group_leakage"], "FAIL")

    def test_cli_exits_2_on_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            pd.DataFrame({"x": [1.0], "y": [0]}).to_csv(train_csv, index=False)
            pd.DataFrame({"x": [2.0], "y": [1]}).to_csv(test_csv, index=False)

            # Missing group column -> exit code 2
            proc_bad_col = self._run_cli(
                "audit",
                "--train",
                str(train_csv),
                "--test",
                str(test_csv),
                "--group-col",
                "nonexistent_group",
                "--json",
            )
            self.assertEqual(proc_bad_col.returncode, 2)
            payload = json.loads(proc_bad_col.stdout)
            self.assertEqual(payload["exit_code"], 2)

            # Missing file -> exit code 2
            proc_missing_file = self._run_cli(
                "audit",
                "--train",
                str(tmp_path / "does_not_exist.csv"),
                "--test",
                str(test_csv),
            )
            self.assertEqual(proc_missing_file.returncode, 2)

    def test_console_script_entrypoint_runs_audit_help(self):
        caliper_bin = shutil.which("caliper")
        if caliper_bin is None:
            candidate = Path(sys.executable).with_name("caliper.exe" if sys.platform == "win32" else "caliper")
            self.assertTrue(candidate.exists(), "Expected `caliper` console script next to Python interpreter")
            caliper_bin = str(candidate)
        proc = subprocess.run([caliper_bin, "audit", "--help"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--group-col", proc.stdout)


if __name__ == "__main__":
    unittest.main()
