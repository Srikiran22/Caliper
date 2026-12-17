"""Tests for caliper.toml policy loading, temporal leakage checks, and fault-injection detection rates."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tests._subprocess_env import build_subprocess_env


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

            bad_section = Path(tmp) / "bad_section.toml"
            bad_section.write_text("[audits]\nmax_shared_groups = 99\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(bad_section)

    def test_cli_exits_2_on_unknown_top_level_policy_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_csv = tmp_dir / "train.csv"
            test_csv = tmp_dir / "test.csv"
            bad_toml = tmp_dir / "caliper.toml"

            pd.DataFrame({"grp": ["g1", "g2"], "x": [1.0, 2.0]}).to_csv(train_csv, index=False)
            pd.DataFrame({"grp": ["g2", "g3"], "x": [8.0, 9.0]}).to_csv(test_csv, index=False)
            bad_toml.write_text("[audits]\nmax_shared_groups = 99\n", encoding="utf-8")

            proc = subprocess.run(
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
                    "--policy",
                    str(bad_toml),
                    "--json",
                ],
                capture_output=True,
                text=True,
                env=build_subprocess_env(),
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["exit_code"], 2)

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
                env=build_subprocess_env(),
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

    def test_fault_injection_temporal_fault_does_not_overlap_duplicates(self):
        from caliper import CheckStatus, run_audit
        from scripts.evaluate_fault_injection import DEFAULT_DATA_PATH, _add_clean_temporal_index

        base_df = pd.read_csv(DEFAULT_DATA_PATH)
        feature_cols = [c for c in base_df.columns if c not in {"name", "subject_id", "status"}]
        ts_df = _add_clean_temporal_index(base_df)
        split_at = int(len(ts_df) * 0.75)
        ts_train = ts_df.iloc[:split_at].copy().reset_index(drop=True)
        ts_test = ts_df.iloc[split_at:].copy().reset_index(drop=True)
        # Verify the script itself exposes clean non-duplicate Fault C helper or benchmark checks
        from scripts.evaluate_fault_injection import _inject_temporal_fault

        leaked_train, clean_test = _inject_temporal_fault(
            ts_train, ts_test, rng=pd.Series([0]).to_numpy() if False else __import__("numpy").random.RandomState(0)
        )
        res = {
            r.check_id: r
            for r in run_audit(
                leaked_train, clean_test, target_col="status", time_col="recorded_at", feature_cols=feature_cols
            )
        }
        self.assertEqual(res["temporal_leakage"].status, CheckStatus.FAIL)
        self.assertEqual(res["exact_duplicate_overlap"].status, CheckStatus.PASS)

    def test_sdk_entrypoints_auto_discover_cwd_caliper_toml_and_preserve_overrides(self):
        import os

        import numpy as np

        import caliper
        from caliper.policy import AuditPolicy, EvaluationPolicy, ReleasePolicy

        rng = np.random.default_rng(7)
        n = 60
        df = pd.DataFrame(
            {
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
                "secret_leak": rng.integers(0, 2, size=n),
                "y": rng.integers(0, 2, size=n),
            }
        )
        train_df = df.iloc[:40].copy()
        test_df = df.iloc[40:].copy()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "caliper.toml").write_text(
                "[audit]\n"
                "max_conflicting_label_rows = 0\n"
                "[features]\n"
                'forbidden_columns = ["secret_leak"]\n'
                "[evaluation]\n"
                "min_holdout_metric = 0.99\n"
                "[drift]\n"
                "fail_on_drift = true\n"
                "max_wasserstein_iqr = 0.01\n"
                "[release]\n"
                "require_signature = false\n",
                encoding="utf-8",
            )
            bundle_dir = tmp_path / "bundle"
            bundle_dir.mkdir()
            (bundle_dir / "manifest.json").write_text('{"files":[],"schema_version":"1.1"}', encoding="utf-8")

            prev_cwd = os.getcwd()
            os.chdir(tmp_path)
            try:
                audit_rep = caliper.audit(train_df, test_df, target_col="y")
                audit_checks = {c.check_id: c for c in audit_rep.results}
                self.assertEqual(audit_checks["feature_contract"].status, caliper.CheckStatus.FAIL)

                audit_override = caliper.audit(train_df, test_df, target_col="y", policy=AuditPolicy())
                override_checks = {c.check_id: c for c in audit_override.results}
                self.assertEqual(override_checks["feature_contract"].status, caliper.CheckStatus.NOT_APPLICABLE)

                eval_rep = caliper.evaluate(df, target_col="y")
                eval_checks = {c.check_id: c for c in eval_rep.results}
                self.assertEqual(eval_checks["holdout_performance"].threshold, 0.99)
                self.assertEqual(eval_rep.splits["feature_count"], 2)
                self.assertIsNotNone(eval_rep.policy_info["path"])

                eval_override = caliper.evaluate(
                    df,
                    target_col="y",
                    policy=EvaluationPolicy(min_holdout_metric=0.1),
                )
                override_eval_checks = {c.check_id: c for c in eval_override.results}
                self.assertEqual(override_eval_checks["holdout_performance"].threshold, 0.1)
                self.assertEqual(eval_override.splits["feature_count"], 3)
                self.assertIsNone(eval_override.policy_info["path"])

                drift_rep = caliper.run_drift(
                    reference=train_df[["f1", "f2", "secret_leak"]],
                    current=test_df[["f1", "f2", "secret_leak"]],
                )
                self.assertIsNotNone(drift_rep.policy_info["path"])
                self.assertEqual(drift_rep.summary["common_features"], 2)

                rel_rep = caliper.release_check(bundle_dir)
                self.assertIsNotNone(rel_rep.policy_info["path"])
                rel_checks = {c.check_id: c for c in rel_rep.checks}
                self.assertEqual(rel_checks["artifact_signature"].status, caliper.CheckStatus.SKIPPED)

                rel_override = caliper.release_check(bundle_dir, policy=ReleasePolicy(require_signature=True))
                self.assertIsNone(rel_override.policy_info["path"])
                override_rel_checks = {c.check_id: c for c in rel_override.checks}
                self.assertEqual(override_rel_checks["artifact_signature"].status, caliper.CheckStatus.FAIL)
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
