"""Tests for caliper.audit checks and the `caliper audit` CLI entry point."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests._subprocess_env import build_subprocess_env


class AuditCheckUnitTests(unittest.TestCase):
    def test_exact_duplicate_overlap_detects_shared_rows_and_ignores_target(self):
        from caliper import CheckStatus
        from caliper.audit import check_exact_duplicate_overlap

        train_df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0],
                "x2": ["a", "b", "c"],
                "y": [0, 1, 0],
            }
        )
        # Same feature vector as row 0 in train_df, even with a different label
        test_leaked = pd.DataFrame(
            {
                "x1": [1.0, 9.0],
                "x2": ["a", "z"],
                "y": [1, 1],
            }
        )
        res_fail = check_exact_duplicate_overlap(train_df, test_leaked, target_col="y")
        self.assertEqual(res_fail.check_id, "exact_duplicate_overlap")
        self.assertEqual(res_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_fail.details["overlap_rows"], 1)
        self.assertAlmostEqual(float(res_fail.metric), 0.5)

        test_clean = pd.DataFrame(
            {
                "x1": [8.0, 9.0],
                "x2": ["y", "z"],
                "y": [0, 1],
            }
        )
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

    def test_rejects_nan_inf_and_bool_thresholds(self):
        from caliper.audit import (
            check_exact_duplicate_overlap,
            check_group_leakage,
            check_temporal_leakage,
        )

        train_df = pd.DataFrame({"gid": ["g1"], "ts": [1], "x": [1.0]})
        test_df = pd.DataFrame({"gid": ["g1"], "ts": [2], "x": [1.0]})

        for bad_rate in (float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                check_exact_duplicate_overlap(train_df, test_df, max_overlap_rate=bad_rate)

        with self.assertRaises(ValueError):
            check_group_leakage(train_df, test_df, group_col="gid", max_shared_groups=True)
        with self.assertRaises(ValueError):
            check_temporal_leakage(train_df, test_df, time_col="ts", max_future_leak_rows=True)

    def test_exact_duplicate_handles_ndarray_cells_and_distinguishes_bool_from_int(self):
        from caliper import CheckStatus
        from caliper.audit import check_exact_duplicate_overlap

        train_arr = pd.DataFrame({"vec": [np.array([1, 2]), np.array([3, 4])], "y": [0, 1]})
        test_arr_dup = pd.DataFrame({"vec": [np.array([1, 2]), np.array([5, 6])], "y": [1, 0]})
        res_arr = check_exact_duplicate_overlap(train_arr, test_arr_dup, target_col="y")
        self.assertEqual(res_arr.status, CheckStatus.FAIL)
        self.assertEqual(res_arr.details["overlap_rows"], 1)

        train_bool = pd.DataFrame({"flag": [True], "num": [1], "y": [0]})
        test_int = pd.DataFrame({"flag": [1], "num": [1.0], "y": [1]})
        res_bool = check_exact_duplicate_overlap(train_bool, test_int, target_col="y")
        self.assertEqual(res_bool.status, CheckStatus.PASS)
        self.assertEqual(res_bool.details["overlap_rows"], 0)

    def test_rejects_duplicate_column_names(self):
        from caliper.audit import (
            check_exact_duplicate_overlap,
            check_group_leakage,
            check_temporal_leakage,
        )

        dup_train = pd.DataFrame([[1, 2, 3]], columns=["a", "a", "ts"])
        clean_test = pd.DataFrame({"a": [4], "ts": [5]})

        with self.assertRaises(ValueError):
            check_exact_duplicate_overlap(dup_train, clean_test)
        with self.assertRaises(ValueError):
            check_group_leakage(dup_train, clean_test, group_col="a")
        with self.assertRaises(ValueError):
            check_temporal_leakage(dup_train, clean_test, time_col="ts")

    def test_group_leakage_canonicalizes_mixed_int_str_dtypes_and_flags_nulls(self):
        from caliper import CheckStatus
        from caliper.audit import check_group_leakage

        train_int = pd.DataFrame({"gid": [1, 2], "x": [1.0, 2.0]})
        test_str = pd.DataFrame({"gid": ["1", "3"], "x": [3.0, 4.0]})
        res_mixed = check_group_leakage(train_int, test_str, group_col="gid")
        self.assertEqual(res_mixed.status, CheckStatus.FAIL)
        self.assertEqual(res_mixed.metric, 1)
        self.assertTrue(res_mixed.details["dtype_mismatch"])

        train_all_null = pd.DataFrame({"gid": [None, None], "x": [1.0, 2.0]})
        test_ok = pd.DataFrame({"gid": ["g1", "g2"], "x": [3.0, 4.0]})
        res_all_null = check_group_leakage(train_all_null, test_ok, group_col="gid")
        self.assertEqual(res_all_null.status, CheckStatus.SKIPPED)
        self.assertAlmostEqual(res_all_null.details["train_null_rate"], 1.0)

        train_many_null = pd.DataFrame({"gid": ["g0", None, None, None], "x": [1.0, 2.0, 3.0, 4.0]})
        res_warn = check_group_leakage(train_many_null, test_ok, group_col="gid")
        self.assertEqual(res_warn.status, CheckStatus.WARN)
        self.assertAlmostEqual(res_warn.details["train_null_rate"], 0.75)

        test_leaked_with_nulls = pd.DataFrame({"gid": ["g0", "g9"], "x": [3.0, 4.0]})
        res_fail_over_warn = check_group_leakage(train_many_null, test_leaked_with_nulls, group_col="gid")
        self.assertEqual(res_fail_over_warn.status, CheckStatus.FAIL)

    def test_temporal_leakage_handles_mixed_tz_boundary_ties_nulls_and_rejects_bool_inf(self):
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        train_utc = pd.DataFrame({"ts": ["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"], "x": [1, 2]})
        test_naive = pd.DataFrame({"ts": ["2025-01-03 00:00:00", "2025-01-04 00:00:00"], "x": [3, 4]})
        res_tz_pass = check_temporal_leakage(train_utc, test_naive, time_col="ts")
        self.assertEqual(res_tz_pass.status, CheckStatus.PASS)

        train_utc_future = pd.DataFrame({"ts": ["2025-01-01T00:00:00Z", "2025-01-05T00:00:00Z"], "x": [1, 2]})
        res_tz_fail = check_temporal_leakage(train_utc_future, test_naive, time_col="ts")
        self.assertEqual(res_tz_fail.status, CheckStatus.FAIL)

        train_tie = pd.DataFrame({"ts": ["2025-01-01", "2025-01-03"], "x": [1, 2]})
        test_tie = pd.DataFrame({"ts": ["2025-01-03", "2025-01-04"], "x": [3, 4]})
        res_tie_fail = check_temporal_leakage(train_tie, test_tie, time_col="ts")
        self.assertEqual(res_tie_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_tie_fail.details["boundary_tie_rows"], 1)

        res_tie_allowed = check_temporal_leakage(train_tie, test_tie, time_col="ts", allow_boundary_ties=True)
        self.assertEqual(res_tie_allowed.status, CheckStatus.PASS)

        train_bool = pd.DataFrame({"ts": [True, False], "x": [1, 2]})
        test_bool = pd.DataFrame({"ts": [False, True], "x": [3, 4]})
        with self.assertRaises(ValueError):
            check_temporal_leakage(train_bool, test_bool, time_col="ts")

        train_inf = pd.DataFrame({"ts": [1.0, float("inf")], "x": [1, 2]})
        test_num = pd.DataFrame({"ts": [3.0, 4.0], "x": [3, 4]})
        with self.assertRaises(ValueError):
            check_temporal_leakage(train_inf, test_num, time_col="ts")

        train_nulls = pd.DataFrame({"ts": ["2025-01-01", None, None, None], "x": [1, 2, 3, 4]})
        res_time_warn = check_temporal_leakage(train_nulls, test_tie, time_col="ts")
        self.assertEqual(res_time_warn.status, CheckStatus.WARN)
        self.assertAlmostEqual(res_time_warn.details["train_null_rate"], 0.75)

        train_all_null = pd.DataFrame({"ts": [None, None], "x": [1, 2]})
        res_time_skip = check_temporal_leakage(train_all_null, test_tie, time_col="ts")
        self.assertEqual(res_time_skip.status, CheckStatus.SKIPPED)

    def test_cli_exits_3_on_unexpected_runtime_error_with_json(self):
        from caliper.cli import main as caliper_cli_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            pd.DataFrame({"x": [1.0], "y": [0]}).to_csv(train_csv, index=False)
            pd.DataFrame({"x": [2.0], "y": [1]}).to_csv(test_csv, index=False)

            with mock.patch("caliper.cli.run_audit", side_effect=RuntimeError("boom")):
                import contextlib
                import io

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = caliper_cli_main(["audit", "--train", str(train_csv), "--test", str(test_csv), "--json"])
                self.assertEqual(code, 3)
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["exit_code"], 3)
                self.assertFalse(payload["passed"])
                self.assertIn("boom", payload["error"])


class AuditCliSubprocessTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "caliper", *args],
            capture_output=True,
            text=True,
            env=build_subprocess_env(),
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
            statuses = {c["check_id"]: c["status"] for c in payload["checks"]}
            self.assertEqual(statuses["exact_duplicate_overlap"], "PASS")
            self.assertEqual(statuses["group_leakage"], "PASS")
            self.assertEqual(statuses["temporal_leakage"], "SKIPPED")
            self.assertEqual(statuses["conflicting_labels"], "PASS")
            self.assertEqual(statuses["feature_contract"], "NOT_APPLICABLE")
            self.assertEqual(statuses["target_proxy"], "SKIPPED")
            self.assertEqual(statuses["schema_novelty"], "PASS")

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

    def test_cli_exits_2_with_install_hint_when_optional_data_dep_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_pq = tmp_path / "train.parquet"
            test_pq = tmp_path / "test.parquet"
            pd.DataFrame({"x": [1.0, 2.0]}).to_parquet(train_pq, index=False)
            pd.DataFrame({"x": [3.0, 4.0]}).to_parquet(test_pq, index=False)

            script = (
                "import sys\n"
                "class _BlockPyarrow:\n"
                "    def find_spec(self, fullname, path=None, target=None):\n"
                "        if fullname.split('.')[0] == 'pyarrow':\n"
                "            raise ImportError('pyarrow blocked')\n"
                "sys.meta_path.insert(0, _BlockPyarrow())\n"
                "from caliper.cli import main\n"
                f"raise SystemExit(main(['audit', '--train', {str(train_pq)!r}, '--test', {str(test_pq)!r}, '--json']))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env=build_subprocess_env(),
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["exit_code"], 2)
            self.assertIn("caliper[data]", payload["error"])

    def test_cli_output_envelope_validates_schema_supports_output_file_and_no_timestamp(self):
        import importlib.resources

        import jsonschema

        schema = json.loads(
            importlib.resources.files("caliper").joinpath("schemas/audit-1.0.json").read_text(encoding="utf-8")
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            out_a = tmp_path / "out_a.json"
            out_b = tmp_path / "out_b.json"
            pd.DataFrame({"customer_id": ["c1", "c2"], "x": [1.0, 2.0], "y": [0, 1]}).to_csv(train_csv, index=False)
            pd.DataFrame({"customer_id": ["c3", "c4"], "x": [3.0, 4.0], "y": [1, 0]}).to_csv(test_csv, index=False)

            proc_a = self._run_cli(
                "audit",
                "--train",
                str(train_csv),
                "--test",
                str(test_csv),
                "--group-col",
                "customer_id",
                "--target-col",
                "y",
                "--no-timestamp",
                "--output",
                str(out_a),
                "--json",
            )
            proc_b = self._run_cli(
                "audit",
                "--train",
                str(train_csv),
                "--test",
                str(test_csv),
                "--group-col",
                "customer_id",
                "--target-col",
                "y",
                "--no-timestamp",
                "--output",
                str(out_b),
                "--json",
            )
            self.assertEqual(proc_a.returncode, 0, proc_a.stderr)
            self.assertEqual(proc_b.returncode, 0, proc_b.stderr)
            self.assertEqual(out_a.read_text(encoding="utf-8"), out_b.read_text(encoding="utf-8"))
            self.assertEqual(proc_a.stdout, proc_b.stdout)

            payload = json.loads(out_a.read_text(encoding="utf-8"))
            jsonschema.validate(instance=payload, schema=schema)
            self.assertEqual(payload["schema_version"], "1.0")
            self.assertEqual(payload["decision"], "APPROVED")
            self.assertEqual(payload["tool"]["name"], "caliper")
            self.assertNotIn("generated_at", payload)
            self.assertIn("sha256", payload["inputs"]["train"])
            self.assertIn("schema_fingerprint", payload["inputs"]["test"])

    def test_cli_version_flag(self):
        proc = self._run_cli("--version")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("caliper", proc.stdout.lower())

    def test_python_api_audit_returns_audit_report(self):
        import caliper

        train_df = pd.DataFrame({"gid": ["g1", "g2"], "x": [1.0, 2.0], "y": [0, 1]})
        test_df = pd.DataFrame({"gid": ["g2", "g3"], "x": [3.0, 4.0], "y": [1, 0]})
        report = caliper.audit(train_df, test_df, group_col="gid", target_col="y")
        self.assertEqual(report.exit_code, 1)
        self.assertEqual(report.decision, "REJECTED")
        self.assertFalse(report.passed)
        payload = report.to_dict(include_timestamp=False)
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["inputs"]["train"]["rows"], 2)
        self.assertEqual(payload["inputs"]["test"]["rows"], 2)

    def test_in_process_cli_end_to_end_text_and_json_paths(self):
        import contextlib
        import io

        import numpy as np
        from sklearn.ensemble import RandomForestClassifier

        from caliper.cli import main as cli_main

        rng = np.random.default_rng(7)
        n = 140
        df = pd.DataFrame(
            {
                "gid": [f"g{i // 2}" for i in range(n)],
                "f1": rng.normal(size=n),
                "f2": rng.normal(size=n),
                "cat": np.where(np.arange(n) % 2 == 0, "a", "b"),
            }
        )
        df["target"] = ((df["f1"] + 0.6 * df["f2"] + rng.normal(0, 0.2, n)) > 0).astype(int)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_df = df.iloc[:100].reset_index(drop=True)
            te_df = df.iloc[100:].reset_index(drop=True)
            full_csv = root / "full.csv"
            tr_csv = root / "train.csv"
            te_csv = root / "test.csv"
            df.to_csv(full_csv, index=False)
            tr_df.to_csv(tr_csv, index=False)
            te_df.to_csv(te_csv, index=False)

            pol_toml = root / "caliper.toml"
            pol_toml.write_text(
                "[evaluation]\n"
                "min_calibration_positives = 8\n"
                "max_ece = 0.45\n"
                "min_slice_rows = 8\n"
                "min_slice_fraction = 0.05\n"
                "max_worst_slice_gap = 0.50\n"
                "[release]\n"
                'required_checks = ["exact_duplicate_overlap", "group_leakage", "calibration", "artifact_signature"]\n'
                "require_signature = true\n",
                encoding="utf-8",
            )
            audit_json = root / "audit.json"
            audit_html = root / "audit.html"
            eval_json = root / "evaluation.json"
            cmp_json = root / "compare.json"
            prof_json = root / "profile.json"
            drift_json = root / "drift.json"
            priv_pem = root / "keys" / "test.pem"
            kr_json = root / "trusted-keys.json"
            bundle_dir = root / "bundle"
            rel_json = root / "release_decision.json"
            model_path = root / "model.joblib"

            import joblib

            clf = RandomForestClassifier(n_estimators=10, random_state=7).fit(tr_df[["f1", "f2"]], tr_df["target"])
            joblib.dump(clf, model_path)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    cli_main(
                        [
                            "audit",
                            "--train",
                            str(tr_csv),
                            "--test",
                            str(te_csv),
                            "--group-col",
                            "gid",
                            "--target-col",
                            "target",
                            "--html",
                            str(audit_html),
                            "--policy",
                            str(pol_toml),
                            "--output",
                            str(audit_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "evaluate",
                            "--data",
                            str(full_csv),
                            "--target",
                            "target",
                            "--strategy",
                            "group",
                            "--group-col",
                            "gid",
                            "--slice-cols",
                            "cat",
                            "--policy",
                            str(pol_toml),
                            "--output",
                            str(eval_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "compare-splits",
                            "--data",
                            str(full_csv),
                            "--target",
                            "target",
                            "--group-col",
                            "gid",
                            "--repeats",
                            "4",
                            "--output",
                            str(cmp_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "drift",
                            "--reference",
                            str(tr_csv),
                            "--save-profile",
                            str(prof_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "drift",
                            "--reference",
                            str(tr_csv),
                            "--current",
                            str(te_csv),
                            "--policy",
                            str(pol_toml),
                            "--output",
                            str(drift_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "keygen",
                            "--key-id",
                            "cli-test-key",
                            "--private-key",
                            str(priv_pem),
                            "--keyring",
                            str(kr_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "package",
                            "--audit",
                            str(audit_json),
                            "--evaluation",
                            str(eval_json),
                            "--drift",
                            str(drift_json),
                            "--model",
                            str(model_path),
                            "--output-dir",
                            str(bundle_dir),
                            "--policy",
                            str(pol_toml),
                            "--key",
                            str(priv_pem),
                            "--key-id",
                            "cli-test-key",
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    cli_main(["verify", str(bundle_dir), "--keyring", str(kr_json), "--no-timestamp"]),
                    0,
                )
                self.assertEqual(
                    cli_main(
                        [
                            "release",
                            "check",
                            str(bundle_dir),
                            "--keyring",
                            str(kr_json),
                            "--policy",
                            str(pol_toml),
                            "--output",
                            str(rel_json),
                            "--no-timestamp",
                        ]
                    ),
                    0,
                )

            out_text = buf.getvalue()
            self.assertIn("Caliper audit: PASS", out_text)
            self.assertIn("Caliper verify (PASS)", out_text)
            self.assertIn("Caliper release check: APPROVED", out_text)

            # Exercise error handlers (missing file -> exit 2, tampered bundle verify -> exit 4)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                self.assertEqual(
                    cli_main(["audit", "--train", str(root / "missing.csv"), "--test", str(te_csv)]),
                    2,
                )
            (bundle_dir / "manifest.sig").unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["verify", str(bundle_dir), "--keyring", str(kr_json)]), 4)

    def test_launch_ui_help_and_distribution_boundary(self):
        import contextlib
        import importlib.util
        import io
        from unittest import mock

        from caliper.cli import launch_ui

        out_buf = io.StringIO()
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            with contextlib.redirect_stdout(out_buf):
                rc_help = launch_ui(["--help"])
        self.assertEqual(rc_help, 0)
        help_text = out_buf.getvalue()
        self.assertIn("source checkout", help_text.lower())
        self.assertIn("CALIPER_APP_PATH", help_text)
        self.assertIn("caliper[ui]", help_text)

        err_buf = io.StringIO()
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            with contextlib.redirect_stderr(err_buf):
                rc_missing_extra = launch_ui([])
        self.assertEqual(rc_missing_extra, 2)
        self.assertIn("caliper[ui]", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
