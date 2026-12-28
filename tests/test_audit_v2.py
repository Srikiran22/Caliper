"""Tests for Audit v2 checks, splitting strategies, policy rules, and HTML output."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests._subprocess_env import build_subprocess_env


class DuplicateFingerprintAndConflictingLabelsTests(unittest.TestCase):
    def test_vectorized_duplicate_check_matches_reference_across_random_frames(self):
        from caliper.audit.duplicates import _canonical_row, check_exact_duplicate_overlap

        rng = np.random.default_rng(123)
        for trial in range(100):
            n_train = int(rng.integers(3, 18))
            n_test = int(rng.integers(2, 12))
            train_df = pd.DataFrame(
                {
                    "num_int": rng.choice([0, 1, 2, -0, 9], size=n_train),
                    "num_flt": rng.choice([0.0, 1.0, -0.0, np.nan, 2.5], size=n_train),
                    "flag": rng.choice([True, False], size=n_train),
                    "txt": rng.choice(["a", "b", "1", None], size=n_train),
                    "y": rng.integers(0, 2, size=n_train),
                }
            )
            # Sample half from train to force overlaps and half fresh
            take_idx = rng.integers(0, n_train, size=n_test)
            test_df = train_df.iloc[take_idx].copy().reset_index(drop=True)
            if n_test > 1:
                test_df.loc[0, "num_int"] = 999
            if trial % 2 == 0:
                test_df["num_flt"] = test_df["num_flt"].astype("float64")

            res = check_exact_duplicate_overlap(train_df, test_df, target_col="y")
            cols = ["num_int", "num_flt", "flag", "txt"]
            ref_keys = {_canonical_row(r) for r in train_df[cols].itertuples(index=False, name=None)}
            ref_overlap = sum(
                1 for r in test_df[cols].itertuples(index=False, name=None) if _canonical_row(r) in ref_keys
            )
            self.assertEqual(res.details["overlap_rows"], ref_overlap, f"Mismatch on trial {trial}")
            self.assertEqual(res.details["fingerprint_version"], "1")

    def test_id_col_excluded_from_feature_identity_and_conflicting_labels_detected(self):
        from caliper import CheckStatus
        from caliper.audit import check_conflicting_labels, check_exact_duplicate_overlap

        train_df = pd.DataFrame(
            {
                "row_id": ["tr1", "tr2", "tr3"],
                "x1": [1.0, 2.0, 3.0],
                "x2": ["a", "b", "c"],
                "y": [0, 1, 0],
            }
        )
        test_df = pd.DataFrame(
            {
                "row_id": ["te1", "te2"],
                "x1": [1.0, 9.0],
                "x2": ["a", "z"],
                "y": [1, 0],  # te1 matches tr1 features but has conflicting label y=1 vs y=0
            }
        )

        dup_res = check_exact_duplicate_overlap(train_df, test_df, target_col="y", id_col="row_id")
        self.assertEqual(dup_res.status, CheckStatus.FAIL)
        self.assertEqual(dup_res.details["overlap_rows"], 1)
        self.assertIn("te1", dup_res.details["sample_overlap_ids"])

        # Default max_conflicting_label_rows=None emits WARN
        conf_warn = check_conflicting_labels(train_df, test_df, target_col="y", id_col="row_id")
        self.assertEqual(conf_warn.status, CheckStatus.WARN)
        self.assertEqual(conf_warn.metric, 1)
        self.assertIn("te1", conf_warn.details["sample_conflict_ids"])

        # Explicit max_conflicting_label_rows=0 emits FAIL
        conf_fail = check_conflicting_labels(
            train_df, test_df, target_col="y", id_col="row_id", max_conflicting_label_rows=0
        )
        self.assertEqual(conf_fail.status, CheckStatus.FAIL)


class FoldGroupLeakageAndSplittingTests(unittest.TestCase):
    def test_fold_group_leakage_fails_even_when_holdout_is_clean(self):
        from caliper import CheckStatus
        from caliper.audit import check_group_leakage

        # Holdout test groups (g9, g10) are disjoint from train (g1..g4),
        # but g1 appears in both fold 0 and fold 1 within train!
        train_df = pd.DataFrame(
            {
                "gid": ["g1", "g2", "g1", "g3", "g4"],
                "fold": [0, 0, 1, 1, 2],
                "x": [1, 2, 3, 4, 5],
            }
        )
        test_df = pd.DataFrame(
            {
                "gid": ["g9", "g10"],
                "x": [6, 7],
            }
        )
        res = check_group_leakage(train_df, test_df, group_col="gid", folds_col="fold")
        self.assertEqual(res.status, CheckStatus.FAIL)
        self.assertGreater(res.details["fold_shared_groups"], 0)
        self.assertIn("g1", res.details["sample_fold_shared_groups"])

    def test_group_and_time_splitters_are_leak_free_and_deterministic(self):
        from caliper.splitting.strategies import (
            group_holdout_split,
            group_kfold_split,
            stratified_group_kfold_split,
            time_holdout_split,
        )

        df = pd.DataFrame(
            {
                "gid": [f"g{i // 3}" for i in range(30)],
                "ts": pd.date_range("2025-01-01", periods=30, freq="D"),
                "x": np.arange(30, dtype=float),
                "y": ([0, 1, 0] * 10),
            }
        )

        tr_a, te_a = group_holdout_split(df, group_col="gid", test_size=0.25, seed=42)
        tr_b, te_b = group_holdout_split(df, group_col="gid", test_size=0.25, seed=42)
        self.assertEqual(set(tr_a["gid"]) & set(te_a["gid"]), set())
        pd.testing.assert_frame_equal(tr_a, tr_b)
        pd.testing.assert_frame_equal(te_a, te_b)

        for tr_idx, val_idx in group_kfold_split(df, group_col="gid", n_splits=5):
            self.assertEqual(set(df.iloc[tr_idx]["gid"]) & set(df.iloc[val_idx]["gid"]), set())

        for tr_idx, val_idx in stratified_group_kfold_split(df, y=df["y"], group_col="gid", n_splits=4, seed=7):
            self.assertEqual(set(df.iloc[tr_idx]["gid"]) & set(df.iloc[val_idx]["gid"]), set())

        t_tr, t_te = time_holdout_split(df.sample(frac=1.0, random_state=1), time_col="ts", test_size=0.2)
        self.assertLess(t_tr["ts"].max(), t_te["ts"].min())


class TemporalV2ContractProxySchemaTests(unittest.TestCase):
    def test_temporal_v2_enforces_duration_gap_and_label_windows(self):
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        train_df = pd.DataFrame(
            {
                "obs_at": ["2025-01-01", "2025-01-10"],
                "pred_at": ["2025-01-02", "2025-01-11"],
                "label_end": ["2025-01-05", "2025-01-18"],
                "x": [1.0, 2.0],
            }
        )
        test_too_close = pd.DataFrame(
            {
                "obs_at": ["2025-01-13", "2025-01-25"],
                "pred_at": ["2025-01-13", "2025-01-25"],
                "x": [3.0, 4.0],
            }
        )
        # Duration gap 3d < min_time_gap 7d -> FAIL
        res_gap_fail = check_temporal_leakage(train_df, test_too_close, time_col="obs_at", min_time_gap="7d")
        self.assertEqual(res_gap_fail.status, CheckStatus.FAIL)
        self.assertGreater(res_gap_fail.details["embargo_violation_rows"], 0)

        # Label window ends 2025-01-18 >= test start 2025-01-13 -> FAIL even with min_time_gap=0
        res_label_fail = check_temporal_leakage(
            train_df,
            test_too_close,
            time_col="obs_at",
            prediction_time_col="pred_at",
            label_end_col="label_end",
        )
        self.assertEqual(res_label_fail.status, CheckStatus.FAIL)
        self.assertGreater(res_label_fail.details["label_window_leak_rows"], 0)

        test_safe = pd.DataFrame(
            {
                "obs_at": ["2025-01-26", "2025-01-30"],
                "pred_at": ["2025-01-26", "2025-01-30"],
                "x": [3.0, 4.0],
            }
        )
        res_pass = check_temporal_leakage(
            train_df,
            test_safe,
            time_col="obs_at",
            prediction_time_col="pred_at",
            label_end_col="label_end",
            min_time_gap="7d",
        )
        self.assertEqual(res_pass.status, CheckStatus.PASS)

    def test_feature_contract_and_policy_sections(self):
        from caliper import CheckStatus
        from caliper.audit import check_feature_contract
        from caliper.policy import load_policy

        train_df = pd.DataFrame({"fare": [10.0], "total_amount": [12.0], "tip": [2.0]})
        test_df = pd.DataFrame({"fare": [11.0], "total_amount": [13.0], "tip": [2.0]})

        res_na = check_feature_contract(train_df, test_df, target_col="tip")
        self.assertEqual(res_na.status, CheckStatus.NOT_APPLICABLE)

        res_fail = check_feature_contract(train_df, test_df, target_col="tip", forbidden_columns=["total_amount"])
        self.assertEqual(res_fail.status, CheckStatus.FAIL)
        self.assertEqual(res_fail.details["violating_columns"], ["total_amount"])

        res_pass = check_feature_contract(
            train_df.drop(columns=["total_amount"]),
            test_df.drop(columns=["total_amount"]),
            target_col="tip",
            forbidden_columns=["total_amount"],
        )
        self.assertEqual(res_pass.status, CheckStatus.PASS)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "caliper.toml"
            p.write_text(
                '[audit]\nmin_time_gap = "7d"\npromote_warnings = ["target_proxy"]\n'
                '[features]\nforbidden_columns = ["total_amount"]\n',
                encoding="utf-8",
            )
            pol = load_policy(p)
            self.assertEqual(pol.min_time_gap, "7d")
            self.assertEqual(pol.promote_warnings, ("target_proxy",))
            self.assertEqual(pol.forbidden_columns, ("total_amount",))

    def test_target_proxy_and_missingness_leakage_and_sufficiency(self):
        from caliper import CheckStatus
        from caliper.audit import check_target_proxy

        rng = np.random.default_rng(7)
        y = np.array([0, 1] * 30)
        train_df = pd.DataFrame(
            {
                "clean_feat": rng.normal(size=60),
                "leaky_proxy": y.astype(float) + rng.normal(scale=0.01, size=60),
                "post_outcome_null": [np.nan if v == 0 else float(i) for i, v in enumerate(y)],
                "y": y,
            }
        )
        test_df = train_df.iloc[:10].copy()

        res_warn = check_target_proxy(train_df, test_df, target_col="y")
        self.assertEqual(res_warn.status, CheckStatus.WARN)
        flagged = set(res_warn.details["flagged_features"])
        self.assertIn("leaky_proxy", flagged)
        self.assertIn("post_outcome_null", flagged)

        # Insufficient rows -> SKIPPED with sufficient_evidence=False
        tiny = train_df.head(5)
        res_skip = check_target_proxy(tiny, tiny, target_col="y")
        self.assertEqual(res_skip.status, CheckStatus.SKIPPED)
        self.assertFalse(res_skip.sufficient_evidence)

    def test_schema_and_category_novelty_flags_unseen_and_missingness_shift(self):
        from caliper import CheckStatus
        from caliper.audit import check_schema_novelty

        train_df = pd.DataFrame(
            {
                "cat": ["a", "b", "a", "b"] * 5,
                "num": [1.0, 2.0, 3.0, 4.0] * 5,
                "only_train": [1] * 20,
            }
        )
        test_df = pd.DataFrame(
            {
                "cat": ["a", "UNSEEN_1", "UNSEEN_2", "b"] * 5,
                "num": [None, None, None, 1.0] * 5,
                "only_test": [2] * 20,
            }
        )
        res = check_schema_novelty(train_df, test_df)
        self.assertEqual(res.status, CheckStatus.WARN)
        self.assertIn("only_train", res.details["missing_in_test"])
        self.assertIn("only_test", res.details["extra_in_test"])
        self.assertGreater(res.details["max_unseen_category_rate"], 0.0)

    def test_cli_html_report_and_new_audit_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_csv = tmp_path / "train.csv"
            test_csv = tmp_path / "test.csv"
            html_out = tmp_path / "audit.html"
            json_out = tmp_path / "audit.json"

            pd.DataFrame(
                {
                    "row_id": ["r1", "r2", "r3", "r4"],
                    "gid": ["g1", "g2", "g3", "g4"],
                    "ts": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
                    "total_amount": [10.0, 20.0, 30.0, 40.0],
                    "x": [1.0, 2.0, 3.0, 4.0],
                    "y": [0, 1, 0, 1],
                }
            ).to_csv(train_csv, index=False)
            pd.DataFrame(
                {
                    "row_id": ["r5", "r6"],
                    "gid": ["g5", "g6"],
                    "ts": ["2025-01-20", "2025-01-21"],
                    "total_amount": [50.0, 60.0],
                    "x": [5.0, 6.0],
                    "y": [0, 1],
                }
            ).to_csv(test_csv, index=False)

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
                    "--id-col",
                    "row_id",
                    "--group-col",
                    "gid",
                    "--time-col",
                    "ts",
                    "--target-col",
                    "y",
                    "--exclude-cols",
                    "total_amount",
                    "--html",
                    str(html_out),
                    "--output",
                    str(json_out),
                    "--no-timestamp",
                    "--json",
                ],
                capture_output=True,
                text=True,
                env=build_subprocess_env(),
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            statuses = {c["check_id"]: c["status"] for c in payload["checks"]}
            self.assertEqual(statuses["feature_contract"], "FAIL")
            self.assertTrue(html_out.is_file())
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("feature_contract", html_text)
            self.assertIn("REJECTED", html_text)

    def test_missing_evidence_remains_skipped_never_pass_and_failures_include_remediation(self):
        from caliper import CheckStatus, run_audit
        from caliper.audit import check_group_leakage, check_target_proxy, check_temporal_leakage

        tr = pd.DataFrame({"x": [1.0, 2.0, 3.0], "g": [None, None, None], "ts": [None, None, None], "y": [0, 1, 0]})
        te = pd.DataFrame({"x": [4.0, 5.0], "g": ["a", "b"], "ts": ["2025-01-01", "2025-01-02"], "y": [0, 1]})

        # Missing --group-col / --time-col / --target-col and all-null evidence must NEVER return PASS
        for chk in run_audit(tr[["x"]], te[["x"]]):
            if chk.check_id in {"group_leakage", "temporal_leakage", "target_proxy"}:
                self.assertEqual(chk.status, CheckStatus.SKIPPED)
                self.assertFalse(chk.sufficient_evidence)

        grp_null = check_group_leakage(tr, te, group_col="g")
        self.assertEqual(grp_null.status, CheckStatus.SKIPPED)
        self.assertFalse(grp_null.sufficient_evidence)

        ts_null = check_temporal_leakage(tr, te, time_col="ts")
        self.assertEqual(ts_null.status, CheckStatus.SKIPPED)
        self.assertFalse(ts_null.sufficient_evidence)

        proxy_small = check_target_proxy(tr, te, target_col="y")
        self.assertEqual(proxy_small.status, CheckStatus.SKIPPED)
        self.assertFalse(proxy_small.sufficient_evidence)

        # Failed temporal check includes boundaries, affected rate, PII-free indices, and recommended_action
        tr_bad = pd.DataFrame({"x": [1.0, 2.0], "ts": ["2025-01-01", "2025-02-01"], "y": [0, 1]})
        te_bad = pd.DataFrame({"x": [3.0], "ts": ["2025-01-15"], "y": [0]})
        t_fail = check_temporal_leakage(tr_bad, te_bad, time_col="ts")
        self.assertEqual(t_fail.status, CheckStatus.FAIL)
        self.assertIn("train_min", t_fail.details)
        self.assertIn("test_max", t_fail.details)
        self.assertIn("embargo_cutoff", t_fail.details)
        self.assertIn("affected_rate", t_fail.details)
        self.assertIn("sample_violating_row_indices", t_fail.details)
        self.assertIn("recommended_action", t_fail.details)

    def test_ci_release_gate_end_to_end_example(self):
        from caliper import generate_ed25519_keypair
        from examples.ci_release_gate.run_release_gate import run_ci_release_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts_dir = root / "artifacts" / "release-gate"
            trust_dir = root / "external-trust"
            priv_pem = trust_dir / "ci-signing.pem"
            pinned_kr = trust_dir / "trusted-keys.json"
            generate_ed25519_keypair("ci-pinned-2026", priv_pem, keyring_path=pinned_kr)

            decision = run_ci_release_gate(
                artifacts_dir,
                private_key_path=priv_pem,
                keyring_path=pinned_kr,
                key_id="ci-pinned-2026",
            )
            self.assertEqual(decision["decision"], "APPROVED")
            self.assertEqual(decision["exit_code"], 0)
            self.assertEqual(decision["verified_key_id"], "ci-pinned-2026")
            self.assertTrue((artifacts_dir / "release_bundle" / "manifest.sig").is_file())
            self.assertEqual(
                list(artifacts_dir.rglob("*.pem")),
                [],
                "CI artifact output directory must never contain any private key (.pem) files!",
            )

        wf_text = (Path(__file__).resolve().parents[1] / "examples" / "ci_release_gate" / "workflow.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('pip install ".[security]"', wf_text)
        self.assertNotIn('pip install "caliper[security]"', wf_text)
        self.assertIn("secrets.CALIPER_SIGNING_PRIVATE_KEY", wf_text)
        self.assertIn("actions/download-artifact", wf_text)
        self.assertIn("caliper release check", wf_text)

    def test_temporal_check_handles_duplicate_index_with_mismatched_nulls(self):
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        # Duplicate index 0 where each row is valid (t <= pred_t):
        # row 0a (Jan 10 <= Jan 20), row 0b (Jan 1 <= Jan 2), row 1 (Jan 3 <= Jan 4).
        # Cartesian alignment on duplicated index falsely flags 10 > 2 as a violation!
        tr_clean = pd.DataFrame(
            {
                "t": [pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-03")],
                "pred_t": [pd.NaT, pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-04")],
            },
            index=[0, 0, 1],
        )
        te = pd.DataFrame(
            {
                "t": [pd.Timestamp("2025-02-01"), pd.Timestamp("2025-02-02")],
                "pred_t": [pd.Timestamp("2025-02-02"), pd.Timestamp("2025-02-03")],
            },
            index=[0, 1],
        )
        res_clean = check_temporal_leakage(tr_clean, te, time_col="t", prediction_time_col="pred_t")
        self.assertEqual(res_clean.status, CheckStatus.PASS)
        self.assertEqual(res_clean.details["pred_order_violations"], 0)

    def test_temporal_audit_no_double_counting_test_order_and_tz_alignment(self):
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        # 1. Overlapping future time_col AND time_col > prediction_time_col on the same single train row -> metric=1
        tr_overlap = pd.DataFrame(
            {
                "obs": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-15")],
                "pred": [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-02-10")],
            }
        )
        te_clean = pd.DataFrame(
            {
                "obs": [pd.Timestamp("2025-02-01"), pd.Timestamp("2025-02-20")],
                "pred": [pd.Timestamp("2025-02-02"), pd.Timestamp("2025-02-21")],
            }
        )
        res_overlap = check_temporal_leakage(tr_overlap, te_clean, time_col="obs", prediction_time_col="pred")
        self.assertEqual(res_overlap.status, CheckStatus.FAIL)
        self.assertEqual(res_overlap.metric, 1)
        self.assertEqual(res_overlap.details["affected_rows"], 1)
        self.assertEqual(res_overlap.details["pred_order_violations"], 1)

        # 2. Test-only pred_order violation must NOT report train future_train_rows > 0 or '0/N train row(s)'
        tr_ok = pd.DataFrame(
            {
                "obs": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")],
                "pred": [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")],
            }
        )
        te_bad_pred = pd.DataFrame(
            {
                "obs": [pd.Timestamp("2025-02-10"), pd.Timestamp("2025-02-11")],
                "pred": [pd.Timestamp("2025-02-05"), pd.Timestamp("2025-02-12")],
            }
        )
        res_test_only = check_temporal_leakage(tr_ok, te_bad_pred, time_col="obs", prediction_time_col="pred")
        self.assertEqual(res_test_only.status, CheckStatus.FAIL)
        self.assertEqual(res_test_only.details["affected_rows"], 0)
        self.assertEqual(res_test_only.details["future_train_rows"], 0)
        self.assertEqual(res_test_only.details["test_pred_order_violations"], 1)
        self.assertNotIn("0/2 train row(s)", res_test_only.message)

        # 3. Naive time_col + naive prediction_time_col (earlier than test time_col) + tz-aware label_end_col
        tr_tz = pd.DataFrame(
            {
                "obs": ["2025-01-01", "2025-01-10"],
                "pred": ["2025-01-02", "2025-01-11"],
                "label_end": ["2025-01-03T00:00:00Z", "2025-01-12T00:00:00Z"],
            }
        )
        te_tz = pd.DataFrame(
            {
                "obs": ["2025-01-20", "2025-01-25"],
                # test pred cutoff 2025-01-08 is earlier than train row 1 obs=2025-01-10!
                "pred": ["2025-01-08", "2025-01-26"],
            }
        )
        res_tz = check_temporal_leakage(
            tr_tz, te_tz, time_col="obs", prediction_time_col="pred", label_end_col="label_end"
        )
        self.assertEqual(res_tz.status, CheckStatus.FAIL)
        self.assertEqual(res_tz.details["strictly_future_rows"], 1)

    def test_target_proxy_reports_active_threshold_for_regression_proxy(self):
        from caliper import CheckStatus
        from caliper.audit import check_target_proxy

        rng = np.random.default_rng(7)
        y = np.linspace(0.0, 100.0, 120)
        # Construct feature with R^2 ~= 0.92 (above 0.90 r2_threshold, below 0.95 auc_threshold)
        noise = rng.normal(0.0, 1.0, size=120)
        noise -= np.mean(noise)
        noise = noise - (np.dot(noise, y - y.mean()) / np.dot(y - y.mean(), y - y.mean())) * (y - y.mean())
        target_var = float(np.var(y))
        scale = float(np.sqrt(target_var * (1.0 - 0.92) / (0.92 * np.var(noise))))
        x_proxy = y + scale * noise
        df_tr = pd.DataFrame({"proxy_r2": x_proxy, "y": y})
        df_te = df_tr.iloc[:20].copy()

        res = check_target_proxy(df_tr, df_te, target_col="y", auc_threshold=0.95, r2_threshold=0.90)
        self.assertEqual(res.status, CheckStatus.WARN)
        self.assertAlmostEqual(res.metric, 0.92, places=2)
        self.assertEqual(res.threshold, 0.90)

    def test_temporal_audit_auxiliary_nulls_emit_skipped_or_warn_and_track_coverage(self) -> None:
        from caliper import CheckStatus
        from caliper.audit import check_temporal_leakage

        tr_all_null_label = pd.DataFrame(
            {
                "obs": ["2025-01-01", "2025-01-02"],
                "label_end": [None, None],
            }
        )
        te = pd.DataFrame({"obs": ["2025-01-10", "2025-01-11"]})
        res_skip = check_temporal_leakage(tr_all_null_label, te, time_col="obs", label_end_col="label_end")
        self.assertEqual(res_skip.status, CheckStatus.SKIPPED)
        self.assertFalse(res_skip.sufficient_evidence)

        # Partial auxiliary nulls exceeding max_null_rate emit WARN and record evaluated counts
        tr_partial = pd.DataFrame(
            {
                "obs": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
                "pred": ["2025-01-02", None, None, None],
                "label_end": ["2025-01-03", None, None, None],
            }
        )
        te_partial = pd.DataFrame(
            {
                "obs": ["2025-01-10", "2025-01-11"],
                "pred": ["2025-01-11", "2025-01-12"],
            }
        )
        res_warn = check_temporal_leakage(
            tr_partial,
            te_partial,
            time_col="obs",
            prediction_time_col="pred",
            label_end_col="label_end",
            max_null_rate=0.50,
        )
        self.assertEqual(res_warn.status, CheckStatus.WARN)
        self.assertEqual(res_warn.details["prediction_time_train_null_rows"], 3)
        self.assertEqual(res_warn.details["prediction_time_train_evaluated_rows"], 1)
        self.assertEqual(res_warn.details["label_end_train_null_rows"], 3)
        self.assertEqual(res_warn.details["label_end_evaluated_rows"], 1)

    def test_group_leakage_combined_threshold_and_message_consistency(self):
        from caliper import CheckStatus
        from caliper.audit import check_group_leakage

        # 1 group shared between train/test ("g1") and 1 distinct group shared across folds ("g2"):
        # combined leaked groups = 2 > max_shared_groups=1 -> must FAIL and report both modes.
        train_df = pd.DataFrame(
            {
                "gid": ["g1", "g2", "g2", "g3", "g4"],
                "fold": [0, 0, 1, 1, 2],
                "x": [1, 2, 3, 4, 5],
            }
        )
        test_df = pd.DataFrame({"gid": ["g1", "g9"], "x": [6, 7]})
        res = check_group_leakage(train_df, test_df, group_col="gid", folds_col="fold", max_shared_groups=1)
        self.assertEqual(res.status, CheckStatus.FAIL)
        self.assertEqual(res.metric, 2)
        self.assertEqual(res.threshold, 1)
        self.assertIn("shared group(s) across train and test", res.message)
        self.assertIn("leaking across CV folds", res.message)

        # When both modes individually exceed max_shared_groups=0, both are reported in message
        res_both = check_group_leakage(train_df, test_df, group_col="gid", folds_col="fold", max_shared_groups=0)
        self.assertEqual(res_both.status, CheckStatus.FAIL)
        self.assertIn("shared group(s) across train and test", res_both.message)
        self.assertIn("leaking across CV folds", res_both.message)

        # Skipped message avoids CLI-specific --group-col wording
        res_skip = check_group_leakage(train_df, test_df, group_col=None)
        self.assertNotIn("--group-col", res_skip.message)


if __name__ == "__main__":
    unittest.main()
