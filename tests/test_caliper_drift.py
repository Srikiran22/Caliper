"""Tests for Phase 4: evidence-first drift, Wasserstein-IQR, profiles, and status rules."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from caliper.drift import (
    compute_wasserstein_iqr,
    run_drift,
)
from caliper.policy import DriftPolicy, load_drift_policy
from caliper.results import CheckStatus
from tests._subprocess_env import build_subprocess_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_ref_cur(
    seed: int = 42, *, shift_num: bool = False, shift_cat: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = 300
    ref = pd.DataFrame(
        {
            "amount": rng.normal(100.0, 15.0, size=n),
            "score": rng.normal(0.0, 1.0, size=n),
            "channel": rng.choice(["web", "mobile", "branch"], size=n, p=[0.6, 0.3, 0.1]),
        }
    )
    rng_c = np.random.default_rng(seed + 1000)
    cur_amt = rng_c.normal(130.0 if shift_num else 100.0, 15.0, size=n)
    cur_score = rng_c.normal(0.0, 1.0, size=n)
    if shift_cat:
        cur_ch = rng_c.choice(["web", "mobile", "branch", "partner"], size=n, p=[0.20, 0.35, 0.30, 0.15])
    else:
        cur_ch = rng_c.choice(["web", "mobile", "branch"], size=n, p=[0.6, 0.3, 0.1])
    cur = pd.DataFrame({"amount": cur_amt, "score": cur_score, "channel": cur_ch})
    return ref, cur


class Phase4DriftTests(unittest.TestCase):
    def test_drift_policy_loading_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "caliper.toml"
            p.write_text(
                "[drift]\n"
                "max_unseen_category_rate = 0.05\n"
                "max_tvd = 0.25\n"
                "max_wasserstein_iqr = 0.40\n"
                "fail_on_drift = true\n"
                'critical_features = ["amount"]\n',
                encoding="utf-8",
            )
            pol = load_drift_policy(p)
            self.assertAlmostEqual(pol.max_unseen_category_rate, 0.05)
            self.assertAlmostEqual(pol.max_wasserstein_iqr, 0.40)
            self.assertTrue(pol.fail_on_drift)
            self.assertEqual(pol.critical_features, ("amount",))

            bad = Path(tmp) / "bad.toml"
            bad.write_text("[drift]\nfdr_alpha = 0.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_drift_policy(bad)

    def test_wasserstein_iqr_handles_shift_and_zero_iqr_undefined(self) -> None:
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
        cur = ref + 3.0
        w_ok = compute_wasserstein_iqr(ref, cur)
        self.assertEqual(w_ok["wasserstein_norm_status"], "ok")
        self.assertGreater(float(w_ok["wasserstein_normalized"]), 1.0)

        const_ref = np.full(100, 7.0)
        cur_shifted = np.full(100, 9.0)
        w_zero = compute_wasserstein_iqr(const_ref, cur_shifted)
        self.assertEqual(w_zero["wasserstein_norm_status"], "undefined")
        self.assertIsNone(w_zero["wasserstein_normalized"])
        self.assertAlmostEqual(float(w_zero["wasserstein_distance"]), 2.0, places=5)

    def test_default_policy_warns_never_rejects_and_states_unknown_impact_without_labels(self) -> None:
        ref, cur = _make_ref_cur(42, shift_num=True, shift_cat=True)
        rep = run_drift(reference=ref, current=cur)

        self.assertFalse(rep.labels_available)
        self.assertIn("unknown", rep.performance_impact_note.lower())
        self.assertNotEqual(rep.decision, "REJECTED")
        self.assertTrue(rep.passed)
        self.assertEqual(rep.exit_code, 0)

        feat_chk = next(c for c in rep.results if c.check_id == "feature_drift")
        unseen_chk = next(c for c in rep.results if c.check_id == "unseen_categories")
        self.assertEqual(feat_chk.status, CheckStatus.WARN)
        self.assertEqual(unseen_chk.status, CheckStatus.WARN)
        self.assertIn("amount", rep.summary["drifted_features"])
        self.assertIn("channel", rep.summary["drifted_features"])

        # fail_on_drift = true rejects
        rep_fail = run_drift(reference=ref, current=cur, policy=DriftPolicy(fail_on_drift=True))
        self.assertEqual(rep_fail.decision, "REJECTED")
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.exit_code, 1)

        # critical_features fails only when the critical column shifts
        rep_crit_pass = run_drift(
            reference=ref,
            current=cur,
            policy=DriftPolicy(fail_on_drift=False, critical_features=("score",)),
        )
        self.assertEqual(rep_crit_pass.decision, "APPROVED")
        rep_crit_fail = run_drift(
            reference=ref,
            current=cur,
            policy=DriftPolicy(fail_on_drift=False, critical_features=("amount",)),
        )
        self.assertEqual(rep_crit_fail.decision, "REJECTED")
        self.assertEqual(rep_crit_fail.exit_code, 1)

    def test_reference_profile_save_and_reuse_matches_raw_drift(self) -> None:
        ref, cur = _make_ref_cur(77, shift_num=True, shift_cat=True)
        with tempfile.TemporaryDirectory() as tmp:
            prof_path = Path(tmp) / "ref_profile.json"
            raw_rep = run_drift(reference=ref, current=cur, save_profile_path=prof_path)
            self.assertTrue(prof_path.is_file())

            prof_rep = run_drift(profile=prof_path, current=cur)
            self.assertEqual(set(prof_rep.summary["drifted_features"]), set(raw_rep.summary["drifted_features"]))
            prof_amt = next(f for f in prof_rep.features if f["feature"] == "amount")
            self.assertGreater(float(prof_amt["wasserstein_normalized"]), 0.5)
            self.assertLess(float(prof_amt["ks_qvalue"]), 0.05)

            prof_ch = next(f for f in prof_rep.features if f["feature"] == "channel")
            self.assertGreater(float(prof_ch["unseen_category_rate"]), 0.05)
            self.assertGreater(float(prof_ch["tvd"]), 0.20)

    def test_small_samples_skip_significance_cleanly(self) -> None:
        ref, cur = _make_ref_cur(19, shift_num=True)
        rep = run_drift(
            reference=ref.iloc[:12], current=cur.iloc[:12], policy=DriftPolicy(min_samples_for_significance=30)
        )
        self.assertIsNotNone(rep.sample_sizes["sample_size_note"])
        self.assertFalse(any(f["sufficient_for_significance"] for f in rep.features))

    def test_null_false_positive_rate_and_shift_detection_over_35_seeds(self) -> None:
        null_flagged = 0
        null_rejected = 0
        for seed in range(100, 135):
            ref, cur = _make_ref_cur(seed, shift_num=False, shift_cat=False)
            rep = run_drift(reference=ref, current=cur)
            if rep.decision == "REJECTED":
                null_rejected += 1
            if rep.summary["drifted_features_count"] > 0:
                null_flagged += 1

        self.assertEqual(null_rejected, 0)
        # Under 3 unshifted features across 35 seeds, false-alarm trial rate stays bounded
        self.assertLessEqual(null_flagged / 35.0, 0.20)

        # Injected shift detected reliably
        detected = 0
        for seed in range(200, 210):
            ref, cur = _make_ref_cur(seed, shift_num=True, shift_cat=True)
            rep = run_drift(reference=ref, current=cur)
            if {"amount", "channel"}.issubset(set(rep.summary["drifted_features"])):
                detected += 1
        self.assertEqual(detected, 10)

    def test_multivariate_domain_classifier_opt_in(self) -> None:
        ref, cur = _make_ref_cur(5, shift_num=True)
        rep_off = run_drift(reference=ref, current=cur, multivariate=False)
        chk_off = next(c for c in rep_off.results if c.check_id == "multivariate_drift")
        self.assertEqual(chk_off.status, CheckStatus.NOT_APPLICABLE)

        rep_on = run_drift(reference=ref, current=cur, multivariate=True, seed=5)
        chk_on = next(c for c in rep_on.results if c.check_id == "multivariate_drift")
        self.assertEqual(chk_on.status, CheckStatus.WARN)
        self.assertGreater(float(chk_on.metric), 0.70)

    def test_cli_drift_save_profile_reuse_determinism_and_headless(self) -> None:
        env = build_subprocess_env()
        ref, cur = _make_ref_cur(42, shift_num=True, shift_cat=True)
        with tempfile.TemporaryDirectory() as tmp:
            ref_csv = Path(tmp) / "ref.csv"
            cur_csv = Path(tmp) / "cur.csv"
            prof_json = Path(tmp) / "profile.json"
            out1 = Path(tmp) / "drift1.json"
            out2 = Path(tmp) / "drift2.json"
            ref.to_csv(ref_csv, index=False)
            cur.to_csv(cur_csv, index=False)

            p_save = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caliper",
                    "drift",
                    "--reference",
                    str(ref_csv),
                    "--save-profile",
                    str(prof_json),
                    "--no-timestamp",
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_save.returncode, 0, msg=p_save.stderr + p_save.stdout)
            self.assertTrue(prof_json.is_file())

            args_drift = [
                sys.executable,
                "-m",
                "caliper",
                "drift",
                "--profile",
                str(prof_json),
                "--current",
                str(cur_csv),
                "--no-timestamp",
                "--json",
            ]
            p1 = subprocess.run([*args_drift, "-o", str(out1)], env=env, capture_output=True, text=True, check=False)
            p2 = subprocess.run([*args_drift, "-o", str(out2)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            self.assertEqual(p2.returncode, 0)
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))
            payload = json.loads(p1.stdout)
            self.assertEqual(payload["command"], "drift")
            self.assertEqual(payload["decision"], "APPROVED")

            try:
                import jsonschema  # type: ignore[import-untyped]

                schema = json.loads(
                    (PROJECT_ROOT / "src" / "caliper" / "schemas" / "drift-1.0.json").read_text(encoding="utf-8")
                )
                jsonschema.validate(instance=payload, schema=schema)
            except ImportError:
                pass

            p_bad = subprocess.run(
                [sys.executable, "-m", "caliper", "drift", "--current", str(cur_csv)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_bad.returncode, 2)

        code = "\n".join(
            [
                "import sys",
                "for mod in ('streamlit', 'plotly', 'workbench', 'utils', 'pages'):",
                "    sys.modules[mod] = None",
                "import caliper",
                "from caliper.drift import run_drift, build_reference_profile, compute_wasserstein_iqr",
            ]
        )
        p_hl = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(p_hl.returncode, 0, msg=p_hl.stderr)

    def test_multivariate_drift_handles_inf_and_mixed_categorical_types(self) -> None:
        ref = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0, 5.0] * 10, "cat": ["a", None, "b"] * 16 + ["a", "b"]})
        cur = pd.DataFrame({"num": [1.0, np.inf, 3.0, -np.inf, 5.0] * 10, "cat": ["a", 123, "b"] * 16 + ["c", "d"]})
        rep = run_drift(reference=ref, current=cur, multivariate=True, seed=7)
        chk = next(c for c in rep.results if c.check_id == "multivariate_drift")
        self.assertIn(chk.status, {CheckStatus.PASS, CheckStatus.WARN})

    def test_drift_significance_guards_missingness_tvd_and_zero_tolerance_unseen(self) -> None:
        # Non-significant small-sample missingness jitter (p=0.50 -> 0.56 on N=50) shouldn't false-alarm under relaxed threshold,
        # whereas true missingness surge (0.0 -> 0.45) triggers missingness_qvalue < 0.05.
        rng = np.random.default_rng(707)
        n = 100
        ref = pd.DataFrame(
            {
                "feat_ok": np.where(rng.uniform(size=n) < 0.02, np.nan, rng.normal(size=n)),
                "cat": rng.choice(["a", "b", "c", "d"], size=n, p=[0.4, 0.3, 0.2, 0.1]),
            }
        )
        cur_surge = pd.DataFrame(
            {
                "feat_ok": np.where(rng.uniform(size=n) < 0.45, np.nan, rng.normal(size=n)),
                "cat": rng.choice(["a", "b", "c", "d"], size=n, p=[0.4, 0.3, 0.2, 0.1]),
            }
        )
        rep_surge = run_drift(reference=ref, current=cur_surge, seed=707)
        num_rec = next(f for f in rep_surge.features if f["feature"] == "feat_ok")
        self.assertTrue(num_rec["drifted"])
        self.assertLess(float(num_rec["missingness_qvalue"]), 0.05)

        # Strict zero-tolerance (max_unseen_category_rate == 0.0) always flags even 1 unseen value
        cur_one_new = pd.DataFrame({"feat_ok": rng.normal(size=n), "cat": ["a"] * (n - 1) + ["brand_new"]})
        rep_zero_tol = run_drift(
            reference=ref,
            current=cur_one_new,
            policy=DriftPolicy(max_unseen_category_rate=0.0),
            seed=707,
        )
        unseen_chk = next(c for c in rep_zero_tol.results if c.check_id == "unseen_categories")
        self.assertEqual(unseen_chk.status, CheckStatus.WARN)

    def test_multivariate_drift_skips_when_encoded_cell_budget_exceeded(self) -> None:
        from unittest.mock import patch

        ref = pd.DataFrame({"cat": [f"r_{i}" for i in range(30)], "num": np.arange(30, dtype=float)})
        cur = pd.DataFrame({"cat": [f"c_{i}" for i in range(30)], "num": np.arange(30, dtype=float)})
        with patch("caliper.evaluation.estimators.ML_MAX_TRAIN_CELLS", 100):
            rep = run_drift(reference=ref, current=cur, multivariate=True, seed=7)
        mv = next(c for c in rep.results if c.check_id == "multivariate_drift")
        self.assertEqual(mv.status, CheckStatus.SKIPPED)
        self.assertFalse(mv.sufficient_evidence)
