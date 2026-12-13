"""Tests for Phase 3: evaluate, cross-fitting, calibration, worst-slice CIs, and compare-splits."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from caliper.evaluation import (
    compare_splits,
    compute_calibration_metrics,
    evaluate,
    evaluate_slices,
    select_oof_threshold,
)
from caliper.policy import EvaluationPolicy, load_evaluation_policy
from caliper.results import CheckStatus
from caliper.splitting.crossfit import build_cv_splits, collect_oof_predictions
from tests._subprocess_env import build_subprocess_env

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARKINSONS_CSV = PROJECT_ROOT / "examples" / "data" / "parkinsons.csv"


def _make_classification_frame(n_rows: int = 360, seed: int = 42, *, add_bad_slice: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=n_rows,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    cohort = rng.choice(["north", "south"], size=n_rows, p=[0.5, 0.5])
    if add_bad_slice:
        south_mask = cohort == "south"
        flip_mask = south_mask & (rng.random(n_rows) < 0.70)
        y = np.where(flip_mask, 1 - y, y)
    df["cohort"] = cohort
    df["target"] = y.astype(int)
    return df


class Phase3EvaluationTests(unittest.TestCase):
    def test_evaluation_policy_parsing_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "caliper.toml"
            p.write_text(
                "[evaluation]\n"
                'metric = "f1_macro"\n'
                "min_holdout_f1 = 0.65\n"
                "max_ece = 0.12\n"
                "min_calibration_positives = 25\n"
                "max_worst_slice_gap = 0.20\n"
                "min_slice_rows = 30\n"
                "min_slice_fraction = 0.05\n"
                "min_lift_over_baseline = 0.02\n"
                'slice_cols = ["cohort"]\n',
                encoding="utf-8",
            )
            pol = load_evaluation_policy(p)
            self.assertEqual(pol.metric, "f1_macro")
            self.assertAlmostEqual(pol.max_ece, 0.12)
            self.assertEqual(pol.min_calibration_positives, 25)
            self.assertEqual(pol.min_slice_rows, 30)
            self.assertEqual(pol.slice_cols, ("cohort",))

            bad = Path(tmp) / "bad_eval.toml"
            bad.write_text("[evaluation]\nmax_ece = nan\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evaluation_policy(bad)

            unknown = Path(tmp) / "unknown_eval.toml"
            unknown.write_text("[evaluation]\nmade_up_key = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_evaluation_policy(unknown)

    def test_crossfit_collector_never_fabricates_predictions_and_skips_one_class_folds(self) -> None:
        n = 40
        X = pd.DataFrame({"x": np.linspace(0.0, 1.0, n)})
        # First 20 rows are class 0 only -> early expanding-window folds have 1 class and must be skipped.
        y = pd.Series([0] * 22 + [0, 1] * 9)
        splits, _ = build_cv_splits(X, y, strategy="time", n_splits=5)
        res = collect_oof_predictions(
            lambda: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]),
            X,
            y,
            splits=splits,
            problem_type="Classification",
            classes=[0, 1],
            strategy="time",
            calibration_method="sigmoid",
            min_calibration_positives=5,
            positive_class=1,
            seed=42,
        )
        self.assertGreater(res.skipped_folds, 0)
        self.assertLess(res.coverage_fraction, 1.0)
        self.assertEqual(len(res.oof_indices), len(res.oof_predictions))
        # No early single-class fold indices appear in oof_indices
        self.assertTrue(np.all(res.oof_indices >= 20))

    def test_calibration_edge_cases_ties_tiny_positives_and_non_proba(self) -> None:
        # Tied probabilities handled deterministically
        y_bin = np.array([0, 0, 1, 1, 0, 1])
        tied_probs = np.full(6, 0.5)
        cal = compute_calibration_metrics(y_bin, tied_probs, positive_class=1, n_bins=5)
        self.assertAlmostEqual(cal["ece"], 0.0, places=6)

        # Tiny sample / insufficient positives -> SKIPPED with sufficient_evidence=False
        df_small = _make_classification_frame(60, seed=7)
        rep_small = evaluate(
            df_small,
            target_col="target",
            strategy="stratified",
            model="logistic_regression",
            policy=EvaluationPolicy(min_calibration_positives=100, min_slice_rows=10),
        )
        cal_chk = next(c for c in rep_small.results if c.check_id == "calibration")
        self.assertEqual(cal_chk.status, CheckStatus.SKIPPED)
        self.assertFalse(cal_chk.sufficient_evidence)

        # Classifier without predict_proba -> NOT_APPLICABLE
        df_med = _make_classification_frame(200, seed=11)
        rep_svc = evaluate(
            df_med,
            target_col="target",
            strategy="stratified",
            model=LinearSVC(random_state=42),
            policy=EvaluationPolicy(min_calibration_positives=10, min_slice_rows=20),
        )
        cal_svc = next(c for c in rep_svc.results if c.check_id == "calibration")
        self.assertEqual(cal_svc.status, CheckStatus.NOT_APPLICABLE)

    def test_severe_imbalance_respects_explicit_metric_and_isotonic_calibration(self) -> None:
        df = _make_classification_frame(300, seed=99)
        # Force 95/5 severe imbalance while keeping signal
        rng = np.random.default_rng(99)
        score = df["f0"] + 0.8 * df["f1"] + rng.normal(0, 0.3, len(df))
        df["target"] = (score > np.quantile(score, 0.92)).astype(int)

        pol = EvaluationPolicy(
            metric="roc_auc",
            calibration_method="isotonic",
            min_calibration_positives=10,
            min_slice_rows=25,
        )
        rep = evaluate(df, target_col="target", model="random_forest", policy=pol, seed=99)
        self.assertEqual(rep.primary_metric, "roc_auc")
        self.assertEqual(rep.metric_source, "policy")
        self.assertIn("train_positives", rep.metrics)
        self.assertIn("holdout_positives", rep.metrics)
        self.assertIn("holdout_prevalence", rep.metrics)
        self.assertEqual(rep.calibration["method"], "isotonic")

    def test_holdout_rows_never_reach_calibration_or_threshold_selection(self) -> None:
        df = _make_classification_frame(240, seed=13)
        df["row_marker"] = np.arange(len(df), dtype=float)
        df["target"] = (df["f0"] + 0.5 * df["f1"] > 0).astype(int)

        seen_oof_markers: list[np.ndarray] = []
        seen_threshold_len: list[int] = []

        orig_collect = collect_oof_predictions
        orig_select = select_oof_threshold

        def spy_collect(*args, **kwargs):  # type: ignore[no-untyped-def]
            X_arg = args[1]
            seen_oof_markers.append(X_arg["row_marker"].to_numpy().copy())
            return orig_collect(*args, **kwargs)

        def spy_select(*args, **kwargs):  # type: ignore[no-untyped-def]
            y_oof = args[0]
            seen_threshold_len.append(len(y_oof))
            return orig_select(*args, **kwargs)

        with (
            mock.patch("caliper.evaluation.classification.collect_oof_predictions", side_effect=spy_collect),
            mock.patch("caliper.evaluation.classification.select_oof_threshold", side_effect=spy_select),
        ):
            rep = evaluate(
                df,
                target_col="target",
                strategy="stratified",
                test_size=0.25,
                seed=13,
                model="logistic_regression",
                policy=EvaluationPolicy(min_calibration_positives=20, min_slice_rows=20),
            )

        self.assertEqual(len(seen_oof_markers), 1)
        expected_train_rows = int(round(len(df) * 0.75))
        self.assertEqual(len(seen_oof_markers[0]), expected_train_rows)
        self.assertEqual(seen_threshold_len[0], expected_train_rows)
        self.assertEqual(rep.splits["train_rows"], expected_train_rows)
        self.assertEqual(rep.splits["holdout_rows"], len(df) - expected_train_rows)

    def test_leakage_in_preprocessing_negative_control(self) -> None:
        """Pure-noise features + global SelectKBest shows inflated CV score while Caliper stays honest."""
        rng = np.random.default_rng(123)
        n_rows, n_feats = 100, 600
        X_noise = rng.normal(size=(n_rows, n_feats))
        y_noise = rng.integers(0, 2, size=n_rows)

        # Deliberately leaky preprocessing outside CV folds
        X_leaked = SelectKBest(f_classif, k=15).fit_transform(X_noise, y_noise)
        leaked_cv_acc = float(
            cross_val_score(
                LogisticRegression(max_iter=500, random_state=42),
                X_leaked,
                y_noise,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring="accuracy",
            ).mean()
        )

        df_noise = pd.DataFrame(X_noise, columns=[f"n{i}" for i in range(n_feats)])
        df_noise["target"] = y_noise
        honest_report = evaluate(
            df_noise,
            target_col="target",
            strategy="stratified",
            model=Pipeline(
                [("sel", SelectKBest(f_classif, k=15)), ("clf", LogisticRegression(max_iter=500, random_state=42))]
            ),
            policy=EvaluationPolicy(min_calibration_positives=15, min_slice_rows=15),
            seed=42,
        )
        honest_acc = float(honest_report.metrics["accuracy"])
        self.assertGreater(leaked_cv_acc, 0.72)
        self.assertLess(honest_acc, 0.65)
        self.assertGreater(leaked_cv_acc - honest_acc, 0.15)

    def test_worst_slice_evaluation_catches_failing_cohort_and_ignores_noisy_ci_overlap(self) -> None:
        df = _make_classification_frame(400, seed=21, add_bad_slice=True)
        pol = EvaluationPolicy(
            max_worst_slice_gap=0.10,
            min_slice_rows=40,
            min_slice_fraction=0.05,
            max_slices=10,
            min_calibration_positives=20,
            slice_cols=("cohort",),
        )
        rep = evaluate(df, target_col="target", model="random_forest", policy=pol, seed=21)
        slice_chk = next(c for c in rep.results if c.check_id == "worst_slice")
        self.assertEqual(slice_chk.status, CheckStatus.FAIL)
        self.assertLessEqual(rep.slices["slices_evaluated"], 10)
        worst = rep.slices["worst_slice"]
        self.assertGreater(worst["ci_low"], 0.0)
        self.assertGreater(worst["gap"], 0.10)

        # Direct unit check: CI includes 0 -> PASS even if point gap exceeds max_worst_slice_gap
        X_toy = pd.DataFrame({"grp": ["A"] * 60 + ["B"] * 60})
        y_true = np.ones(120, dtype=int)
        y_pred = np.ones(120, dtype=int)
        # Balanced small errors so CI across overall vs slice overlaps zero when variance is present
        y_pred[0:10] = 0
        y_pred[60:72] = 0
        # Gap in B accuracy = (1 - 11/120) vs (1 - 12/60) is small; force tight borderline policy
        chk, summary = evaluate_slices(
            X_toy,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=EvaluationPolicy(max_worst_slice_gap=0.01, min_slice_rows=20, slice_bootstrap_samples=80),
            seed=7,
        )
        # If ci_low <= 0.0, it must NOT fail
        if not summary["worst_slice"]["ci_excludes_zero"]:
            self.assertEqual(chk.status, CheckStatus.PASS)
        self.assertEqual(chk.evidence["bootstrap_samples"], 80)

        # Ensure evaluate_slices respects accuracy_score import usage / clean invariants
        self.assertAlmostEqual(summary["overall_score"], accuracy_score(y_true, y_pred), places=6)

    def test_regression_evaluation_and_residual_slices(self) -> None:
        rng = np.random.default_rng(55)
        n = 320
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        region = rng.choice(["east", "west"], size=n)
        noise = np.where(region == "west", rng.normal(0, 3.0, n), rng.normal(0, 0.2, n))
        y = 3.0 * x1 - 1.5 * x2 + noise
        df = pd.DataFrame({"x1": x1, "x2": x2, "region": region, "target": y})

        pol = EvaluationPolicy(
            metric="rmse",
            max_worst_slice_gap=0.20,
            min_slice_rows=20,
            min_slice_fraction=0.05,
            slice_cols=("region",),
        )
        rep = evaluate(df, target_col="target", model="ridge", problem_type="regression", policy=pol, seed=55)
        self.assertEqual(rep.problem_type, "Regression")
        self.assertIn("rmse", rep.metrics)
        self.assertIn("mae", rep.metrics)
        self.assertIn("r2", rep.metrics)
        cal_chk = next(c for c in rep.results if c.check_id == "calibration")
        self.assertEqual(cal_chk.status, CheckStatus.NOT_APPLICABLE)
        slice_chk = next(c for c in rep.results if c.check_id == "worst_slice")
        self.assertEqual(slice_chk.status, CheckStatus.FAIL)
        self.assertIn("west", slice_chk.message)

    def test_compare_splits_on_parkinsons_and_time_series(self) -> None:
        rep = compare_splits(
            PARKINSONS_CSV,
            target_col="status",
            group_col="subject_id",
            id_col="name",
            model="random_forest",
            n_repeats=10,
            seed=42,
        )
        self.assertEqual(rep.safe_strategy, "group")
        self.assertEqual(rep.metric, "roc_auc")
        self.assertIsNotNone(rep.optimism_gap_mean)
        self.assertGreater(float(rep.optimism_gap_mean), 0.05)
        self.assertIsNotNone(rep.ci_low)
        self.assertGreater(float(rep.ci_low), 0.0)
        self.assertIn("overstates", rep.summary.lower())

        # Time-series regime-shift dataset: random split leaks adjacent regimes across time
        rng = np.random.default_rng(88)
        n = 240
        t = pd.date_range("2025-01-01", periods=n, freq="h")
        x = np.linspace(0, 10, n) + rng.normal(0, 0.25, n)
        # Relationship flips sign in final future block
        y = np.where(np.arange(n) < 170, 2.0 * x + rng.normal(0, 0.3, n), -2.0 * x + 20.0 + rng.normal(0, 0.3, n))
        df_ts = pd.DataFrame({"ts": t, "x": x, "target": y})
        ts_rep = compare_splits(
            df_ts,
            target_col="target",
            time_col="ts",
            model="ridge",
            problem_type="regression",
            metric="r2",
            n_repeats=6,
            seed=42,
        )
        self.assertEqual(ts_rep.safe_strategy, "time")
        self.assertIsNotNone(ts_rep.optimism_gap_mean)
        self.assertGreater(float(ts_rep.optimism_gap_mean), 0.0)

    def test_cli_evaluate_and_compare_splits_determinism_and_error_codes(self) -> None:
        env = build_subprocess_env()
        with tempfile.TemporaryDirectory() as tmp:
            out_eval_1 = Path(tmp) / "eval1.json"
            out_eval_2 = Path(tmp) / "eval2.json"
            df = _make_classification_frame(240, seed=42)
            data_csv = Path(tmp) / "data.csv"
            df.to_csv(data_csv, index=False)

            pol_toml = Path(tmp) / "policy.toml"
            pol_toml.write_text(
                "[evaluation]\n"
                "min_calibration_positives = 20\n"
                "min_slice_rows = 20\n"
                "max_ece = 0.25\n"
                "max_worst_slice_gap = 0.40\n",
                encoding="utf-8",
            )

            args_eval = [
                sys.executable,
                "-m",
                "caliper",
                "evaluate",
                "--data",
                str(data_csv),
                "--target",
                "target",
                "--model",
                "logistic_regression",
                "--policy",
                str(pol_toml),
                "--seed",
                "42",
                "--no-timestamp",
                "--json",
            ]
            p1 = subprocess.run(
                [*args_eval, "-o", str(out_eval_1)], env=env, capture_output=True, text=True, check=False
            )
            p2 = subprocess.run(
                [*args_eval, "-o", str(out_eval_2)], env=env, capture_output=True, text=True, check=False
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            self.assertEqual(p2.returncode, 0)
            self.assertEqual(out_eval_1.read_text(encoding="utf-8"), out_eval_2.read_text(encoding="utf-8"))
            payload_eval = json.loads(p1.stdout)
            self.assertEqual(payload_eval["command"], "evaluate")
            self.assertEqual(payload_eval["schema_version"], "1.0")
            self.assertNotIn("generated_at", payload_eval)

            p_cmp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "caliper",
                    "compare-splits",
                    "--data",
                    str(PARKINSONS_CSV),
                    "--target",
                    "status",
                    "--group-col",
                    "subject_id",
                    "--id-col",
                    "name",
                    "--repeats",
                    "8",
                    "--seed",
                    "42",
                    "--no-timestamp",
                    "--json",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cmp.returncode, 0, msg=p_cmp.stderr + p_cmp.stdout)
            payload_cmp = json.loads(p_cmp.stdout)
            self.assertEqual(payload_cmp["command"], "compare-splits")
            self.assertTrue(payload_cmp["optimism_gap"]["excludes_zero"])

            p_bad = subprocess.run(
                [sys.executable, "-m", "caliper", "evaluate", "--data", str(data_csv), "--target", "missing_col"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_bad.returncode, 2)

            # Schema envelope validation if jsonschema is installed
            try:
                import jsonschema  # type: ignore[import-untyped]

                eval_schema = json.loads(
                    (PROJECT_ROOT / "src" / "caliper" / "schemas" / "evaluate-1.0.json").read_text(encoding="utf-8")
                )
                cmp_schema = json.loads(
                    (PROJECT_ROOT / "src" / "caliper" / "schemas" / "compare-splits-1.0.json").read_text(
                        encoding="utf-8"
                    )
                )
                jsonschema.validate(instance=payload_eval, schema=eval_schema)
                jsonschema.validate(instance=payload_cmp, schema=cmp_schema)
            except ImportError:
                pass

    def test_headless_evaluation_imports_without_streamlit_or_utils(self) -> None:
        env = build_subprocess_env()
        code = "\n".join(
            [
                "import sys",
                "for mod in ('streamlit', 'plotly', 'workbench', 'utils', 'pages'):",
                "    sys.modules[mod] = None",
                "import caliper",
                "from caliper.evaluation import evaluate, compare_splits",
                "from caliper.splitting.crossfit import collect_oof_predictions",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_compare_splits_time_mode_equal_pool_hac_ci_and_inconclusive_exit_code(self) -> None:
        rng = np.random.default_rng(101)
        n = 300
        t = pd.date_range("2025-01-01", periods=n, freq="h")
        x = rng.normal(size=n)
        # Stationary series (no concept drift) so naive random vs time split only tests horizon ordering.
        y = 2.0 * x + rng.normal(0.0, 0.5, size=n)
        df_stat = pd.DataFrame({"ts": t, "x": x, "target": y})

        rep = compare_splits(
            df_stat,
            target_col="target",
            time_col="ts",
            model="ridge",
            problem_type="regression",
            metric="r2",
            test_size=0.25,
            n_repeats=10,
            seed=42,
        )
        # Sample sizes must match between naive and safe splits on every repeat (no 2x sample-size confound)
        self.assertTrue(len(rep.repeats) >= 8)
        for item in rep.repeats:
            self.assertEqual(item["naive_train_rows"], item["safe_train_rows"])
            self.assertEqual(item["naive_test_rows"], item["safe_test_rows"])

        gap_meta = rep.to_dict(include_timestamp=False)["optimism_gap"]
        self.assertEqual(gap_meta["ci_method"], "overlap_hac_t")
        self.assertGreater(gap_meta["window_overlap_fraction"], 0.0)
        self.assertLess(gap_meta["effective_sample_size"], float(rep.n_repeats_completed))

        # Verify CI widens when consecutive sliding window gaps are positively autocorrelated vs naive Student-t
        gaps = np.array([item["gap"] for item in rep.repeats], dtype=float)
        from scipy.stats import t as student_t

        naive_margin = float(student_t.ppf(0.975, df=len(gaps) - 1) * (np.std(gaps, ddof=1) / np.sqrt(len(gaps))))
        actual_margin = float(rep.ci_high - rep.ci_low) / 2.0
        self.assertGreaterEqual(actual_margin, naive_margin - 1e-12)

        # Insufficient repeats (< 2) must fail closed as INCONCLUSIVE with exit_code=1
        df_single_cls_early = pd.DataFrame(
            {
                "ts": pd.date_range("2025-01-01", periods=40, freq="h"),
                "x": np.linspace(0.0, 1.0, 40),
                "target": [0] * 38 + [1, 1],
            }
        )
        inc_rep = compare_splits(
            df_single_cls_early,
            target_col="target",
            time_col="ts",
            model="logistic_regression",
            problem_type="classification",
            n_repeats=3,
            seed=42,
        )
        self.assertEqual(inc_rep.decision, "INCONCLUSIVE")
        self.assertFalse(inc_rep.passed)
        self.assertEqual(inc_rep.exit_code, 1)

    def test_evaluate_slices_configurable_classification_metrics_and_group_bootstrap(self) -> None:
        # Construct severe class imbalance where accuracy looks fine in both cohorts (0.90)
        # while recall collapses to 0.0 in cohort="south".
        n_north = 100
        n_south = 100
        y_true = np.array(([0] * 90 + [1] * 10) * 2, dtype=int)
        y_pred = np.concatenate(
            [
                np.array([0] * 90 + [1] * 10, dtype=int),  # north: 1.0 recall, 1.0 accuracy
                np.array([0] * 90 + [0] * 10, dtype=int),  # south: 0.0 recall, 0.90 accuracy
            ]
        )
        X = pd.DataFrame({"cohort": ["north"] * n_north + ["south"] * n_south})

        acc_chk, _ = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=EvaluationPolicy(max_worst_slice_gap=0.15, min_slice_rows=20, slice_cols=("cohort",)),
            positive_class=1,
            seed=42,
        )
        self.assertEqual(acc_chk.status, CheckStatus.PASS)

        rec_chk, rec_summary = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=EvaluationPolicy(
                max_worst_slice_gap=0.15,
                min_slice_rows=20,
                slice_cols=("cohort",),
                slice_metric="recall",
            ),
            positive_class=1,
            seed=42,
        )
        self.assertEqual(rec_summary["metric"], "recall")
        self.assertEqual(rec_chk.status, CheckStatus.FAIL)
        self.assertEqual(rec_summary["worst_slice"]["slice"], "cohort == 'south'")
        self.assertAlmostEqual(rec_summary["worst_slice"]["slice_score"], 0.0, places=6)

        # Group-clustered bootstrap in evaluate(..., strategy="group", group_col=...)
        df_grp = _make_classification_frame(240, seed=31, add_bad_slice=True)
        df_grp["subj"] = [f"s{i // 4}" for i in range(len(df_grp))]
        rep_grp = evaluate(
            df_grp,
            target_col="target",
            strategy="group",
            group_col="subj",
            slice_cols=("cohort",),
            model="logistic_regression",
            policy=EvaluationPolicy(
                min_calibration_positives=10,
                min_slice_rows=15,
                slice_metric="balanced_accuracy",
            ),
            seed=31,
        )
        self.assertEqual(rep_grp.slices["metric"], "balanced_accuracy")
        self.assertEqual(rep_grp.slices["bootstrap_unit"], "group")

    def test_calibration_quantile_binning_and_sparsity_reporting(self) -> None:
        rng = np.random.default_rng(77)
        n = 400
        probs = rng.beta(1.5, 18.0, size=n)  # Skewed low probabilities in [0, 0.25]
        y_bin = (rng.random(n) < probs).astype(int)

        unif = compute_calibration_metrics(y_bin, probs, positive_class=1, n_bins=10, binning="uniform")
        quant = compute_calibration_metrics(y_bin, probs, positive_class=1, n_bins=10, binning="quantile")

        self.assertEqual(unif["binning"], "uniform")
        self.assertIn("adaptive_ece", unif)
        self.assertIn("sparse_bins", unif)
        self.assertEqual(quant["binning"], "quantile")
        self.assertGreaterEqual(quant["non_empty_bins"], unif["non_empty_bins"])
        self.assertEqual(EvaluationPolicy(calibration_binning="quantile").calibration_binning, "quantile")

        # Test remaining slice metrics (precision, f1, f1_macro) and multiclass balanced_accuracy cleanly
        X_sl = pd.DataFrame({"grp": ["a"] * 30 + ["b"] * 30})
        y_t = np.array(([0] * 20 + [1] * 10) * 2, dtype=int)
        y_p = np.array([0] * 20 + [1] * 10 + [0] * 25 + [1] * 5, dtype=int)
        for sm in ("precision", "f1", "f1_macro", "balanced_accuracy"):
            chk_sm, sum_sm = evaluate_slices(
                X_sl,
                y_t,
                y_p,
                problem_type="Classification",
                policy=EvaluationPolicy(min_slice_rows=10, slice_cols=("grp",), slice_metric=sm),
                positive_class=1,
                seed=11,
            )
            self.assertEqual(sum_sm["metric"], sm)
            self.assertIn("worst_slice", sum_sm)
            self.assertIsNotNone(chk_sm.metric)

    def test_simultaneous_slice_inference_and_support_guards(self) -> None:
        from caliper.evaluation.optimism import _paired_ci

        rng = np.random.default_rng(2026)
        n = 300
        X = pd.DataFrame(
            {
                "c1": rng.choice(["a", "b", "c"], size=n),
                "c2": rng.choice(["x", "y"], size=n),
                "n1": rng.normal(size=n),
            }
        )
        # 5% imbalance null with recall slice metric: tiny-positive slices skipped, K>1 FWER adjusted
        y_true = (rng.uniform(size=n) < 0.05).astype(int)
        y_pred = y_true.copy()
        chk_k1, sum_k1 = evaluate_slices(
            X[["c2"]],
            y_true,
            y_pred,
            problem_type="Classification",
            policy=EvaluationPolicy(min_slice_rows=40, max_slices=1, slice_cols=("c2",)),
            positive_class=1,
            seed=11,
        )
        self.assertFalse(sum_k1["fwer_adjusted"])
        self.assertEqual(chk_k1.evidence["fwer_adjusted"], False)

        _, sum_k = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            policy=EvaluationPolicy(min_slice_rows=40, max_slices=10, slice_metric="recall"),
            positive_class=1,
            seed=11,
        )
        self.assertIn("skipped_insufficient_support", sum_k)
        self.assertGreater(sum_k["skipped_insufficient_support"], 0)

        # Simultaneous max-T widening when K > 1 slices are evaluated
        y_bal = rng.integers(0, 2, size=n)
        p_bal = np.where(rng.uniform(size=n) < 0.80, y_bal, 1 - y_bal)
        chk_bal, sum_bal = evaluate_slices(
            X,
            y_bal,
            p_bal,
            problem_type="Classification",
            policy=EvaluationPolicy(min_slice_rows=40, max_slices=10),
            seed=11,
        )
        self.assertTrue(sum_bal["fwer_adjusted"])
        self.assertGreaterEqual(float(chk_bal.evidence["simultaneous_critical_z"]), 1.95)
        worst = sum_bal["worst_slice"]
        self.assertLessEqual(float(worst["ci_low"]), float(worst["marginal_ci_low"]) + 1e-6)
        self.assertGreaterEqual(float(worst["ci_high"]), float(worst["marginal_ci_high"]) - 1e-6)

        # Overlapping window HAC reduces effective sample size strictly below nominal repeats
        vals = np.array([0.02, -0.01, 0.03, 0.00, 0.01, -0.02, 0.02, 0.01], dtype=float)
        lo_iid, hi_iid, m_iid, neff_iid = _paired_ci(vals, window_overlap_fraction=0.0)
        lo_hac, hi_hac, m_hac, neff_hac = _paired_ci(vals, window_overlap_fraction=0.80)
        self.assertEqual(m_iid, "student_t")
        self.assertEqual(m_hac, "overlap_hac_t")
        self.assertEqual(neff_iid, 8.0)
        self.assertLess(neff_hac, 4.0)
        self.assertGreater(hi_hac - lo_hac, hi_iid - lo_iid)

    def test_calibration_debiased_metrics_and_small_holdout_inconclusive(self) -> None:
        from caliper.evaluation.calibration import evaluate_calibration_gate

        rng = np.random.default_rng(314)
        n = 100
        eta = rng.normal(size=n)
        probs = 1.0 / (1.0 + np.exp(-eta))
        y = (rng.uniform(size=n) < probs).astype(int)
        cal = compute_calibration_metrics(y, probs, positive_class=1, n_bins=10, binning="uniform")
        self.assertIn("debiased_rms_ce", cal)
        self.assertIn("expected_null_ece_noise", cal)
        self.assertFalse(cal["finite_sample_reliable"])

        proba_2d = np.column_stack([1.0 - probs, probs])
        chk, summ = evaluate_calibration_gate(
            problem_type="Classification",
            classes=[0, 1],
            has_predict_proba=True,
            policy=EvaluationPolicy(max_ece=0.08, calibration_bins=10, min_calibration_positives=5),
            positive_class=1,
            y_oof_true=y,
            calibrated_oof_proba=proba_2d,
            y_test_true=y,
            calibrated_test_proba=proba_2d,
            calibration_applied=True,
            calibration_skipped_reason=None,
            min_fold_train_positives=int(y.sum()),
        )
        self.assertEqual(chk.status, CheckStatus.SKIPPED)
        self.assertFalse(chk.sufficient_evidence)
        self.assertEqual(summ["status"], "SKIPPED")

    def test_calibration_gate_distinguishes_n200_null_noise_from_miscalibration(self) -> None:
        from caliper.evaluation.calibration import evaluate_calibration_gate

        rng = np.random.default_rng(7)
        # Find a calibrated N=200 seed whose raw ECE > 0.08 due to finite-sample noise
        found_noisy_null = False
        for seed in range(100):
            r = np.random.default_rng(seed)
            eta = r.normal(size=200)
            p = 1.0 / (1.0 + np.exp(-eta))
            y = (r.uniform(size=200) < p).astype(int)
            m = compute_calibration_metrics(y, p, positive_class=1, n_bins=10, binning="uniform")
            if m["ece"] > 0.08 and m["calibration_null_pvalue"] >= 0.05:
                proba_2d = np.column_stack([1.0 - p, p])
                chk, summ = evaluate_calibration_gate(
                    problem_type="Classification",
                    classes=[0, 1],
                    has_predict_proba=True,
                    policy=EvaluationPolicy(max_ece=0.08, calibration_bins=10, min_calibration_positives=5),
                    positive_class=1,
                    y_oof_true=y,
                    calibrated_oof_proba=proba_2d,
                    y_test_true=y,
                    calibrated_test_proba=proba_2d,
                    calibration_applied=True,
                    calibration_skipped_reason=None,
                    min_fold_train_positives=int(y.sum()),
                )
                self.assertEqual(chk.status, CheckStatus.SKIPPED)
                self.assertFalse(chk.sufficient_evidence)
                self.assertIn("indistinguishable from calibrated finite-sample noise", chk.message)
                found_noisy_null = True
                break
        self.assertTrue(found_noisy_null)

        # Miscalibrated N=200 (temp=2.5 overconfident) must FAIL with sufficient_evidence=True
        eta_bad = rng.normal(size=200)
        p_true = 1.0 / (1.0 + np.exp(-eta_bad))
        p_overconf = 1.0 / (1.0 + np.exp(-2.5 * eta_bad))
        y_bad = (rng.uniform(size=200) < p_true).astype(int)
        proba_bad = np.column_stack([1.0 - p_overconf, p_overconf])
        chk_bad, summ_bad = evaluate_calibration_gate(
            problem_type="Classification",
            classes=[0, 1],
            has_predict_proba=True,
            policy=EvaluationPolicy(max_ece=0.08, calibration_bins=10, min_calibration_positives=5),
            positive_class=1,
            y_oof_true=y_bad,
            calibrated_oof_proba=proba_bad,
            y_test_true=y_bad,
            calibrated_test_proba=proba_bad,
            calibration_applied=True,
            calibration_skipped_reason=None,
            min_fold_train_positives=int(y_bad.sum()),
        )
        self.assertEqual(chk_bad.status, CheckStatus.FAIL)
        self.assertTrue(chk_bad.sufficient_evidence)
        self.assertLess(summ_bad["holdout"]["calibration_null_pvalue"], 0.05)
        self.assertGreaterEqual(summ_bad["holdout"]["ece_ci_high"], summ_bad["holdout"]["ece_ci_low"])

    def test_evaluate_slices_exposes_cluster_diagnostics_and_skips_heavy_imbalance(self) -> None:
        from caliper.evaluation.slices import evaluate_slices

        rng = np.random.default_rng(99)
        n = 240
        X = pd.DataFrame({"seg": rng.choice(["A", "B", "C"], size=n)})
        y_true = rng.integers(0, 2, size=n)
        y_pred = y_true.copy()

        # Balanced 8 clusters -> G_eff == 8.0, proceeds cleanly
        grp_bal = np.repeat(np.arange(8), n // 8)
        chk_bal, summ_bal = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            positive_class=1,
            policy=EvaluationPolicy(min_slice_rows=20, slice_bootstrap_samples=80),
            groups=grp_bal,
            seed=42,
        )
        self.assertIn("cluster_diagnostics", summ_bal)
        self.assertEqual(summ_bal["cluster_diagnostics"]["n_holdout_groups"], 8)
        self.assertAlmostEqual(summ_bal["cluster_diagnostics"]["effective_clusters"], 8.0, places=3)
        self.assertFalse(summ_bal["cluster_diagnostics"]["inference_downgraded_or_skipped"])
        self.assertEqual(chk_bal.status, CheckStatus.PASS)

        # Heavily imbalanced 6 clusters (200 rows in cluster 0, 8 rows in each of 5 others -> G_eff < 4)
        grp_imb = np.array([0] * 200 + [1] * 8 + [2] * 8 + [3] * 8 + [4] * 8 + [5] * 8)
        chk_imb, summ_imb = evaluate_slices(
            X,
            y_true,
            y_pred,
            problem_type="Classification",
            positive_class=1,
            policy=EvaluationPolicy(min_slice_rows=20, slice_bootstrap_samples=80),
            groups=grp_imb,
            seed=42,
        )
        self.assertEqual(chk_imb.status, CheckStatus.SKIPPED)
        self.assertFalse(chk_imb.sufficient_evidence)
        self.assertTrue(summ_imb["cluster_diagnostics"]["inference_downgraded_or_skipped"])
        self.assertLess(summ_imb["cluster_diagnostics"]["effective_clusters"], 4.0)

    def test_compare_splits_small_temporal_dataset_deduplicates_windows(self) -> None:
        from caliper.evaluation import compare_splits

        rng = np.random.default_rng(11)
        n = 18
        df = pd.DataFrame(
            {
                "ts": pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC"),
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
                "y": rng.normal(loc=1.0, scale=0.5, size=n),
            }
        )
        rep = compare_splits(
            df,
            target_col="y",
            time_col="ts",
            strategy="time",
            model="ridge",
            test_size=0.25,
            n_repeats=10,
            seed=42,
            include_timestamp=False,
        )
        windows = [(r["safe_train_rows"], r["safe_test_rows"]) for r in rep.repeats]
        self.assertEqual(len(windows), len(set(windows)), f"Duplicate rolling windows emitted: {windows}")

    def test_evaluate_calibration_gate_threads_seed(self) -> None:
        from unittest.mock import patch

        from caliper.evaluation.calibration import evaluate_calibration_gate

        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=80)
        probs = np.column_stack([rng.uniform(0.1, 0.9, size=80)])
        proba = np.column_stack([1.0 - probs[:, 0], probs[:, 0]])
        with patch(
            "caliper.evaluation.calibration.compute_calibration_metrics",
            wraps=__import__(
                "caliper.evaluation.calibration", fromlist=["compute_calibration_metrics"]
            ).compute_calibration_metrics,
        ) as spy:
            evaluate_calibration_gate(
                problem_type="Classification",
                classes=[0, 1],
                has_predict_proba=True,
                policy=EvaluationPolicy(min_calibration_positives=5, calibration_bins=5),
                positive_class=1,
                y_oof_true=y,
                calibrated_oof_proba=proba,
                y_test_true=y,
                calibrated_test_proba=proba,
                calibration_applied=True,
                calibration_skipped_reason=None,
                min_fold_train_positives=int(y.sum()),
                seed=123,
            )
        self.assertEqual(spy.call_count, 2)
        for call in spy.call_args_list:
            self.assertEqual(call.kwargs.get("seed"), 123)

    def test_temporal_sorting_parses_non_zero_padded_and_mixed_tz_strings(self) -> None:
        from caliper.splitting.strategies import time_holdout_split

        # Lexical order would put "2025-1-10" before "2025-1-2"; temporal parsing must sort chronologically.
        dates = [f"2025-1-{day}" for day in range(1, 25)]
        df = pd.DataFrame(
            {
                "ts": dates,
                "x1": np.arange(24, dtype=float),
                "target": ([0, 1] * 12),
            }
        ).sample(frac=1.0, random_state=7)

        tr, te = time_holdout_split(df, time_col="ts", test_size=0.25)
        self.assertLess(
            pd.to_datetime(tr["ts"], format="mixed", utc=True).max(),
            pd.to_datetime(te["ts"], format="mixed", utc=True).min(),
        )

        # Mixed timezone strings in evaluate(strategy="time") and compare_splits(strategy="time")
        mixed_tz = [
            f"2025-01-{day:02d}T12:00:00+02:00" if day % 2 == 0 else f"2025-01-{day:02d}T10:00:00Z"
            for day in range(1, 31)
        ]
        df_tz = pd.DataFrame(
            {
                "ts": mixed_tz,
                "x1": np.linspace(0.0, 1.0, 30),
                "x2": np.linspace(1.0, 0.0, 30),
                "y": np.linspace(0.0, 10.0, 30),
            }
        ).sample(frac=1.0, random_state=11)

        rep = evaluate(df_tz, target_col="y", strategy="time", time_col="ts", model="ridge", test_size=0.2)
        self.assertEqual(rep.strategy, "time")

        cmp_rep = compare_splits(
            df_tz,
            target_col="y",
            strategy="time",
            time_col="ts",
            model="ridge",
            n_repeats=3,
            include_timestamp=False,
        )
        self.assertEqual(cmp_rep.safe_strategy, "time")

    def test_encoded_cell_budget_blocks_high_cardinality_dense_ohe(self) -> None:
        df = pd.DataFrame(
            {
                "high_card": [f"cat_{i}" for i in range(60)],
                "x": np.linspace(0.0, 1.0, 60),
                "y": [0, 1] * 30,
            }
        )
        with mock.patch("caliper.evaluation.estimators.ML_MAX_TRAIN_CELLS", 500):
            with self.assertRaisesRegex(ValueError, "cell safety limit"):
                evaluate(df, target_col="y", strategy="stratified", model="logistic_regression")
            with self.assertRaisesRegex(ValueError, "cell safety limit"):
                compare_splits(
                    df.assign(grp=[f"g_{i // 2}" for i in range(60)]),
                    target_col="y",
                    strategy="group",
                    group_col="grp",
                    n_repeats=2,
                )

    def test_callable_estimator_factory_does_not_mask_internal_typeerror(self) -> None:
        from caliper.evaluation.estimators import build_estimator_factory

        calls = 0

        def broken_factory(seed: int) -> LogisticRegression:
            nonlocal calls
            calls += 1
            raise TypeError(f"internal factory bug for seed={seed}")

        with self.assertRaisesRegex(TypeError, "internal factory bug"):
            build_estimator_factory(
                broken_factory,
                problem_type="Classification",
                numeric_features=["x"],
                categorical_features=[],
                seed=42,
            )
        self.assertEqual(calls, 1)

    def test_calibration_metrics_rejects_non_finite_and_out_of_range_before_clipping(self) -> None:
        y = np.array([0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_calibration_metrics(y, np.array([0.2, np.inf, 0.4, 0.8]), positive_class=1)
        with self.assertRaisesRegex(ValueError, r"\[0\.0, 1\.0\]"):
            compute_calibration_metrics(y, np.array([-0.2, 0.5, 0.4, 1.2]), positive_class=1)
        with self.assertRaisesRegex(ValueError, "n_bins"):
            compute_calibration_metrics(y, np.array([0.2, 0.5, 0.4, 0.8]), positive_class=1, n_bins=0)
        with self.assertRaisesRegex(ValueError, "Expected 4 probability rows"):
            compute_calibration_metrics(y, np.array([0.2, 0.5]), positive_class=1)
