"""Intermediate/Advanced Example: Reference Drift Profiles and Signed Ed25519 Release Bundles.

Demonstrates offline drift profiling (`DriftProfile`), promoting critical feature shifts,
packaging a signed release bundle outside the key directory, verifying fail-closed
tamper rejection (BundleVerificationError / exit 4), and loading via `caliper.load_model`.

Requirements:
    Requires the security optional extra (`pip install ".[security]"`). Runs completely
    offline inside a temporary workspace with deterministic synthetic data.

Expected behavior:
    1. Default drift comparison emits `WARN` with `exit_code == 0` when unlabelled.
    2. Setting `critical_features=("credit_score",)` promotes the drift alert to `FAIL` (`exit_code == 1`).
    3. Packaging with an external Ed25519 key yields `APPROVED` (`exit_code == 0`) from `release_check`.
    4. Corrupting 1 byte of `model.joblib` aborts `load_model()` with `BundleVerificationError`.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import caliper


def build_credit_batches(n_rows: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def _sample(shift_score: float, channel_probs: tuple[float, float, float]) -> pd.DataFrame:
        credit = rng.normal(680.0 + shift_score, 40.0, size=n_rows)
        income = np.exp(10.8 + rng.normal(0.0, 0.35, size=n_rows))
        channel = rng.choice(["web", "branch", "partner"], size=n_rows, p=channel_probs)
        logit = 0.04 * (credit - 680.0) + 1.2 * (np.log(income) - 10.8)
        target = (rng.uniform(0.0, 1.0, size=n_rows) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
        return pd.DataFrame(
            {
                "account_id": [f"acct_{i:04d}" for i in range(n_rows)],
                "credit_score": np.round(credit, 2),
                "annual_income": np.round(income, 2),
                "channel": channel,
                "approved": target,
            }
        )

    ref_df = _sample(shift_score=0.0, channel_probs=(0.6, 0.3, 0.1))
    cur_df = _sample(shift_score=50.0, channel_probs=(0.35, 0.35, 0.30))  # +1.25 SD + channel shift
    return ref_df, cur_df


def main() -> int:
    ref_df, cur_df = build_credit_batches()
    train_df, test_df = caliper.group_holdout_split(ref_df, group_col="account_id", test_size=0.25, seed=42)

    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: F401
    except ImportError:
        print(
            "This example requires cryptography (`pip install \".[security]\"`).",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        profile_path = work / "reference_profile.json"

        # 1. Save reusable statistical profile (zero raw rows stored)
        profile = caliper.build_reference_profile(
            train_df.drop(columns=["account_id", "approved"]),
            include_timestamp=False,
        )
        caliper.save_reference_profile(profile, profile_path, include_timestamp=False)

        warn_drift = caliper.run_drift(
            profile=profile_path,
            current=cur_df,
            id_col="account_id",
            target_col="approved",
            include_timestamp=False,
        )
        print(f"1) Default drift verdict: {warn_drift.decision} (exit_code={warn_drift.exit_code})")

        strict_drift = caliper.run_drift(
            profile=profile_path,
            current=cur_df,
            id_col="account_id",
            target_col="approved",
            policy=caliper.DriftPolicy(critical_features=("credit_score",)),
            include_timestamp=False,
        )
        print(f"2) Critical-feature drift verdict: {strict_drift.decision} (exit_code={strict_drift.exit_code})")
        if strict_drift.exit_code != 1:
            raise RuntimeError("Expected critical feature shift to fail gate with exit_code=1.")

        # 2. Generate evidence + fit simple pipeline + package signed bundle cleanly
        audit_report = caliper.audit(
            train_df,
            test_df,
            group_col="account_id",
            target_col="approved",
            id_col="account_id",
            include_timestamp=False,
        )
        eval_report = caliper.evaluate(
            ref_df,
            target_col="approved",
            strategy="group",
            group_col="account_id",
            id_col="account_id",
            model="logistic_regression",
            policy=caliper.EvaluationPolicy(
                metric="roc_auc",
                calibration_bins=5,
                max_ece=0.12,
                min_calibration_positives=15,
                min_slice_rows=25,
                slice_metric="balanced_accuracy",
                max_worst_slice_gap=0.25,
            ),
            include_timestamp=False,
        )

        audit_json = work / "audit.json"
        eval_json = work / "evaluation.json"
        drift_json = work / "drift.json"
        model_path = work / "model.joblib"
        key_path = work / "keys" / "release.pem"
        keyring_path = work / "trusted-keys.json"
        bundle_dir = work / "release_bundle"

        audit_json.write_text(json.dumps(audit_report.to_dict(include_timestamp=False)), encoding="utf-8")
        eval_json.write_text(json.dumps(eval_report.to_dict(include_timestamp=False)), encoding="utf-8")
        drift_json.write_text(json.dumps(warn_drift.to_dict(include_timestamp=False)), encoding="utf-8")

        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=42))])
        pipe.fit(train_df[["credit_score", "annual_income"]], train_df["approved"])
        joblib.dump(pipe, model_path)

        caliper.generate_ed25519_keypair("demo-key-1", key_path, keyring_path=keyring_path)
        caliper.package_bundle(
            bundle_dir,
            audit_path=audit_json,
            evaluation_path=eval_json,
            drift_path=drift_json,
            model=model_path,
            private_key_path=key_path,
            key_id="demo-key-1",
            include_timestamp=False,
        )

        # 3. Verify & enforce [release] policy
        release_report = caliper.release_check(
            bundle_dir,
            policy=caliper.ReleasePolicy(
                required_checks=("group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"),
                require_signature=True,
            ),
            keyring=keyring_path,
            include_timestamp=False,
        )
        print(f"3) Release decision: {release_report.decision} (exit_code={release_report.exit_code})")
        if not release_report.passed:
            raise RuntimeError(f"Expected bundle release approval: {release_report.reasons}")

        loaded_model = caliper.load_model(bundle_dir, keyring=keyring_path)
        preds = loaded_model.predict(test_df[["credit_score", "annual_income"]].head(3))
        print(f"4) Verified single-read model loaded cleanly; sample predictions={preds.tolist()}")

        # 4. Demonstrate fail-closed tamper rejection
        tampered_artifact = bundle_dir / "model.joblib"
        raw = bytearray(tampered_artifact.read_bytes())
        raw[-1] ^= 0xFF
        tampered_artifact.write_bytes(bytes(raw))

        try:
            caliper.load_model(bundle_dir, keyring=keyring_path)
        except caliper.BundleVerificationError as exc:
            print(f"5) Tampered bundle aborted fail-closed as expected: {exc}")
        else:
            raise RuntimeError("Tampered bundle must fail verification before loading!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
