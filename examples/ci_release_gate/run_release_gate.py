#!/usr/bin/env python3
"""End-to-end Caliper CI release-gate workflow on a subject-grouped split.

Runs:
  1) GroupShuffleSplit train/test split + leak-free Pipeline training
  2) caliper audit
  3) caliper evaluate
  4) caliper drift (WARN by default)
  5) caliper keygen + caliper package
  6) caliper release check -> APPROVED / REJECTED / INCONCLUSIVE
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "examples" / "data" / "parkinsons.csv"
DEFAULT_POLICY = Path(__file__).resolve().parent / "caliper.toml"


def _run_step(cmd: list[str], *, check_zero: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check_zero and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def run_ci_release_gate(work_dir: Path, *, policy_path: Path = DEFAULT_POLICY) -> dict[str, object]:
    """Execute the full Caliper release-gate pipeline inside ``work_dir``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DEFAULT_DATA)
    feature_cols = [c for c in df.columns if c not in {"name", "subject_id", "status"}]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(gss.split(df, df["status"], df["subject_id"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    train_csv = work_dir / "train.csv"
    test_csv = work_dir / "test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    pipe.fit(train_df[feature_cols], train_df["status"])
    model_path = work_dir / "model.joblib"
    joblib.dump(pipe, model_path)

    py = sys.executable
    audit_json = work_dir / "audit.json"
    eval_json = work_dir / "evaluation.json"
    drift_json = work_dir / "drift.json"
    key_pem = work_dir / "keys" / "ci-signing.pem"
    keyring_json = work_dir / "trusted-keys.json"
    bundle_dir = work_dir / "release_bundle"
    decision_json = work_dir / "release_decision.json"

    _run_step(
        [
            py, "-m", "caliper", "audit",
            "--train", str(train_csv),
            "--test", str(test_csv),
            "--group-col", "subject_id",
            "--target-col", "status",
            "--id-col", "name",
            "--policy", str(policy_path),
            "--json", "-o", str(audit_json),
        ]
    )
    _run_step(
        [
            py, "-m", "caliper", "evaluate",
            "--data", str(DEFAULT_DATA),
            "--target", "status",
            "--strategy", "group",
            "--group-col", "subject_id",
            "--id-col", "name",
            "--model", "random_forest",
            "--policy", str(policy_path),
            "--json", "-o", str(eval_json),
        ]
    )
    # Drift warns cleanly without failing the release under fail_on_drift = false
    drift_proc = _run_step(
        [
            py, "-m", "caliper", "drift",
            "--reference", str(train_csv),
            "--current", str(test_csv),
            "--target-col", "status",
            "--id-col", "name",
            "--policy", str(policy_path),
            "--json", "-o", str(drift_json),
        ],
        check_zero=False,
    )
    if drift_proc.returncode != 0:
        raise RuntimeError(f"Unexpected drift gate exit {drift_proc.returncode}: {drift_proc.stderr}")

    _run_step(
        [
            py, "-m", "caliper", "keygen",
            "--key-id", "ci-release-2026",
            "--private-key", str(key_pem),
            "--keyring", str(keyring_json),
        ]
    )
    _run_step(
        [
            py, "-m", "caliper", "package",
            "--audit", str(audit_json),
            "--evaluation", str(eval_json),
            "--drift", str(drift_json),
            "--model", str(model_path),
            "--policy", str(policy_path),
            "--key", str(key_pem),
            "--key-id", "ci-release-2026",
            "--output-dir", str(bundle_dir),
        ]
    )
    rel_proc = _run_step(
        [
            py, "-m", "caliper", "release", "check", str(bundle_dir),
            "--policy", str(policy_path),
            "--keyring", str(keyring_json),
            "-o", str(decision_json),
            "--json",
        ],
        check_zero=False,
    )
    decision_payload = json.loads(decision_json.read_text(encoding="utf-8"))
    print(f"Release decision: {decision_payload['decision']} (exit_code={rel_proc.returncode})")
    for reason in decision_payload.get("reasons", []):
        print(f"  - {reason}")
    return decision_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end Caliper CI release gate example.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Output directory for CI artifacts.")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        decision = run_ci_release_gate(args.work_dir)
        return int(decision["exit_code"])

    with tempfile.TemporaryDirectory() as tmp:
        decision = run_ci_release_gate(Path(tmp))
        return int(decision["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
