#!/usr/bin/env python3
"""End-to-end Caliper CI release-gate workflow on a subject-grouped split.

Runs:
  1) GroupShuffleSplit train/test split + leak-free Pipeline training
  2) caliper audit
  3) caliper evaluate
  4) caliper drift (WARN by default)
  5) caliper package (using an external private key / env secret, never stored in work_dir)
  6) caliper release check against a pinned public keyring -> APPROVED / REJECTED / INCONCLUSIVE
"""

from __future__ import annotations

import argparse
import json
import os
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


def _resolve_trust_inputs(
    *,
    work_dir: Path,
    private_key_path: Path | None,
    keyring_path: Path | None,
    key_id: str,
    ephemeral_dir: Path | None,
) -> tuple[Path | None, Path, str]:
    """Resolve signing key (external path or env secret) and pinned public keyring outside work_dir."""
    work_resolved = work_dir.resolve()
    has_env_key = bool(os.environ.get("CALIPER_SIGNING_PRIVATE_KEY") or os.environ.get("CALIPER_SIGNING_PRIVATE_KEY_PATH"))

    if keyring_path is not None:
        if not keyring_path.is_file():
            raise FileNotFoundError(f"Pinned public keyring not found: {keyring_path}")
        if private_key_path is not None:
            resolved_key = private_key_path.resolve()
            if resolved_key.is_relative_to(work_resolved):
                raise ValueError("Signing private key must reside outside the artifact work_dir.")
            return resolved_key, keyring_path, key_id
        if has_env_key:
            return None, keyring_path, key_id
        raise ValueError(
            "When --keyring is provided, supply --private-key or set "
            "CALIPER_SIGNING_PRIVATE_KEY / CALIPER_SIGNING_PRIVATE_KEY_PATH."
        )

    if ephemeral_dir is None:
        raise ValueError("Internal error: ephemeral_dir required when --keyring is omitted.")

    # Local self-contained demo only: create disposable keypair & keyring strictly OUTSIDE work_dir.
    ext_key = ephemeral_dir / "ephemeral-demo.pem"
    ext_kr = ephemeral_dir / "ephemeral-trusted-keys.json"
    _run_step(
        [
            sys.executable,
            "-m",
            "caliper",
            "keygen",
            "--key-id",
            key_id,
            "--private-key",
            str(ext_key),
            "--keyring",
            str(ext_kr),
        ]
    )
    return ext_key, ext_kr, key_id


def run_ci_release_gate(
    work_dir: Path,
    *,
    policy_path: Path = DEFAULT_POLICY,
    private_key_path: Path | None = None,
    keyring_path: Path | None = None,
    key_id: str = "ci-release-2026",
) -> dict[str, object]:
    """Execute the full Caliper release-gate pipeline storing only public artifacts in ``work_dir``."""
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
    bundle_dir = work_dir / "release_bundle"
    decision_json = work_dir / "release_decision.json"

    _run_step(
        [
            py,
            "-m",
            "caliper",
            "audit",
            "--train",
            str(train_csv),
            "--test",
            str(test_csv),
            "--group-col",
            "subject_id",
            "--target-col",
            "status",
            "--id-col",
            "name",
            "--policy",
            str(policy_path),
            "--json",
            "-o",
            str(audit_json),
        ]
    )
    _run_step(
        [
            py,
            "-m",
            "caliper",
            "evaluate",
            "--data",
            str(DEFAULT_DATA),
            "--target",
            "status",
            "--strategy",
            "group",
            "--group-col",
            "subject_id",
            "--id-col",
            "name",
            "--model",
            "random_forest",
            "--policy",
            str(policy_path),
            "--json",
            "-o",
            str(eval_json),
        ]
    )
    drift_proc = _run_step(
        [
            py,
            "-m",
            "caliper",
            "drift",
            "--reference",
            str(train_csv),
            "--current",
            str(test_csv),
            "--target-col",
            "status",
            "--id-col",
            "name",
            "--policy",
            str(policy_path),
            "--json",
            "-o",
            str(drift_json),
        ],
        check_zero=False,
    )
    if drift_proc.returncode != 0:
        raise RuntimeError(f"Unexpected drift gate exit {drift_proc.returncode}: {drift_proc.stderr}")

    with tempfile.TemporaryDirectory(prefix="caliper_ci_keys_") as ext_tmp:
        resolved_key, resolved_kr, resolved_kid = _resolve_trust_inputs(
            work_dir=work_dir,
            private_key_path=private_key_path,
            keyring_path=keyring_path,
            key_id=key_id,
            ephemeral_dir=Path(ext_tmp),
        )
        pkg_cmd = [
            py,
            "-m",
            "caliper",
            "package",
            "--audit",
            str(audit_json),
            "--evaluation",
            str(eval_json),
            "--drift",
            str(drift_json),
            "--model",
            str(model_path),
            "--policy",
            str(policy_path),
            "--key-id",
            resolved_kid,
            "--output-dir",
            str(bundle_dir),
        ]
        if resolved_key is not None:
            pkg_cmd.extend(["--key", str(resolved_key)])
        _run_step(pkg_cmd)

        rel_proc = _run_step(
            [
                py,
                "-m",
                "caliper",
                "release",
                "check",
                str(bundle_dir),
                "--policy",
                str(policy_path),
                "--keyring",
                str(resolved_kr),
                "-o",
                str(decision_json),
                "--json",
            ],
            check_zero=False,
        )

    if list(work_dir.rglob("*.pem")):
        raise RuntimeError("Refusing to emit artifacts because private key files were found inside work_dir.")

    decision_payload = json.loads(decision_json.read_text(encoding="utf-8"))
    print(f"Release decision: {decision_payload['decision']} (exit_code={rel_proc.returncode})")
    for reason in decision_payload.get("reasons", []):
        print(f"  - {reason}")
    return decision_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end Caliper CI release gate example.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Output directory for CI release artifacts.")
    parser.add_argument(
        "--private-key",
        type=Path,
        default=None,
        help="External Ed25519 private key PEM (or set CALIPER_SIGNING_PRIVATE_KEY / CALIPER_SIGNING_PRIVATE_KEY_PATH).",
    )
    parser.add_argument(
        "--keyring",
        type=Path,
        default=None,
        help="Preconfigured pinned public keyring JSON path outside the release bundle.",
    )
    parser.add_argument("--key-id", default="ci-release-2026", help="Signing key_id matching the pinned keyring.")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        decision = run_ci_release_gate(
            args.work_dir,
            private_key_path=args.private_key,
            keyring_path=args.keyring,
            key_id=args.key_id,
        )
        return int(decision["exit_code"])

    with tempfile.TemporaryDirectory() as tmp:
        decision = run_ci_release_gate(
            Path(tmp),
            private_key_path=args.private_key,
            keyring_path=args.keyring,
            key_id=args.key_id,
        )
        return int(decision["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
