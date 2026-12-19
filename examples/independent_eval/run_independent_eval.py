"""Standalone External Evaluation Kit for Caliper.

Runs completely offline using ONLY the installed `caliper` public SDK (zero repo-root
imports) so ML engineers, data scientists, and platform teams can validate behavior on
the bundled patient cohort dataset or on their own CSV inside a clean virtual environment.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import caliper

DEFAULT_CSV = Path(__file__).resolve().parent / "data" / "patient_cohort_sample.csv"


def _pkg_version(dist_name: str) -> str:
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def collect_environment() -> dict[str, Any]:
    return {
        "caliper": caliper.__version__,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "numpy": _pkg_version("numpy"),
        "pandas": _pkg_version("pandas"),
        "scipy": _pkg_version("scipy"),
        "scikit_learn": _pkg_version("scikit-learn"),
        "cryptography": _pkg_version("cryptography"),
        "workbench_in_site_packages": importlib.util.find_spec("workbench") is not None,
    }


def run_evaluation_kit(
    csv_path: Path,
    *,
    target_col: str,
    group_col: str | None,
    time_col: str | None,
    id_col: str | None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    env = collect_environment()
    df = pd.read_csv(csv_path)

    results: dict[str, Any] = {
        "environment": env,
        "dataset": {
            "path": str(csv_path.name),
            "rows": len(df),
            "columns": len(df.columns),
            "target_col": target_col,
            "group_col": group_col,
            "time_col": time_col,
            "id_col": id_col,
        },
        "checks": {},
    }

    # 1. Naive row-level split (expected to FAIL group/temporal checks when present)
    tr_naive, te_naive = train_test_split(df, test_size=0.25, random_state=42)
    naive_audit = caliper.audit(
        tr_naive,
        te_naive,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        target_col=target_col,
        include_timestamp=False,
    )
    results["checks"]["naive_split_audit"] = {
        "decision": naive_audit.decision,
        "exit_code": naive_audit.exit_code,
        "failed_checks": [r.check_id for r in naive_audit.results if r.status == caliper.CheckStatus.FAIL],
    }

    # 2. Safe grouped (or chronological) holdout split
    if group_col:
        tr_safe, te_safe = caliper.group_holdout_split(df, group_col=group_col, test_size=0.25, seed=42)
    elif time_col:
        tr_safe, te_safe = caliper.time_holdout_split(df, time_col=time_col, test_size=0.25)
    else:
        tr_safe, te_safe = tr_naive, te_naive

    safe_audit = caliper.audit(
        tr_safe,
        te_safe,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        target_col=target_col,
        include_timestamp=False,
    )
    results["checks"]["safe_split_audit"] = {
        "decision": safe_audit.decision,
        "exit_code": safe_audit.exit_code,
        "failed_checks": [r.check_id for r in safe_audit.results if r.status == caliper.CheckStatus.FAIL],
    }

    # 3. Cross-fitted evaluation + calibration + bounded worst-slice gate
    t_eval = time.perf_counter()
    strategy = "group" if group_col else ("time" if time_col else "stratified")
    eval_report = caliper.evaluate(
        df,
        target_col=target_col,
        strategy=strategy,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        model="logistic_regression",
        policy=caliper.EvaluationPolicy(
            metric="roc_auc",
            calibration_bins=5,
            min_calibration_positives=10,
            min_slice_rows=20,
            max_worst_slice_gap=0.25,
        ),
        include_timestamp=False,
    )
    results["checks"]["evaluation"] = {
        "decision": eval_report.decision,
        "exit_code": eval_report.exit_code,
        "elapsed_s": round(time.perf_counter() - t_eval, 3),
        "statuses": {r.check_id: r.status.value for r in eval_report.results},
    }

    # 4. Optimism gap comparison when group or time column exists
    if group_col or time_col:
        cmp_strategy = "group" if group_col else "time"
        cmp_report = caliper.compare_splits(
            df,
            target_col=target_col,
            strategy=cmp_strategy,
            group_col=group_col,
            time_col=time_col,
            id_col=id_col,
            n_repeats=5,
            seed=42,
            include_timestamp=False,
        )
        results["checks"]["compare_splits"] = {
            "decision": cmp_report.decision,
            "optimism_gap": cmp_report.optimism_gap_mean,
            "ci_method": cmp_report.ci_method,
            "ci_low": cmp_report.ci_low,
            "ci_high": cmp_report.ci_high,
        }

    # 5. Null vs shifted IID drift screening
    excluded_cols = {target_col, group_col, time_col, id_col}
    feat_cols = [c for c in df.columns if c not in excluded_cols and not pd.api.types.is_datetime64_any_dtype(df[c])]
    drift_cols = [c for c in feat_cols if c != "visit_time"]
    tr_drift, te_drift = train_test_split(df, test_size=0.25, random_state=42)
    null_drift = caliper.run_drift(
        reference=tr_drift[drift_cols],
        current=te_drift[drift_cols],
        seed=42,
        include_timestamp=False,
    )
    shifted = te_drift[drift_cols].copy()
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(tr_safe[c])]
    shift_num_cols = [c for c in drift_cols if pd.api.types.is_numeric_dtype(shifted[c])]
    if shift_num_cols:
        col0 = shift_num_cols[0]
        std0 = max(float(tr_drift[col0].std()), 1.0)
        shifted[col0] = shifted[col0].astype(float) + 2.0 * std0
    pos_drift = caliper.run_drift(
        reference=tr_drift[drift_cols],
        current=shifted,
        seed=42,
        include_timestamp=False,
    )
    results["checks"]["drift"] = {
        "clean_split_drifted_features": null_drift.summary["drifted_features"],
        "shifted_2sd_drifted_features": pos_drift.summary["drifted_features"],
    }

    # 6. Optional Ed25519 release bundle packaging, verification, and tamper check
    has_crypto = env["cryptography"] != "not-installed"
    if has_crypto:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            audit_json = work / "audit.json"
            eval_json = work / "eval.json"
            drift_json = work / "drift.json"
            model_path = work / "model.joblib"
            key_path = work / "keys" / "eval.pem"
            keyring_path = work / "trusted-keys.json"
            bundle_dir = work / "bundle"

            audit_json.write_text(json.dumps(safe_audit.to_dict(include_timestamp=False)), encoding="utf-8")
            eval_json.write_text(json.dumps(eval_report.to_dict(include_timestamp=False)), encoding="utf-8")
            drift_json.write_text(json.dumps(null_drift.to_dict(include_timestamp=False)), encoding="utf-8")

            from sklearn.impute import SimpleImputer

            cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(tr_safe[c])]
            pre = ColumnTransformer(
                transformers=[
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="most_frequent")),
                                ("ohe", OneHotEncoder(handle_unknown="ignore")),
                            ]
                        ),
                        cat_cols,
                    ),
                ]
            )
            pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=300, random_state=42))])
            pipe.fit(tr_safe[feat_cols], tr_safe[target_col])
            joblib.dump(pipe, model_path)

            caliper.generate_ed25519_keypair("independent-eval-key", key_path, keyring_path=keyring_path)
            caliper.package_bundle(
                bundle_dir,
                audit_path=audit_json,
                evaluation_path=eval_json,
                drift_path=drift_json,
                model=model_path,
                private_key_path=key_path,
                key_id="independent-eval-key",
                include_timestamp=False,
            )
            rel_rep = caliper.release_check(
                bundle_dir,
                policy=caliper.ReleasePolicy(
                    required_checks=("exact_duplicate_overlap", "artifact_signature"),
                    require_signature=True,
                ),
                keyring=keyring_path,
                include_timestamp=False,
            )
            loaded = caliper.load_model(bundle_dir, keyring=keyring_path)
            sample_preds = loaded.predict(te_safe[feat_cols].head(2)).tolist()

            # Mutate 1 byte to verify fail-closed rejection
            raw = bytearray((bundle_dir / "model.joblib").read_bytes())
            raw[-1] ^= 0xFF
            (bundle_dir / "model.joblib").write_bytes(bytes(raw))
            tamper_rejected = False
            try:
                caliper.load_model(bundle_dir, keyring=keyring_path)
            except caliper.BundleVerificationError:
                tamper_rejected = True

            results["checks"]["release_bundle"] = {
                "decision": rel_rep.decision,
                "exit_code": rel_rep.exit_code,
                "sample_predictions": sample_preds,
                "tamper_rejected": tamper_rejected,
            }
    else:
        results["checks"]["release_bundle"] = {"skipped": "Install `caliper[security]` to test Ed25519 bundles."}

    results["total_elapsed_s"] = round(time.perf_counter() - t_total, 3)
    if output_json is not None:
        output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run standalone Caliper independent evaluation kit.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Input CSV path.")
    parser.add_argument("--target-col", default="readmitted")
    parser.add_argument("--group-col", default="patient_id")
    parser.add_argument("--time-col", default="")
    parser.add_argument("--id-col", default="visit_id")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    group_col = args.group_col or None
    time_col = args.time_col or None
    id_col = args.id_col or None
    res = run_evaluation_kit(
        args.csv,
        target_col=args.target_col,
        group_col=group_col,
        time_col=time_col,
        id_col=id_col,
        output_json=args.output_json,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
