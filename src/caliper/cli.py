"""Command-line interface for Caliper validation and release gates."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from caliper.fingerprint import (
    environment_metadata,
    get_caliper_version,
    policy_metadata,
    tool_metadata,
)

if TYPE_CHECKING:
    import pandas as pd

# Lazy test/patch hook so `mock.patch("caliper.cli.run_audit", ...)` works without eager heavy imports.
run_audit: Any = None


def _load_split_file(path: Path) -> pd.DataFrame:
    """Load a tabular dataset under Caliper's bounded headless ingestion limits."""
    from caliper.io.readers import read_tabular

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path, got directory: {path}")
    with path.open("rb") as handle:
        return read_tabular(handle, filename=path.name)


def _add_common_output_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help="Optional TOML policy file overriding gate thresholds (defaults to ./caliper.toml if present).",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON output to stdout.",
    )
    subparser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional file path to write the JSON output envelope.",
    )
    subparser.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Omit generated_at timestamp for deterministic byte-identical output.",
    )
    subparser.add_argument(
        "--debug",
        action="store_true",
        help="Re-raise unexpected runtime exceptions with a full Python traceback.",
    )


def _register_audit_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit train/test splits for duplicate overlap and group leakage.",
    )
    audit_parser.add_argument("--train", required=True, type=Path, help="Path to training split file.")
    audit_parser.add_argument("--test", required=True, type=Path, help="Path to test split file.")
    audit_parser.add_argument(
        "--group-col",
        default=None,
        help="Optional entity/group column checked for cross-split leakage.",
    )
    audit_parser.add_argument(
        "--target-col",
        default=None,
        help="Optional target column excluded from exact duplicate comparison.",
    )
    audit_parser.add_argument(
        "--time-col",
        default=None,
        help="Optional monotonic timestamp/order column checked for future-row lookahead leakage.",
    )
    audit_parser.add_argument(
        "--id-col",
        default=None,
        help="Optional row identifier column excluded from duplicate feature comparison.",
    )
    audit_parser.add_argument(
        "--folds",
        default=None,
        dest="folds_col",
        help="Optional CV fold identifier column checked for cross-fold group leakage.",
    )
    audit_parser.add_argument(
        "--prediction-time-col",
        default=None,
        help="Optional prediction timestamp column checked against observation and label windows.",
    )
    audit_parser.add_argument(
        "--label-end-col",
        default=None,
        help="Optional training label-window end timestamp column checked against test start.",
    )
    audit_parser.add_argument(
        "--exclude-cols",
        action="append",
        default=[],
        help="Post-outcome or forbidden column(s) (comma-separated or repeatable) that must not be present.",
    )
    audit_parser.add_argument(
        "--html",
        type=Path,
        default=None,
        dest="html_path",
        help="Optional file path to write a standalone HTML audit summary.",
    )
    _add_common_output_args(audit_parser)


def _register_evaluate_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Run leak-free CV evaluation, cross-fitted calibration, OOF thresholding, and worst-slice analysis.",
    )
    eval_parser.add_argument("--data", required=True, type=Path, help="Path to full tabular dataset file.")
    eval_parser.add_argument("--target", required=True, help="Target column name.")
    eval_parser.add_argument(
        "--strategy",
        default="stratified",
        choices=("stratified", "iid", "group", "time"),
        help="Outer holdout and CV splitting strategy (default: stratified).",
    )
    eval_parser.add_argument("--group-col", default=None, help="Group/entity column for strategy=group.")
    eval_parser.add_argument("--time-col", default=None, help="Timestamp/order column for strategy=time.")
    eval_parser.add_argument("--id-col", default=None, help="Row identifier column excluded from features.")
    eval_parser.add_argument(
        "--exclude-cols",
        action="append",
        default=[],
        help="Forbidden/excluded column(s) (comma-separated or repeatable).",
    )
    eval_parser.add_argument(
        "--slice-cols",
        action="append",
        default=[],
        help="Pre-specified cohort column(s) for worst-slice evaluation.",
    )
    eval_parser.add_argument(
        "--model",
        default="default",
        help="Built-in estimator name (e.g. logistic_regression, random_forest, gradient_boosting, decision_tree, ridge).",
    )
    eval_parser.add_argument(
        "--problem-type",
        default="auto",
        choices=("auto", "classification", "regression"),
        help="Task type (auto, classification, or regression).",
    )
    eval_parser.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction in [0.05, 0.50].")
    eval_parser.add_argument("--n-splits", type=int, default=5, help="Number of outer CV folds (default: 5).")
    eval_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    _add_common_output_args(eval_parser)


def _register_compare_splits_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cmp_parser = subparsers.add_parser(
        "compare-splits",
        help="Measure optimism gap between naive random splitting and group/time splitting.",
    )
    cmp_parser.add_argument("--data", required=True, type=Path, help="Path to full tabular dataset file.")
    cmp_parser.add_argument("--target", required=True, help="Target column name.")
    cmp_parser.add_argument("--group-col", default=None, help="Group/entity column for grouped splitting.")
    cmp_parser.add_argument("--time-col", default=None, help="Timestamp/order column for chronological splitting.")
    cmp_parser.add_argument("--id-col", default=None, help="Row identifier column excluded from features.")
    cmp_parser.add_argument(
        "--exclude-cols",
        action="append",
        default=[],
        help="Forbidden/excluded column(s) (comma-separated or repeatable).",
    )
    cmp_parser.add_argument(
        "--strategy",
        default="auto",
        choices=("auto", "group", "time"),
        help="Safe split strategy to compare against naive random splits (default: auto).",
    )
    cmp_parser.add_argument("--model", default="random_forest", help="Built-in estimator name.")
    cmp_parser.add_argument(
        "--problem-type",
        default="auto",
        choices=("auto", "classification", "regression"),
        help="Task type (auto, classification, or regression).",
    )
    cmp_parser.add_argument(
        "--metric", default=None, help="Explicit comparison metric (e.g. roc_auc, f1_macro, r2, rmse)."
    )
    cmp_parser.add_argument("--test-size", type=float, default=0.25, help="Holdout fraction in [0.05, 0.50].")
    cmp_parser.add_argument("--repeats", type=int, default=10, help="Number of paired seed/window repeats.")
    cmp_parser.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    _add_common_output_args(cmp_parser)


def _register_drift_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    drift_parser = subparsers.add_parser(
        "drift",
        help="Compare current data against reference data or saved profile (evidence-first).",
    )
    drift_parser.add_argument("--reference", type=Path, default=None, help="Path to reference dataset file.")
    drift_parser.add_argument("--current", type=Path, default=None, help="Path to current dataset file.")
    drift_parser.add_argument("--profile", type=Path, default=None, help="Path to saved JSON reference profile.")
    drift_parser.add_argument(
        "--save-profile",
        type=Path,
        default=None,
        dest="save_profile",
        help="Optional destination JSON path to save reference profile statistics.",
    )
    drift_parser.add_argument("--target-col", default=None, help="Optional target column name (labels check).")
    drift_parser.add_argument("--id-col", default=None, help="Optional identifier column excluded from drift.")
    drift_parser.add_argument(
        "--exclude-cols",
        action="append",
        default=[],
        help="Excluded column(s) (comma-separated or repeatable).",
    )
    drift_parser.add_argument(
        "--multivariate",
        action="store_true",
        help="Enable opt-in 5-fold domain-classifier multivariate drift check.",
    )
    drift_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    _add_common_output_args(drift_parser)


def _register_bundle_and_release_subparsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    kg_parser = subparsers.add_parser(
        "keygen",
        help="Generate an Ed25519 signing keypair and update a pinned keyring outside any bundle.",
    )
    kg_parser.add_argument("--key-id", required=True, help="Unique key identifier recorded in manifests.")
    kg_parser.add_argument(
        "--private-key", required=True, type=Path, help="Output PEM file for the Ed25519 private key."
    )
    kg_parser.add_argument("--keyring", type=Path, default=None, help="Optional trusted-keys JSON file to update.")
    kg_parser.add_argument("--not-before", default=None, help="Optional ISO-8601 UTC validity start timestamp.")
    kg_parser.add_argument("--not-after", default=None, help="Optional ISO-8601 UTC validity expiration timestamp.")
    _add_common_output_args(kg_parser)

    pkg_parser = subparsers.add_parser(
        "package",
        help="Assemble and sign a verifiable release bundle directory from Caliper evidence.",
    )
    pkg_parser.add_argument("--audit", required=True, type=Path, help="Path to audit JSON envelope.")
    pkg_parser.add_argument("--evaluation", required=True, type=Path, help="Path to evaluation JSON envelope.")
    pkg_parser.add_argument("--model", required=True, type=Path, help="Path to trained model.joblib artifact.")
    pkg_parser.add_argument("--output-dir", required=True, type=Path, help="Target release bundle directory.")
    pkg_parser.add_argument("--drift", type=Path, default=None, help="Optional drift JSON envelope.")
    pkg_parser.add_argument("--feature-schema", type=Path, default=None, help="Optional feature schema JSON file.")
    pkg_parser.add_argument("--key", type=Path, default=None, dest="private_key", help="Ed25519 private PEM path.")
    pkg_parser.add_argument("--key-id", default=None, help="Signing key_id matching the keyring.")
    pkg_parser.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="Explicitly create an unsigned bundle without Ed25519 manifest.sig.",
    )
    _add_common_output_args(pkg_parser)

    ver_parser = subparsers.add_parser(
        "verify",
        help="Verify release bundle resource bounds, Ed25519 manifest signature, and SHA-256 digests.",
    )
    ver_parser.add_argument("bundle", type=Path, help="Path to release bundle directory.")
    ver_parser.add_argument("--keyring", type=Path, default=None, help="Path to trusted-keys.json keyring.")
    ver_parser.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="Verify manifest hashes even if manifest.sig is absent.",
    )
    _add_common_output_args(ver_parser)

    rel_parser = subparsers.add_parser(
        "release",
        help="Release gate evaluation commands.",
    )
    rel_subparsers = rel_parser.add_subparsers(dest="release_command", required=True)
    rel_check_parser = rel_subparsers.add_parser(
        "check",
        help="Re-verify bundle and evaluate [release] policy to produce APPROVED/REJECTED/INCONCLUSIVE.",
    )
    rel_check_parser.add_argument("bundle", type=Path, help="Path to release bundle directory.")
    rel_check_parser.add_argument("--keyring", type=Path, default=None, help="Path to trusted-keys.json keyring.")
    _add_common_output_args(rel_check_parser)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caliper",
        description="Catch validation mistakes in tabular ML splits and enforce release gates.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {get_caliper_version()}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _register_audit_subparser(subparsers)
    _register_evaluate_subparser(subparsers)
    _register_compare_splits_subparser(subparsers)
    _register_drift_subparser(subparsers)
    _register_bundle_and_release_subparsers(subparsers)
    return parser


def _write_output_file(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _emit_error(
    message: str,
    *,
    command: str = "audit",
    emit_json: bool,
    exit_code: int = 2,
    include_timestamp: bool = True,
    output_path: Path | None = None,
) -> int:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": tool_metadata(),
        "command": command,
        "decision": "INCONCLUSIVE",
        "passed": False,
        "exit_code": exit_code,
        "inputs": {},
        "policy": {"path": None, "sha256": None},
        "environment": environment_metadata(),
        "error": message,
        "checks": [],
    }
    if include_timestamp:
        payload["generated_at"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if output_path is not None:
        with contextlib.suppress(OSError):
            _write_output_file(output_path, payload)
    if emit_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"caliper {command} error: {message}", file=sys.stderr)
    return exit_code


def _parse_csv_flags(raw_items: Sequence[str]) -> list[str]:
    cols: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            stripped = part.strip()
            if stripped:
                cols.append(stripped)
    return list(dict.fromkeys(cols))


def _execute_cli(
    command: str,
    args: argparse.Namespace,
    fn: Any,
) -> int:
    from caliper.bundle.signing import BundleVerificationError
    from caliper.io.limits import UnstructuredInputError

    include_ts = not bool(args.no_timestamp)
    try:
        return int(fn())
    except BundleVerificationError as exc:
        return _emit_error(
            str(exc),
            command=command,
            emit_json=bool(args.emit_json),
            exit_code=4,
            include_timestamp=include_ts,
            output_path=args.output,
        )
    except (FileNotFoundError, IsADirectoryError, OSError, ValueError, KeyError, UnstructuredInputError) as exc:
        return _emit_error(
            str(exc),
            command=command,
            emit_json=bool(args.emit_json),
            exit_code=2,
            include_timestamp=include_ts,
            output_path=args.output,
        )
    except Exception as exc:
        if args.debug:
            raise
        return _emit_error(
            f"Unexpected runtime error ({type(exc).__name__}): {exc}",
            command=command,
            emit_json=bool(args.emit_json),
            exit_code=3,
            include_timestamp=include_ts,
            output_path=args.output,
        )


def _run_audit_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.audit import audit_to_dict, render_audit_html
        from caliper.audit import run_audit as _default_run_audit
        from caliper.fingerprint import input_metadata
        from caliper.policy import load_policy, resolve_policy_path

        policy_path = resolve_policy_path(args.policy)
        policy = load_policy(policy_path)
        train_df = _load_split_file(args.train)
        test_df = _load_split_file(args.test)
        cli_excluded = _parse_csv_flags(args.exclude_cols)
        active_run_audit = _default_run_audit if run_audit is None else run_audit
        results = active_run_audit(
            train_df,
            test_df,
            group_col=args.group_col,
            target_col=args.target_col,
            time_col=args.time_col,
            id_col=args.id_col,
            folds_col=args.folds_col,
            prediction_time_col=args.prediction_time_col,
            label_end_col=args.label_end_col,
            forbidden_columns=cli_excluded if cli_excluded else None,
            policy=policy,
        )
        payload = audit_to_dict(
            results,
            train_rows=len(train_df),
            test_rows=len(test_df),
            inputs={
                "train": input_metadata(train_df, path=args.train),
                "test": input_metadata(test_df, path=args.test),
            },
            policy_info=policy_metadata(policy_path),
            include_timestamp=include_ts,
        )
        _write_output_file(args.output, payload)
        if args.html_path is not None:
            args.html_path.parent.mkdir(parents=True, exist_ok=True)
            args.html_path.write_text(render_audit_html(payload), encoding="utf-8")
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            status_label = "PASS" if payload["passed"] else "FAIL"
            print(f"Caliper audit: {status_label} (train={len(train_df)}, test={len(test_df)})")
            for check in results:
                print(f"[{check.status.value}] {check.check_id}: {check.message}")
                next_step = check.details.get("recommended_action")
                if next_step and check.status.value in {"FAIL", "WARN"}:
                    print(f"  Investigate: {next_step}")
        return int(payload["exit_code"])

    return _execute_cli("audit", args, _run)


def _run_evaluate_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.evaluation import evaluate
        from caliper.policy import resolve_policy_path

        policy_path = resolve_policy_path(args.policy)
        report = evaluate(
            args.data,
            target_col=args.target,
            strategy=args.strategy,
            group_col=args.group_col,
            time_col=args.time_col,
            id_col=args.id_col,
            exclude_cols=_parse_csv_flags(args.exclude_cols),
            slice_cols=_parse_csv_flags(args.slice_cols),
            model=args.model,
            problem_type=args.problem_type,
            test_size=args.test_size,
            n_splits=args.n_splits,
            seed=args.seed,
            policy=policy_path,
            include_timestamp=include_ts,
        )
        payload = report.to_dict(include_timestamp=include_ts)
        _write_output_file(args.output, payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            status_label = "PASS" if report.passed else "FAIL"
            primary_val = report.metrics.get(report.primary_metric)
            print(
                f"Caliper evaluate ({report.problem_type}, {report.model}, {report.strategy}): "
                f"{status_label} | {report.primary_metric}={primary_val}"
            )
            for check in report.results:
                print(f"[{check.status.value}] {check.check_id}: {check.message}")
        return int(report.exit_code)

    return _execute_cli("evaluate", args, _run)


def _run_compare_splits_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.evaluation import compare_splits
        from caliper.policy import resolve_policy_path

        policy_path = resolve_policy_path(args.policy)
        report = compare_splits(
            args.data,
            target_col=args.target,
            group_col=args.group_col,
            time_col=args.time_col,
            id_col=args.id_col,
            exclude_cols=_parse_csv_flags(args.exclude_cols),
            strategy=args.strategy,
            model=args.model,
            problem_type=args.problem_type,
            metric=args.metric,
            test_size=args.test_size,
            n_repeats=args.repeats,
            seed=args.seed,
            policy=policy_path,
            include_timestamp=include_ts,
        )
        payload = report.to_dict(include_timestamp=include_ts)
        _write_output_file(args.output, payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Caliper compare-splits ({report.problem_type}, {report.model}, {report.safe_strategy}, "
                f"repeats={report.n_repeats_completed}/{report.n_repeats_requested}):"
            )
            print(f"  {report.summary}")
        return int(report.exit_code)

    return _execute_cli("compare-splits", args, _run)


def _run_drift_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.drift import build_reference_profile, run_drift, save_reference_profile
        from caliper.policy import load_drift_policy, resolve_policy_path

        policy_path = resolve_policy_path(args.policy)
        drift_policy = load_drift_policy(policy_path)
        if args.current is None:
            if args.reference is None or args.save_profile is None:
                raise ValueError(
                    "Provide --current (with --reference or --profile), or --reference with --save-profile."
                )
            ref_df = _load_split_file(args.reference)
            excluded = set(_parse_csv_flags(args.exclude_cols))
            if args.id_col:
                excluded.add(args.id_col)
            if args.target_col:
                excluded.add(args.target_col)
            cols = [str(c) for c in ref_df.columns if str(c) not in excluded]
            prof = build_reference_profile(
                ref_df,
                feature_cols=cols,
                max_sample_rows=drift_policy.max_sample_rows,
                seed=args.seed,
                include_timestamp=include_ts,
            )
            saved_path = save_reference_profile(prof, args.save_profile, include_timestamp=include_ts)
            payload: dict[str, Any] = {
                "schema_version": "1.0",
                "tool": tool_metadata(),
                "command": "drift",
                "decision": "APPROVED",
                "passed": True,
                "exit_code": 0,
                "profile_saved_to": str(saved_path),
                "profile": prof.to_dict(include_timestamp=include_ts),
            }
            _write_output_file(args.output, payload)
            if args.emit_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Caliper drift: saved reference profile ({prof.dataset_rows} rows) to {saved_path}")
            return 0

        report = run_drift(
            reference=args.reference,
            current=args.current,
            profile=args.profile,
            target_col=args.target_col,
            id_col=args.id_col,
            exclude_cols=_parse_csv_flags(args.exclude_cols),
            save_profile_path=args.save_profile,
            multivariate=bool(args.multivariate),
            policy=policy_path,
            seed=args.seed,
            include_timestamp=include_ts,
        )
        drift_payload = report.to_dict(include_timestamp=include_ts)
        _write_output_file(args.output, drift_payload)
        if args.emit_json:
            print(json.dumps(drift_payload, indent=2))
        else:
            status_label = report.decision
            print(
                f"Caliper drift ({status_label}): "
                f"ref={report.sample_sizes['reference_rows']} (analyzed={report.sample_sizes['reference_analyzed_rows']}), "
                f"current={report.sample_sizes['current_rows']} (analyzed={report.sample_sizes['current_analyzed_rows']}) | "
                f"drifted={report.summary['drifted_features_count']}/{report.summary['common_features']}"
            )
            print(f"  Note: {report.performance_impact_note}")
            for check in report.results:
                print(f"[{check.status.value}] {check.check_id}: {check.message}")
            drifted_recs = [f for f in report.features if f.get("drifted")]
            for rec in drifted_recs[:10]:
                if rec.get("kind") == "numeric":
                    w_str = (
                        f"{rec['wasserstein_normalized']:.3f} IQR={rec['iqr_reference']}"
                        if rec.get("wasserstein_normalized") is not None
                        else f"undefined (IQR={rec.get('iqr_reference')})"
                    )
                    print(
                        f"  - {rec['feature']} [numeric, n_ref={rec['ref_non_null']}, n_cur={rec['current_non_null']}]: "
                        f"ks={rec.get('ks_stat')}, q={rec.get('ks_qvalue')}, w_norm={w_str} | {'; '.join(rec.get('reasons', []))}"
                    )
                else:
                    print(
                        f"  - {rec['feature']} [{rec.get('kind')}, n_ref={rec['ref_non_null']}, n_cur={rec['current_non_null']}]: "
                        f"tvd={rec.get('tvd')}, unseen={rec.get('unseen_category_rate')} | {'; '.join(rec.get('reasons', []))}"
                    )
        return int(report.exit_code)

    return _execute_cli("drift", args, _run)


def _run_keygen_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.bundle.signing import generate_ed25519_keypair

        entry = generate_ed25519_keypair(
            args.key_id,
            args.private_key,
            keyring_path=args.keyring,
            not_before=args.not_before,
            not_after=args.not_after,
        )
        payload = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "keygen",
            "key_id": entry.key_id,
            "algorithm": entry.algorithm,
            "public_key": entry.public_key_b64,
            "private_key_path": str(args.private_key),
            "keyring_path": str(args.keyring) if args.keyring is not None else None,
        }
        if include_ts:
            payload["generated_at"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_output_file(args.output, payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Caliper keygen: created Ed25519 key_id={entry.key_id!r} at {args.private_key}")
        return 0

    return _execute_cli("keygen", args, _run)


def _run_package_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.bundle.packager import package_bundle
        from caliper.policy import resolve_policy_path

        policy_path = resolve_policy_path(args.policy)
        bundle_dir = package_bundle(
            args.output_dir,
            audit_path=args.audit,
            evaluation_path=args.evaluation,
            model=args.model,
            drift_path=args.drift,
            policy_path=policy_path,
            feature_schema_path=args.feature_schema,
            private_key_path=args.private_key,
            key_id=args.key_id,
            allow_unsigned=bool(args.allow_unsigned),
            include_timestamp=include_ts,
        )
        manifest_doc = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        file_list = [str(f["path"]) for f in manifest_doc.get("files", [])]
        payload = {
            "schema_version": "1.0",
            "tool": tool_metadata(),
            "command": "package",
            "decision": "APPROVED",
            "passed": True,
            "exit_code": 0,
            "bundle_path": str(bundle_dir),
            "signed": (bundle_dir / "manifest.sig").is_file(),
            "files": file_list,
        }
        if include_ts:
            payload["generated_at"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_output_file(args.output, payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Caliper package: built bundle at {bundle_dir} ({len(file_list)} files)")
        return 0

    return _execute_cli("package", args, _run)


def _run_verify_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        from caliper.bundle.verify import verify_bundle

        report = verify_bundle(
            args.bundle,
            keyring_path=args.keyring,
            require_signature=not bool(args.allow_unsigned),
            include_timestamp=include_ts,
        )
        payload = report.to_dict(include_timestamp=include_ts)
        _write_output_file(args.output, payload)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            status_label = "PASS" if report.passed else "FAIL"
            print(f"Caliper verify ({status_label}): {report.bundle_path} (files={report.files_verified})")
            for chk in report.results:
                print(f"[{chk.status.value}] {chk.check_id}: {chk.message}")
        return int(report.exit_code)

    return _execute_cli("verify", args, _run)


def _run_release_command(args: argparse.Namespace) -> int:
    include_ts = not bool(args.no_timestamp)

    def _run() -> int:
        if args.release_command != "check":
            raise ValueError(f"Unsupported release subcommand: {args.release_command!r}")
        from caliper.policy import resolve_policy_path
        from caliper.release import release_check

        policy_path = resolve_policy_path(args.policy)
        decision_out = args.output if args.output is not None else Path("release_decision.json")
        report = release_check(
            args.bundle,
            policy=policy_path,
            keyring=args.keyring,
            output_path=decision_out,
            include_timestamp=include_ts,
        )
        payload = report.to_dict(include_timestamp=include_ts)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Caliper release check: {report.decision} (exit_code={report.exit_code})")
            for reason in report.reasons:
                print(f"  - {reason}")
            for chk in report.checks:
                print(f"[{chk.status.value}] {chk.check_id}: {chk.message}")
        return int(report.exit_code)

    return _execute_cli("release-check", args, _run)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `caliper` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "audit":
        return _run_audit_command(args)
    if args.command == "evaluate":
        return _run_evaluate_command(args)
    if args.command == "compare-splits":
        return _run_compare_splits_command(args)
    if args.command == "drift":
        return _run_drift_command(args)
    if args.command == "keygen":
        return _run_keygen_command(args)
    if args.command == "package":
        return _run_package_command(args)
    if args.command == "verify":
        return _run_verify_command(args)
    if args.command == "release":
        return _run_release_command(args)
    return 2


def launch_ui(argv: Sequence[str] | None = None) -> int:
    """Launch the optional source-checkout Streamlit workbench when `[ui]` is installed."""
    import importlib.util
    import os
    import subprocess

    extra_args = list(argv) if argv is not None else sys.argv[1:]
    if any(arg in {"-h", "--help"} for arg in extra_args):
        print(
            "usage: caliper-ui [STREAMLIT_ARGS...]\n\n"
            "Launch the optional Streamlit workbench (`app.py`, `pages/`, `workbench/`).\n\n"
            "Distribution contract:\n"
            '  - Installing `caliper` (even `pip install "caliper[ui]"`) ships only the headless\n'
            "    `src/caliper/` SDK and CLI; `[ui]` installs runtime UI packages only.\n"
            "  - Run `caliper-ui` from a Caliper source checkout or set `CALIPER_APP_PATH=/path/to/app.py`.\n\n"
            "Exit codes: 0 (normal exit), 2 (missing `caliper[ui]` extra or missing `app.py`)."
        )
        return 0

    if importlib.util.find_spec("streamlit") is None:
        print(
            "caliper-ui requires the optional 'ui' extra: pip install \"caliper[ui]\"",
            file=sys.stderr,
        )
        return 2

    env_app = os.environ.get("CALIPER_APP_PATH")
    candidates = [Path(env_app)] if env_app else []
    candidates.extend([Path.cwd() / "app.py", Path(__file__).resolve().parents[2] / "app.py"])
    app_path = next((p for p in candidates if p.is_file()), None)
    if app_path is None:
        print(
            "caliper-ui could not locate app.py (the wheel ships the headless SDK only). "
            "Run from a Caliper checkout or set CALIPER_APP_PATH.",
            file=sys.stderr,
        )
        return 2

    proc = subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path), *extra_args])
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
