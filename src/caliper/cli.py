"""Command-line interface for Caliper validation and release gates."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from caliper.audit import audit_to_dict, run_audit
from caliper.policy import load_policy, resolve_policy_path
from utils.limits import UnstructuredInputError
from utils.paths.readers import read_tabular


def _load_split_file(path: Path) -> pd.DataFrame:
    """Load a tabular dataset under Caliper's bounded headless ingestion limits."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path, got directory: {path}")
    with path.open("rb") as handle:
        return read_tabular(handle, filename=path.name)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caliper",
        description="Catch validation mistakes in tabular ML splits and enforce release gates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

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
        "--policy",
        type=Path,
        default=None,
        help="Optional TOML policy file overriding gate thresholds (defaults to ./caliper.toml if present).",
    )
    audit_parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON output to stdout.",
    )
    return parser


def _emit_error(message: str, *, emit_json: bool) -> int:
    if emit_json:
        payload: dict[str, Any] = {"passed": False, "exit_code": 2, "error": message, "checks": []}
        print(json.dumps(payload, indent=2))
    else:
        print(f"caliper audit error: {message}", file=sys.stderr)
    return 2


def _run_audit_command(args: argparse.Namespace) -> int:
    try:
        policy_path = resolve_policy_path(args.policy)
        policy = load_policy(policy_path)
        train_df = _load_split_file(args.train)
        test_df = _load_split_file(args.test)
        results = run_audit(
            train_df,
            test_df,
            group_col=args.group_col,
            target_col=args.target_col,
            time_col=args.time_col,
            policy=policy,
        )
    except (FileNotFoundError, IsADirectoryError, OSError, ValueError, KeyError, UnstructuredInputError) as exc:
        return _emit_error(str(exc), emit_json=bool(args.emit_json))

    payload = audit_to_dict(results, train_rows=len(train_df), test_rows=len(test_df))
    if args.emit_json:
        print(json.dumps(payload, indent=2))
    else:
        status_label = "PASS" if payload["passed"] else "FAIL"
        print(f"Caliper audit: {status_label} (train={len(train_df)}, test={len(test_df)})")
        for check in results:
            print(f"[{check.status.value}] {check.check_id}: {check.message}")
    return int(payload["exit_code"])


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `caliper` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "audit":
        return _run_audit_command(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
