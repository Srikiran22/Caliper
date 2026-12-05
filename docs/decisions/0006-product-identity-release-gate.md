# ADR-006: Product identity as a tabular ML validation and release-gate toolkit

## Status
Accepted

## Date
2026-12-05

## Context
Earlier versions positioned Caliper primarily as an interactive Streamlit workbench for exploratory data analysis and local model training. While useful interactively, interactive notebooks and UIs do not prevent leaky train/test splits, duplicate overlap, or lookahead leakage from reaching CI or production exports.

## Decision
Define Caliper as a local-first tabular ML validation and release-gate toolkit:
- Catch validation mistakes that inflate apparent tabular model performance (duplicate overlap, group leakage, temporal lookahead, and split-optimism gaps).
- Return evidence-bearing `CheckResult` records (`PASS`, `WARN`, `FAIL`, `SKIPPED`) governed by a strict `caliper.toml` policy file.
- Provide deterministic CLI commands (`caliper audit`, with `evaluate`, `compare-splits`, `drift`, `package`, `verify`, and `release check` planned in subsequent phases) and exit codes (`0` pass, `1` gate fail, `2` invalid input/policy, `3` unexpected runtime error) suitable for CI pipelines.

## Alternatives considered

### Keep Caliper solely as an interactive Streamlit workbench
Interactive workflows cannot be enforced in pull-request CI gates and couple core checks to UI session state. Rejected.

### Expand into a hosted ML observability platform or model registry
Adding databases, accounts, schedulers, or dashboards dilutes focus and conflicts with local-first simplicity ([ADR-001](0001-local-first-tabular-workbench.md)). Rejected.

## Consequences
- Every validation check produces structured JSON evidence with explicit skip reasons rather than silent passes.
- Future CLI subcommands follow a unified exit-code and schema contract.

## Verification
- Modules: [src/caliper/__init__.py](../../src/caliper/__init__.py), [src/caliper/audit/__init__.py](../../src/caliper/audit/__init__.py), [src/caliper/policy.py](../../src/caliper/policy.py), [src/caliper/cli.py](../../src/caliper/cli.py), [caliper.toml](../../caliper.toml)
- Tests: [tests/test_caliper_audit_cli.py](../../tests/test_caliper_audit_cli.py), [tests/test_policy_and_fault_injection.py](../../tests/test_policy_and_fault_injection.py), [tests/test_hero_demo.py](../../tests/test_hero_demo.py)
