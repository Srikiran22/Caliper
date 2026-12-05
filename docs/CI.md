# CI/CD Integration Guide

Run Caliper inside GitHub Actions or local pre-commit hooks to block leaky splits, unreliable models, missing evidence, or tampered release bundles before deployment.

## End-to-end release gate workflow

```text
Dataset + caliper.toml
       |
       v
caliper audit
       |
       v
caliper evaluate
       |
       v
caliper drift
       |
       v
caliper package
       |
       v
caliper release check
       |
       v
APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```

For a complete runnable group-aware example (`parkinsons.csv` split by `subject_id`), see [`examples/ci_release_gate/`](../examples/ci_release_gate/README.md) and [`examples/ci_release_gate/run_release_gate.py`](../examples/ci_release_gate/run_release_gate.py).

## GitHub Actions workflow template

Copy [`examples/ci_release_gate/workflow.yml`](../examples/ci_release_gate/workflow.yml) or adapt the steps below:

```yaml
name: Caliper ML Release Gate

on:
  pull_request:

jobs:
  ml-release-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install headless Caliper with Ed25519 signing support
        run: pip install "caliper[security]"
      - name: Run group-aware release gate
        run: python examples/ci_release_gate/run_release_gate.py --work-dir artifacts/release-gate
      - name: Upload signed release bundle and decision evidence
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: caliper-release-evidence
          path: artifacts/release-gate/

  deploy:
    needs: ml-release-gate
    if: success()
    runs-on: ubuntu-latest
    steps:
      - name: Promote verified model bundle
        run: echo "Promoted only after release check exited 0 (APPROVED)."
```

## Interpreting CI exit codes

| Exit Code | Decision / Cause | CI Behavior |
|---:|---|---|
| `0` | `APPROVED` / `PASS` | Gate satisfied; downstream `deploy` job may proceed. |
| `1` | `REJECTED` or `INCONCLUSIVE` | Policy failed or required evidence was missing/`SKIPPED`; blocks `deploy`. |
| `2` | Invalid arguments, file, policy, or missing extra | Configuration error (`caliper[security]` / `caliper[data]` needed); blocks `deploy`. |
| `3` | Unexpected runtime error | Re-run with `--debug` to inspect traceback; blocks `deploy`. |
| `4` | Signature / SHA-256 verification failure | Tampered, unsigned, revoked, or expired bundle; blocks `deploy`. |

## Choosing `--group-col` and `--time-col`

Caliper requires you to declare split boundaries instead of guessing column names:

- Repeated visits or recordings per person: pass `--group-col patient_id` or `--group-col subject_id`.
- Repeated orders/sessions per account or device: pass `--group-col account_id` or `--group-col device_id`.
- Forecasting future events after a cutoff: pass `--time-col event_time` (plus `--min-time-gap`, `--prediction-time-col`, or `--label-end-col` for delayed labels).

## Pre-push local quality gate

```bash
./scripts/check_gate.sh
```

On Windows PowerShell:

```powershell
.\scripts\check_gate.ps1
```
