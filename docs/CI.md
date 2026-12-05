# CI/CD Integration Guide

Run Caliper inside GitHub Actions or local pre-commit hooks to block leaky splits, unreliable models, missing evidence, or tampered release bundles before deployment.

Caliper's own CI (`.github/workflows/ci.yml`) tests Python `3.11`, `3.12`, and `3.13` and runs `examples/ci_release_gate/run_release_gate.py` on every push and pull request.

## End-to-end release gate workflow

```text
Dataset + caliper.toml + external signing secret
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
caliper package   <-- never stores private keys in artifacts
       |
       v
caliper release check (verified against external pinned keyring)
       |
       v
APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```

For a complete runnable group-aware example (`parkinsons.csv` split by `subject_id`), see [`examples/ci_release_gate/`](../examples/ci_release_gate/README.md) and [`examples/ci_release_gate/run_release_gate.py`](../examples/ci_release_gate/run_release_gate.py).

## GitHub Actions workflow template

Copy [`examples/ci_release_gate/workflow.yml`](../examples/ci_release_gate/workflow.yml) into `.github/workflows/` and configure `CALIPER_SIGNING_PRIVATE_KEY` in GitHub Secrets alongside your pinned `config/trusted-keys.json`:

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
      - name: Install headless Caliper with Ed25519 signing support from checked-out source
        run: pip install ".[security]"
      - name: Run group-aware release gate and sign bundle via protected secret
        env:
          CALIPER_SIGNING_PRIVATE_KEY: ${{ secrets.CALIPER_SIGNING_PRIVATE_KEY }}
        run: |
          python examples/ci_release_gate/run_release_gate.py \
            --keyring config/trusted-keys.json \
            --key-id ci-release-2026 \
            --work-dir artifacts/release-gate
      - name: Upload signed release bundle and decision evidence (public artifacts only)
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: caliper-release-evidence
          path: |
            artifacts/release-gate/release_bundle/
            artifacts/release-gate/audit.json
            artifacts/release-gate/evaluation.json
            artifacts/release-gate/drift.json
            artifacts/release-gate/release_decision.json

  deploy:
    needs: ml-release-gate
    if: success()
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install verifier
        run: pip install ".[security]"
      - name: Download signed release bundle artifact
        uses: actions/download-artifact@v4
        with:
          name: caliper-release-evidence
          path: downloaded-evidence/
      - name: Verify downloaded bundle against pinned keyring before promotion
        run: |
          caliper verify downloaded-evidence/release_bundle --keyring config/trusted-keys.json --json
          caliper release check downloaded-evidence/release_bundle --policy examples/ci_release_gate/caliper.toml --keyring config/trusted-keys.json --json
      - name: Deployment handoff placeholder
        run: echo "Replace this step with your registry/serving promotion command after independent verification passes."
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
