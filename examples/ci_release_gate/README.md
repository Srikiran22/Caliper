# End-to-End CI Release-Gate Example

This directory shows one complete group-aware release gate workflow from split validation through signed release decision:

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
APPROVED (0) / REJECTED (1/4) / INCONCLUSIVE (1)
```

## Run locally

```bash
python examples/ci_release_gate/run_release_gate.py --work-dir /tmp/caliper-gate
```

For Windows PowerShell:

```powershell
python examples/ci_release_gate/run_release_gate.py --work-dir "$env:TEMP\caliper-gate"
```

## Choosing `--group-col` and `--time-col` from deployment assumptions

Caliper never guesses entity or temporal boundaries from column names. You declare the split structure matching production inference:

| Production Deployment Scenario | Split Column to Enforce | Why |
|---|---|---|
| Multiple voice recordings or visits per patient | `--group-col patient_id` | Test score must measure generalization to unseen patients, not repeat visits. |
| Repeated orders or sessions per customer/account/household | `--group-col account_id` | Prevents customer-level memorization across train and test folds. |
| Telemetry or fraud events from repeated devices | `--group-col device_id` | Prevents device-signature memorization. |
| Scoring future transactions after a cutoff date | `--time-col event_time` (plus `--min-time-gap` / `--label-end-col`) | Ensures future outcomes and delayed labels never appear in training. |

## Exit codes in CI

- `0`: Gate passed / `APPROVED`. Safe to continue to deployment steps (`needs: ml-release-gate`).
- `1`: Policy failure (`REJECTED`) or missing required check evidence (`INCONCLUSIVE`). Downstream deploy jobs are blocked.
- `2`: Invalid CLI flag, missing file, bad `caliper.toml` key, or missing optional extra (`caliper[security]` / `caliper[data]`).
- `3`: Unexpected runtime error.
- `4`: Cryptographic signature or SHA-256 verification failure (`caliper verify` / `caliper release check`).

Copy [`workflow.yml`](workflow.yml) into `.github/workflows/` to enforce this gate on pull requests and block unverified promotions on `main`.
