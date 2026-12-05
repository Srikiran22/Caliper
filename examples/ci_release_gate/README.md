# End-to-End CI Release-Gate Example

This directory shows one complete group-aware release gate workflow from split validation through signed release decision:

```text
Dataset + caliper.toml + CALIPER_SIGNING_PRIVATE_KEY (external secret)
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
caliper package   <-- signs manifest outside work_dir; zero private keys stored with artifacts
       |
       v
caliper release check (verified against external pinned keyring)
       |
       v
APPROVED (0) / REJECTED (1 or 4) / INCONCLUSIVE (1)
```

## Security boundary for signing and deployment

- **No private keys in workflow artifacts:** `run_release_gate.py` reads the signing key from `--private-key` or `CALIPER_SIGNING_PRIVATE_KEY` / `CALIPER_SIGNING_PRIVATE_KEY_PATH` (or uses an external temporary directory deleted right after packaging in local demo mode) and fails if any `*.pem` file exists inside `--work-dir`.
- **Independent trust anchor:** Production workflows verify bundles against a pre-pinned public keyring (`--keyring config/trusted-keys.json`) stored separately from the build artifact rather than generating and trusting a fresh keypair inside the same artifact directory.
- **Independent deployment verification:** The `deploy` job in [`workflow.yml`](workflow.yml) downloads the artifact, runs `caliper verify` and `caliper release check` against the pinned keyring, and then stops at a clearly marked deployment handoff placeholder.
- **Integrity vs. deserialization safety:** Ed25519 + SHA-256 verification establishes byte integrity and trusted-signer provenance; it does not make arbitrary untrusted pickle/`joblib` types harmless to execute.

## Run locally

From the repository root after `pip install ".[security]"`:

```bash
# Local self-contained demo (uses a disposable external keypair cleaned up automatically)
python examples/ci_release_gate/run_release_gate.py --work-dir /tmp/caliper-gate

# With an external key and pinned public keyring
python examples/ci_release_gate/run_release_gate.py \
  --private-key /path/outside/repo/ci-signing.pem \
  --keyring /path/outside/bundle/trusted-keys.json \
  --key-id ci-release-2026 \
  --work-dir /tmp/caliper-gate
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

Copy [`workflow.yml`](workflow.yml) into `.github/workflows/`, provision `CALIPER_SIGNING_PRIVATE_KEY` in GitHub Secrets alongside your pinned `trusted-keys.json`, and replace the final deployment handoff placeholder with your model registry push command.
