# End-to-End CI Release-Gate Example

Group-aware CI gate running `caliper audit -> evaluate -> drift -> package -> release check`:

```text
Dataset + caliper.toml + CALIPER_SIGNING_PRIVATE_KEY (external)
  └─ audit -> evaluate -> drift -> package (external signing) -> release check (pinned keyring)
       └─ APPROVED (0) | REJECTED (1 or 4) | INCONCLUSIVE (1)
```

## Security boundary

* **External signing key:** `run_release_gate.py` reads `--private-key` or `CALIPER_SIGNING_PRIVATE_KEY` / `CALIPER_SIGNING_PRIVATE_KEY_PATH` (or creates a temporary keypair deleted after packaging in demo mode) and fails if any `*.pem` lives inside `--work-dir`.
* **Pinned keyring:** Production jobs verify against a pre-pinned public keyring (`--keyring config/trusted-keys.json`) kept outside the build artifact.
* **Separate deploy verify:** In [`workflow.yml`](workflow.yml), `deploy` downloads the bundle and runs `caliper verify` + `caliper release check` before the deployment step.
* **Pickle caveat:** Signatures verify bytes and signer identity, not safety against arbitrary untrusted pickle/`joblib` types.

## Run locally

```bash
# Local demo (disposable external keypair cleaned automatically)
python examples/ci_release_gate/run_release_gate.py --work-dir /tmp/caliper-gate

# PowerShell: python examples/ci_release_gate/run_release_gate.py --work-dir "$env:TEMP\caliper-gate"

# Production keyring/key paths
python examples/ci_release_gate/run_release_gate.py \
  --private-key /path/outside/repo/ci-signing.pem \
  --keyring /path/outside/bundle/trusted-keys.json \
  --key-id ci-release-2026 \
  --work-dir /tmp/caliper-gate
```

## Split assumptions

Declare entity or temporal boundaries explicitly rather than relying on column-name guesses:

| Scenario | Flag |
|---|---|
| Repeated visits/recordings per patient | `--group-col patient_id` |
| Repeated orders/sessions per account | `--group-col account_id` |
| Fraud/telemetry events per device | `--group-col device_id` |
| Future scoring after cutoff date | `--time-col event_time` (`--label-end-col`, plus `[audit].min_time_gap` in `caliper.toml`) |

Exit codes: `0` (`APPROVED`), `1` (`REJECTED`/`INCONCLUSIVE`), `2` (bad CLI/TOML/missing extra), `3` (runtime error), `4` (signature/hash failure). Copy [`workflow.yml`](workflow.yml) to `.github/workflows/`, set secret `CALIPER_SIGNING_PRIVATE_KEY`, and add your deployment push command.
