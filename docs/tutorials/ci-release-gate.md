# Tutorial: CI Release-Gate Integration

Wire Caliper into GitHub Actions so leaky splits, failed holdout/calibration checks, missing evidence, or tampered release bundles block model promotion automatically.

## 1. Two-job architecture (Build/Sign -> Download/Verify)

In CI, separate **packaging/signing** from **verification/deployment** using an external secret key (`CALIPER_SIGNING_PRIVATE_KEY`) and a repository-pinned public keyring (`trusted-keys.json`):

```text
Job 1 (ml-release-gate):
  audit -> evaluate -> drift -> package (reads CALIPER_SIGNING_PRIVATE_KEY secret)
  checks ZERO *.pem files inside workspace artifact directory
  uploads release_bundle/ artifact
        │
        ▼
Job 2 (deploy, needs: ml-release-gate):
  downloads release_bundle/
  caliper verify release_bundle --keyring config/trusted-keys.json
  caliper release check release_bundle --policy caliper.toml --keyring config/trusted-keys.json
  promotes only on exit code 0 (APPROVED)
```

## 2. Run the bundled CI simulation locally

```bash
python examples/ci_release_gate/run_release_gate.py
```

Inspect what `examples/ci_release_gate/` configures:
- Policy file declaring required checks (`group_leakage`, `exact_duplicate_overlap`, `calibration`, `artifact_signature`).
- Group-aware Parkinsons split using `subject_id`.
- Verification that zero private `.pem` keys appear in the artifact directory.
- GitHub Actions workflow template enforcing `caliper verify` and `caliper release check` prior to deployment handoff.

See [CLI Automation](../how-to/cli-automation.md) and [Exit Codes](../reference/exit-codes.md) when integrating with custom CI systems (GitLab CI, Buildkite, Jenkins).
