# How to Automate Caliper in CLI Pipelines

Every `caliper` command supports deterministic JSON output (`--json --no-timestamp -o <path>`) and strict exit codes for shell scripts, PowerShell, and CI pipelines.

## 1. Deterministic JSON & exit-code branching (Bash)

```bash
#!/usr/bin/env bash
set -euo pipefail

caliper audit \
  --train train.csv \
  --test test.csv \
  --group-col customer_id \
  --target-col churn \
  --no-timestamp \
  --json \
  -o audit.json

caliper verify release_bundle --keyring config/trusted-keys.json --json -o verify.json
caliper release check release_bundle --policy caliper.toml --keyring config/trusted-keys.json --json -o decision.json
```

## 2. Check specific statuses in PowerShell

```powershell
$ErrorActionPreference = "Stop"
caliper release check .\release_bundle --keyring .\config\trusted-keys.json --json | Out-File decision.json -Encoding utf8
$decisionExit = $LASTEXITCODE
if ($decisionExit -eq 4) { throw "Bundle integrity/signature verification failed!" }
if ($decisionExit -ne 0) { throw "Release gate rejected or inconclusive (exit $decisionExit)" }
```

## 3. Deterministic CI outputs

Pass `--no-timestamp` when caching build artifacts or comparing JSON diffs across reproducible runs so `generated_at` timestamps do not create noise. See [CI Release-Gate Tutorial](../tutorials/ci-release-gate.md) and [Exit Codes Reference](../reference/exit-codes.md).
