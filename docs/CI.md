# CI/CD Integration Guide

Run Caliper inside GitHub Actions or local pre-commit hooks to fail pull requests automatically on data leakage or failed release gates and archive deterministic JSON reports.

## GitHub Actions example (`caliper audit`)

```yaml
name: Caliper Split Gate

on:
  pull_request:

jobs:
  caliper-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install headless Caliper
        run: pip install .
      - name: Audit train/test split
        run: |
          caliper audit \
            --train data/train.csv \
            --test data/test.csv \
            --group-col subject_id \
            --target-col status \
            --policy caliper.toml \
            --json \
            --output artifacts/audit.json
      - name: Upload Caliper audit artifact
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: caliper-audit-report
          path: artifacts/audit.json
```

## Pre-push / local quality gate

Caliper includes ready-to-run gate scripts:

```bash
./scripts/check_gate.sh
```

On Windows PowerShell:

```powershell
.\scripts\check_gate.ps1
```
