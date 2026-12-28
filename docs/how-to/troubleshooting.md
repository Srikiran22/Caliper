# Troubleshooting Common Failures

Diagnose recurring CLI, evaluation, bundle verification, and launcher issues quickly.

| Symptom / Exit Code | Likely Cause | Fix |
|---|---|---|
| **Exit `2`:** `MissingOptionalDependencyError` on Parquet/Excel or Ed25519 | Minimal `caliper` install lacks `[data]` or `[security]` extra. | Install `pip install "caliper[data]"` (PyArrow/openpyxl/xlrd) or `pip install "caliper[security]"` (`cryptography`). |
| **Exit `2`:** `policy ... Unknown section/key` | Typo or obsolete key in `caliper.toml`. | Check exact key spelling in [Configuration Reference](../reference/configuration.md). |
| **Exit `2` on `caliper-ui`:** `app.py` not found | Invoked `caliper-ui` from outside a source checkout without `CALIPER_APP_PATH`. | `cd` into your Caliper repository root or set `CALIPER_APP_PATH=/path/to/app.py`. |
| **Exit `1` (`INCONCLUSIVE`) on `compare-splits`** | Fewer than 2 repeats produced valid two-class / finite regression scores. | Increase `--repeats`, ensure dataset has enough distinct groups (`group_col`), or widen `--test-size`. |
| **`calibration` returns `SKIPPED`** | Binary training fold positives fell below `[evaluation].min_calibration_positives` (`50`). | Collect more data, reduce `n_splits`, or lower `min_calibration_positives` appropriately for small datasets. |
| **`caliper release check` returns `INCONCLUSIVE`** | Required check (for example `group_leakage` or `calibration`) was missing or `SKIPPED` in bundle evidence. | Supply missing split flags (`--group-col`) during `audit`/`evaluate` or tailor `[release].required_checks`. |
| **Exit `4` on `verify` / `release check`** | Tampered bundle file, unlisted file in bundle directory, missing/revoked/expired key in `trusted-keys.json`, or `manifest.sig` mismatch. | Re-package unmodified artifacts with an active key registered in `--keyring`, and ensure no temporary/extra files sit in the bundle directory. |
| **`target_proxy` emits `WARN` on legitimate feature** | High univariate association between feature and target (or missingness pattern). | Verify the feature is available at prediction time; promote to `FAIL` only via `[audit].promote_warnings = ["target_proxy"]` or exclude known post-outcome columns in `[features].forbidden_columns`. |
| **Debug internal tracebacks (Exit `3`)** | Unexpected internal error. | Re-run the exact CLI command with `--debug` to view the full Python traceback. |
| **`release_decision.json` created unexpectedly in CWD** | `caliper release check` writes `release_decision.json` in the working directory when `--output` is omitted. | Pass `--output /path/to/decision.json` (or `--output $env:TEMP\decision.json` on Windows PowerShell) to control the artifact path. |
