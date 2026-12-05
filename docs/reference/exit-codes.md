# Exit Codes Reference

All `caliper` CLI commands map failures and verification decisions to deterministic process exit codes for CI pipelines.

| Exit Code | Decision / Category | Returned By | Meaning & Typical Trigger |
|---:|---|---|---|
| `0` | `APPROVED` / Pass | All commands | Every enforced check passed (or emitted non-blocking `WARN`s when warning promotion / `fail_on_warning` is disabled). |
| `1` | `REJECTED` or `INCONCLUSIVE` | `audit`, `evaluate`, `compare-splits`, `drift`, `release check` | A validation gate failed (e.g. shared `group_col`, temporal lookahead, holdout floor missed, `fail_on_warning=true`), drift failed (`fail_on_drift=true` or `critical_features`), `< 2` completed paired repeats in `compare-splits`, or a required check in `release check` was missing/`SKIPPED`/`ERROR` (unless `inconclusive_exit_code` overrides `release check`). |
| `2` | Invalid Input / Configuration | All commands + `caliper-ui` | Unreadable or missing input file, exceeded `caliper.io` limits (`ValueError`), malformed `caliper.toml` section/key/value, missing required column, or missing optional extra (`caliper[data]`, `caliper[security]`, `caliper[ui]`, or missing `app.py` for `caliper-ui`). |
| `3` | Unexpected Runtime Error | `audit`, `evaluate`, `compare-splits`, `drift`, `keygen`, `package`, `verify`, `release check` | Unhandled internal error or internal check returning `CheckStatus.ERROR`. Re-run with `--debug` to inspect the full traceback. |
| `4` | Cryptographic / Bundle Integrity Failure | `verify`, `release check` | Bundle file count or byte ceiling exceeded, path traversal/symlink detected, missing/malformed `manifest.json` or `manifest.sig`, unlisted bundle file, SHA-256 mismatch, revoked/expired/unknown keyring `key_id`, or unsigned bundle when `require_signature=true` (also configurable for `inconclusive_exit_code = 4`). |
