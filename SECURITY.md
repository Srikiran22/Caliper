# Security policy

## 1. Supported versions

| Version | Status |
|---|---|
| `3.0.x` | Supported |
| `< 3.0.0` | Unsupported |

## 2. Reporting a vulnerability

Report suspected vulnerabilities privately via [GitHub Private Vulnerability Reporting](https://github.com/Srikiran22/Caliper/security/advisories/new) or `v.srikiran2006@gmail.com` (do not open public issues). Include reproduction steps, environment details, and affected version. Reports are acknowledged within 5 business days.

## 3. Trust boundaries

Caliper runs locally (`127.0.0.1:8501` or Docker non-root `appuser`). Datasets (`CSV`, `TSV`, `Parquet`, `Excel`, `XML`, `HTML`, `JSON`, `JSONL`, `SQLite`) and `.joblib` artifacts are untrusted until verified:

- **Ed25519 release bundles (`src/caliper/bundle/`):** `caliper.load_model()` reads `model.joblib` once into memory, verifies size bounds, canonical RFC 8785 manifest bytes, Ed25519 `manifest.sig` against an external pinned `trusted-keys.json` keyring, and SHA-256 digests, then loads from `io.BytesIO(raw_bytes)` to prevent TOCTOU swaps (failures exit `4`).
- **Local UI signing (`Models/`):** `HMAC-SHA256` sidecars (`.joblib.sig`) keyed by `Models/.model_signing_key` (`0o600`, written via private temp file + `fsync` + `os.link` with `O_CREAT | O_EXCL` fallback) provide single-host integrity only, not cross-host provenance.
- **Pickle caveat:** Signatures verify byte integrity and signer identity, never arbitrary Python code safety inside `pickle`/`joblib` payloads or model quality.
- **Error hygiene:** In-memory DataFrames stay unescaped for exact math (`sanitize_for_csv_export()` escapes exports on write). `sanitize_error_message()` strips filesystem paths, and `.streamlit/config.toml` sets `showErrorDetails = false`.

## 4. Controls matrix

| Threat vector | Enforcement | Primary implementation | Verification |
|---|---|---|---|
| Bundle tampering, key spoofing, TOCTOU swap | Bounds, pinned keyring (`key_id`/revocation/window), in-memory Ed25519 + SHA-256 verification | [`bundle/verify.py`](src/caliper/bundle/verify.py), [`bundle/loader.py`](src/caliper/bundle/loader.py), [`bundle/signing.py`](src/caliper/bundle/signing.py) | `tests/test_release_bundle.py` |
| Local `.joblib` tampering / path escape | `MODELS_DIR` containment, `<= 100 MB`, `hmac.compare_digest` before `BytesIO` load | [`persistence.py`](workbench/security/persistence.py), [`model_signing.py`](workbench/security/model_signing.py) | `tests/test_model_security_boundaries.py` |
| Path traversal & Windows device escapes | `resolve_dataset_path()`, `is_relative_to`, `safe_stem()`, reserved-name & ADS blocks | [`paths.py`](workbench/config/paths.py), [`upload_guards.py`](workbench/security/upload_guards.py) | `tests/test_path_and_sqlite_isolation.py` |
| XML XXE / DTD & `.xlsx` ZIP bombs | Expat + UTF-8/16/32 byte DTD rejection; `100 MB` cap & `100:1` ratio check (`>= 50 MB`) | [`markup.py`](workbench/data/markup.py), [`io/security.py`](src/caliper/io/security.py), [`upload_guards.py`](workbench/security/upload_guards.py) | `tests/test_parser_bounds.py` |
| CSV formula injection | Prefix `'` on string cells/headers starting with `=`, `+`, `-`, `@`, `\t`, `\r` (non-numeric) | [`frames.py`](src/caliper/io/frames.py) | `tests/test_workbench_pdf_and_security.py` |
| Resource exhaustion & unsafe SQLite | `200 MB` file / `1M` rows / `200` cols / `20M` cells / `400 MB` RAM; read-only authorizer | [`caliper/io/limits.py`](src/caliper/io/limits.py), [`readers.py`](workbench/data/readers.py) | `tests/test_path_and_sqlite_isolation.py` |
| Preprocessing data leakage | `Pipeline` + `ColumnTransformer` fitted solely on training folds | `workbench/ml/`, `caliper/evaluation/` | `tests/test_ml_and_drift.py` |
