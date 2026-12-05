# Security policy

## 1. Supported versions

| Version | Status |
| ------- | ------ |
| `3.0.x` | Supported |
| `< 3.0.0` | Unsupported |

## 2. Reporting a vulnerability

Do not open a public GitHub issue for security vulnerabilities. Report suspected vulnerabilities privately through [GitHub Private Vulnerability Reporting](https://github.com/Srikiran22/Caliper/security/advisories/new) (or by emailing `v.srikiran2006@gmail.com`) with reproduction steps, environment details, and the affected version. Reports are acknowledged within 5 business days.

## 3. Threat model and trust boundaries

Caliper runs as a single-user app on `127.0.0.1:8501` or in Docker as non-root `appuser`.

Datasets (`CSV`, `TSV`, `Parquet`, `Excel`, `XML`, `HTML`, `JSON`, `JSONL`, `SQLite`) and `.joblib` model files are treated as untrusted until checked.

- **Local UI workflow (`Models/`):** HMAC-SHA256 verification relies on OS file permissions protecting `Models/.model_signing_key` (`0o600`). This path is a **local integrity convenience only** and proves integrity solely under the host key, not cross-host trust.
- **Release bundles (`src/caliper/bundle/`):** `caliper package`, `caliper verify`, `caliper release check`, and `caliper.load_model()` use RFC 8785 canonical JSON manifests verified by **Ed25519 signatures** against an explicit public keyring (`trusted-keys.json` with `key_id`, optional validity window, and revocation flags). `load_model()` reads `model.joblib` once into memory, verifies bounds, Ed25519 signature, and SHA-256 digests on that exact buffer, and passes `io.BytesIO(raw_bytes)` to `joblib.load()` (eliminating verify-to-load TOCTOU races). Failures exit with code `4`.
- **What signatures do and do not prove:** `joblib` uses `pickle`, which can execute arbitrary Python code during deserialization. A valid signature establishes **byte integrity and trusted-signer provenance**, not split cleanliness, calibration quality, or harmless execution of untrusted pickle objects.

```mermaid
flowchart TD
    subgraph Threats ["Threat Vectors"]
        T1["Path traversal / device escape\n(.. / absolute paths / Windows ADS)"]
        T2["Model deserialization RCE\n(Unsigned or tampered .joblib)"]
        T3["XML External Entity (XXE) &\nDTD expansion"]
        T4["Decompression bomb\n(Oversized archive / high ratio)"]
        T5["CSV formula injection\n(=, +, -, @, Tab, CR)"]
        T6["Preprocessing data leakage\n(Global scaling / encoding)"]
    end

    subgraph Defenses ["Defensive Controls"]
        D1["resolve_dataset_path() + safe_stem()\n(is_relative_to containment)"]
        D2["HMAC-SHA256 signing & in-memory check\n(Reject unsigned / tampered .joblib)"]
        D3["_reject_dtd() Expat & byte scan\n(Abort on <!DOCTYPE / <!ENTITY)"]
        D4["_check_zip_bomb() checks\n(100 MB cap / >100:1 ratio >50 MB)"]
        D5["sanitize_for_csv_export()\n(Prefix ' to formula tokens)"]
        D6["Pipeline & ColumnTransformer\n(Fit strictly on training folds)"]
    end

    T1 --> D1
    T2 --> D2
    T3 --> D3
    T4 --> D4
    T5 --> D5
    T6 --> D6
```

## 4. Controls matrix

| Threat vector | Input classes defended | Enforcing function | Covering tests |
|---|---|---|---|
| Release bundle tampering, key spoofing, & TOCTOU swap | Unsigned or tampered bundles, unlisted/escaped files, revoked/expired keys, verify-to-load file swaps | [`src/caliper/bundle/verify.py::read_verified_artifact_bytes`](src/caliper/bundle/verify.py)<br>[`src/caliper/bundle/loader.py::load_model`](src/caliper/bundle/loader.py)<br>[`src/caliper/bundle/signing.py`](src/caliper/bundle/signing.py) | `tests/test_release_bundle.py` |
| Path traversal and device escapes | `..` tokens, leading slashes, drive-relative paths, Windows ADS (`:`), reserved stems (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`) | [`workbench/config/paths.py::resolve_dataset_path`](workbench/config/paths.py)<br>[`workbench/security/upload_guards.py::safe_stem`](workbench/security/upload_guards.py) | `tests/test_path_and_sqlite_isolation.py`<br>`tests/test_workbench_pdf_and_security.py` |
| Pickle deserialization RCE | Unsigned `.joblib`, tampered bytes, forged `.joblib.sig`, mismatched `model_file`, or paths outside `Models/` | [`workbench/security/persistence.py::load_trained_model`](workbench/security/persistence.py)<br>[`workbench/security/model_signing.py::verify_model_artifact_signature`](workbench/security/model_signing.py) | `tests/test_model_security_boundaries.py`<br>`tests/test_inference_script_generation.py` |
| XXE and DTD injection | XML containing `<!DOCTYPE` or `<!ENTITY` (including UTF-16 and UTF-32) | [`workbench/data/markup.py::_reject_dtd`](workbench/data/markup.py) | `tests/test_workbench_pdf_and_security.py`<br>`tests/test_parser_bounds.py` |
| ZIP decompression bomb | `.xlsx` archives over `100 MB` uncompressed or over `100:1` ratio above `50 MB` | [`workbench/security/upload_guards.py::_check_zip_bomb`](workbench/security/upload_guards.py) | `tests/test_parser_bounds.py` |
| CSV formula injection | String cells or headers starting with `=`, `+`, `-`, `@`, `\t`, or `\r` (unless valid numeric literals) | [`src/caliper/io/frames.py::sanitize_for_csv_export`](src/caliper/io/frames.py) | `tests/test_path_and_sqlite_isolation.py`<br>`tests/test_workbench_pdf_and_security.py` |
| Resource exhaustion | Uploads over `200 MB` (`> 250 MB` or `> 20` files per batch), `> 1,000,000` rows, `> 200` cols, `> 20,000,000` cells, DataFrames `> 400 MB` deep RAM | [`workbench/data/readers.py::read_tabular`](workbench/data/readers.py)<br>[`src/caliper/io/bounds.py`](src/caliper/io/bounds.py)<br>[`src/caliper/io/limits.py`](src/caliper/io/limits.py) | `tests/test_path_and_sqlite_isolation.py`<br>`tests/test_parser_bounds.py` |
| Arbitrary SQLite writes / `ATTACH` / `PRAGMA` | Uploaded `.db`, `.sqlite`, `.sqlite3` databases and user SQL queries | [`workbench/data/readers.py::read_sqlite_query`](workbench/data/readers.py)<br>[`pages/upload.py`](pages/upload.py) | `tests/test_path_and_sqlite_isolation.py` |

## 5. Implementation details

In `workbench/security/persistence.py` and `workbench/security/model_signing.py`, `load_trained_model()` restricts paths to `MODELS_DIR` unless `trusted=True` is passed explicitly in tests. Signing keys (`32` bytes at `Models/.model_signing_key`) are created atomically with `O_CREAT | O_EXCL` (`0o600`). Verification reads artifact bytes into memory (`<= 100 MB`), checks `.joblib.sig` with `hmac.compare_digest`, and deserializes `io.BytesIO(content)` to prevent TOCTOU file swaps.

In `src/caliper/io/frames.py` and `workbench/ui/theme.py`, in-memory DataFrames stay unescaped so numerical calculations remain exact, and `sanitize_for_csv_export()` escapes exports on write. `sanitize_error_message()` strips filesystem paths before showing UI errors, and `.streamlit/config.toml` sets `showErrorDetails = false`.
