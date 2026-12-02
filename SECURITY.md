# Security Policy

## 1. Supported Versions

| Version | Status |
| ------- | ------ |
| 2.2.x   | Supported |

## 2. Reporting a Vulnerability

If you discover a security vulnerability in Caliper:
1. Do not open a public issue.
2. Report it privately to the repository maintainer with reproduction steps, environment details, and affected version.

## 3. Threat Model & Trust Boundaries

- **Deployment:** Single-user workbench running on `127.0.0.1:8501` or in Docker as non-root `appuser`.
- **Untrusted inputs:** Datasets (`CSV`, `TSV`, `Parquet`, `Excel`, `XML`, `HTML`, `JSON`, `JSONL`, `SQLite`) and `.joblib` model bundles are treated as untrusted until validated.
- **Key confidentiality:** HMAC-SHA256 verification relies on OS permissions protecting `Models/.model_signing_key` (`0o600`). It proves local integrity under that key; it does not provide asymmetric cross-host trust.

```mermaid
flowchart TD
    subgraph Threats ["Threat Vectors"]
        T1["Path Traversal / Device Escape\n(.. / Absolute Paths / Windows ADS)"]
        T2["Model Deserialization RCE\n(Unsigned or Tampered .joblib)"]
        T3["XML External Entity (XXE) &\nDTD Expansion"]
        T4["Decompression Bomb\n(Oversized Archive / High Ratio)"]
        T5["CSV Formula Injection\n(=, +, -, @, Tab, CR)"]
        T6["Preprocessing Data Leakage\n(Global Scaling / Encoding)"]
    end

    subgraph Defenses ["Defensive Controls"]
        D1["resolve_dataset_path() + safe_stem()\n(is_relative_to Containment)"]
        D2["HMAC-SHA256 Signing & In-Memory Check\n(Reject Unsigned / Tampered .joblib)"]
        D3["_reject_dtd() Expat & Byte Scan\n(Abort on <!DOCTYPE / <!ENTITY)"]
        D4["_check_zip_bomb() Checks\n(100 MB Cap / >100:1 Ratio >50 MB)"]
        D5["sanitize_for_csv_export()\n(Prefix ' to Formula Tokens)"]
        D6["Pipeline & ColumnTransformer\n(Fit Strictly on Training Folds)"]
    end

    T1 --> D1
    T2 --> D2
    T3 --> D3
    T4 --> D4
    T5 --> D5
    T6 --> D6
```

## 4. Defensive Controls Matrix

| Threat Vector | Input Classes Defended | Enforcing Function | Covering Tests |
|---|---|---|---|
| **Path Traversal & Device Escapes** | `..` tokens, leading slashes, drive-relative paths, Windows ADS (`:`), reserved stems (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`). | [`utils/paths/resolution.py::resolve_dataset_path`](utils/paths/resolution.py)<br>[`utils/paths/security.py::safe_stem`](utils/paths/security.py) | `tests/test_security_boundaries.py`<br>`tests/test_core_pipeline.py` |
| **Pickle Deserialization RCE** | Unsigned `.joblib`, tampered bytes, forged `.joblib.sig`, mismatched `model_file`, or paths outside `Models/`. | [`utils/ml/persistence.py::load_trained_model`](utils/ml/persistence.py)<br>[`utils/model_security.py::verify_model_artifact_signature`](utils/model_security.py) | `tests/test_security_boundaries.py`<br>`tests/test_inference_script_generation.py` |
| **XXE & DTD Injection** | XML containing `<!DOCTYPE` or `<!ENTITY` (including UTF-16/UTF-32). | [`utils/markup_parsing.py::_reject_dtd`](utils/markup_parsing.py) | `tests/test_security_boundaries.py`<br>`tests/test_ingestion_parsers.py` |
| **ZIP Decompression Bomb** | `.xlsx` archives `> 100 MB` uncompressed or `> 100:1` ratio when uncompressed size `> 50 MB`. | [`utils/paths/security.py::_check_zip_bomb`](utils/paths/security.py) | `tests/test_ingestion_parsers.py` |
| **CSV Formula Injection** | String cells or headers starting with `=`, `+`, `-`, `@`, `\t`, or `\r` (unless valid numeric literals). | [`utils/frames.py::sanitize_for_csv_export`](utils/frames.py) | `tests/test_security_boundaries.py`<br>`tests/test_audit_regressions.py` |
| **Resource Exhaustion** | Uploads `> 200 MB` (`> 250 MB` / `> 20` files batch), `> 1,000,000` rows, `> 200` cols, `> 20,000,000` cells, DataFrames `> 400 MB` deep RAM. | [`utils/paths/readers.py::read_tabular`](utils/paths/readers.py)<br>[`utils/parsing/bounds.py`](utils/parsing/bounds.py)<br>[`utils/limits.py`](utils/limits.py) | `tests/test_security_boundaries.py`<br>`tests/test_ingestion_parsers.py` |

## 5. Implementation Details

- **Model deserialization boundary (`utils/ml/persistence.py`, `utils/model_security.py`):** `load_trained_model()` restricts paths to `MODELS_DIR` unless `trusted=True` is passed explicitly in tests. Signing keys (`32` bytes at `Models/.model_signing_key`) are initialized atomically with `O_CREAT | O_EXCL` (`0o600`). Verification reads artifact bytes into memory (`<= 100 MB`), checks `.joblib.sig` via `hmac.compare_digest`, and deserializes `io.BytesIO(content)` to prevent TOCTOU swaps.
- **Export & error redaction (`utils/frames.py`, `utils/theme.py`):** In-memory DataFrames stay unescaped so statistics are unaffected; `sanitize_for_csv_export()` escapes exports. `safe_error_boundary()` and `sanitize_error_message()` strip filesystem paths before rendering UI errors, and `.streamlit/config.toml` sets `showErrorDetails = false`.
