# ADR-004: HMAC-SHA256 signing boundary for joblib model files

## Status
Accepted

## Date
2026-11-11

## Context
Scikit-learn models saved with `joblib` rely on Python `pickle`, which runs arbitrary opcodes during deserialization. Loading external or altered `.joblib` files from `Models/` risks arbitrary code execution.

## Decision
Add cryptographic integrity checks and path containment around model persistence (`workbench/security/model_signing.py`, `workbench/ml/`):
1. Sanitize names with `safe_stem()` and verify `Path.is_relative_to(MODELS_DIR)`, rejecting `..`, drive-relative paths, Windows ADS (`:`), and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`).
2. Reject files larger than `MAX_MODEL_FILE_SIZE = 100 MB` before deserializing.
3. Read or create a 32-byte key at `Models/.model_signing_key` with `os.open(..., os.O_CREAT | O_EXCL | O_WRONLY, 0o600)` so concurrent workers settle on one key without overwrite races.
4. Write a `.joblib.sig` JSON sidecar in `save_trained_model()`, read the bytes into memory, verify with `hmac.compare_digest`, and pass `io.BytesIO(content)` to `joblib.load()` to avoid TOCTOU file swaps.
5. Include the same HMAC verification in scripts emitted by `generate_standalone_inference_code()`, failing closed unless `--allow-unverified-model` is passed explicitly.

## Alternatives considered

### Plain `joblib.dump` and `joblib.load`
Skipping sidecars and key setup is simpler, but executes arbitrary pickle opcodes on altered or untrusted `.joblib` files. Rejected as unsafe.

### `skops` or ONNX-only serialization
Alternative formats avoid pickle for supported estimators, yet cannot serialize arbitrary `Pipeline`, `ColumnTransformer`, and custom metadata dicts uniformly without translation gaps or extra runtime dependencies. Signed `joblib` keeps identical pipelines across training, UI scoring, and CLI export.

## Consequences
- Unsigned, tampered, relocated, or renamed `.joblib` files raise `ValueError` before `joblib.load()` executes (unless `trusted=True` is passed in internal tests).
- HMAC-SHA256 proves local integrity while `Models/.model_signing_key` (`0o600`) stays readable only by the host user; it does not provide cross-host asymmetric verification or key rotation.

## Verification
- Modules: [workbench/security/model_signing.py](../../workbench/security/model_signing.py), [workbench/security/persistence.py](../../workbench/security/persistence.py), [workbench/ml/export.py](../../workbench/ml/export.py)
- Tests: [tests/test_model_security_boundaries.py](../../tests/test_model_security_boundaries.py), [tests/test_inference_script_generation.py](../../tests/test_inference_script_generation.py), [tests/test_ml_and_drift.py](../../tests/test_ml_and_drift.py)
