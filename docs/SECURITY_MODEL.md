# Security Model Summary

For the complete threat matrix, controls, and disclosure contacts, see [SECURITY.md](../SECURITY.md), [ADR-004](decisions/0004-hmac-signed-model-artifacts.md), and [ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md).

## Trust Boundaries at a Glance

1. **Bounded Tabular Ingestion (`src/caliper/io/`):** Enforces byte (`200 MB`), row (`1,000,000`), column (`200`), cell (`20,000,000`), and deep DataFrame RAM (`400 MB`) caps alongside `.xlsx` ZIP-bomb protection, XML DTD rejection, read-only SQLite authorizers, and CSV formula escaping.
2. **Release Bundle Verification (`src/caliper/bundle/`):**
   - `caliper package` writes an RFC 8785 canonical `manifest.json` signed offline with Ed25519 (`manifest.sig`). Private keys must live outside the bundle directory.
   - `caliper verify` enforces bounded file count/sizes and path containment, verifies `manifest.sig` against a pinned JSON keyring (`trusted-keys.json`, checking `key_id`, revocation, `not_before`/`not_after`), and checks SHA-256 hashes of every file while rejecting unlisted files. Failures exit with code `4`.
   - `caliper.load_model()` atomically reads `model.joblib` once into memory (`read_verified_artifact_bytes`), verifies bounds, Ed25519 signature, and SHA-256 hash against that exact in-memory buffer, and only then passes `io.BytesIO(raw_bytes)` to `joblib.load()`, eliminating TOCTOU verify-to-load file swaps.
   - Standalone unbundled `.joblib` files are refused by `load_model()` unless `trusted=True` is explicitly supplied.
3. **Local UI Convenience (`Models/`):** Symmetric HMAC-SHA256 signing (`Models/.model_signing_key`, `0o600`) provides single-host integrity only and is not a cross-host asymmetric trust mechanism.
4. **What Signatures Do Not Guarantee (`joblib`/Pickle Caveat):** `joblib` relies on `pickle`, which can execute arbitrary Python types during deserialization. A valid Ed25519 or HMAC signature guarantees **byte integrity and trusted-signer provenance at packaging time**, never split cleanliness, predictive accuracy, calibration quality, or harmless execution of arbitrary untrusted pickle payloads. See scikit-learn's model persistence guidance on `skops.io` and ONNX trade-offs before loading models from untrusted sources.
