# Security Model Summary

For the complete threat matrix, controls, and disclosure contacts, see [SECURITY.md](../SECURITY.md), [ADR-004](decisions/0004-hmac-signed-model-artifacts.md), and [ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md).

## Trust Boundaries at a Glance

1. **Bounded Tabular Ingestion (`src/caliper/io/`):** Enforces byte (`200 MB`), row (`1,000,000`), column (`200`), cell (`20,000,000`), and deep DataFrame RAM (`400 MB`) caps alongside `.xlsx` ZIP-bomb protection, XML DTD rejection, read-only SQLite authorizers, and CSV formula escaping.
2. **Release Bundle Verification (`src/caliper/bundle/`):**
   - `caliper package` writes an RFC 8785 canonical `manifest.json` signed offline with Ed25519 (`manifest.sig`). Private keys must live outside the bundle directory.
   - `caliper verify` and `caliper.load_model()` enforce bounded file count/sizes and path containment, verify `manifest.sig` against a pinned JSON keyring (`trusted-keys.json`, checking `key_id`, revocation, `not_before`/`not_after`), and check SHA-256 hashes of every file **before** any `joblib.load()` deserialization. Failures exit with code `4`.
   - Standalone unbundled `.joblib` files are refused by `load_model()` unless `trusted=True` is explicitly supplied.
3. **Local UI Convenience (`Models/`):** Symmetric HMAC-SHA256 signing (`Models/.model_signing_key`, `0o600`) provides single-host integrity only and is not a cross-host asymmetric trust mechanism.
4. **What Signatures Do Not Guarantee:** A valid signature guarantees byte integrity and key provenance at packaging time—not split cleanliness, predictive accuracy, calibration quality, or safe execution of arbitrary untrusted pickle payloads.
