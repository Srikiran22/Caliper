# Security Model Summary

See [SECURITY.md](../SECURITY.md), [ADR-004](decisions/0004-hmac-signed-model-artifacts.md), and [ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md) for the full threat matrix.

1. **Bounded Ingestion (`src/caliper/io/`):** Enforces `200 MB` upload, `1,000,000` rows, `200` cols, `20,000,000` cells, and `400 MB` deep RAM caps, plus `.xlsx` ZIP-bomb checks, XML DTD rejection, read-only SQLite queries, and CSV formula escaping.
2. **Release Bundles (`src/caliper/bundle/`):** `caliper package` writes a canonical RFC 8785 `manifest.json` signed offline with Ed25519 (`manifest.sig`; private keys kept outside the bundle). `caliper verify` enforces file bounds, path containment, `trusted-keys.json` checks, and SHA-256 digests (`exit 4` on failure). `caliper.load_model()` verifies bytes in memory before `joblib.load(io.BytesIO(...))` and blocks unbundled `.joblib` files unless `trusted=True`.
3. **Local UI Signing (`Models/`):** Symmetric `HMAC-SHA256` (`Models/.model_signing_key`, `0o600`) provides single-host convenience integrity only.
4. **Pickle Scope:** Signatures establish byte integrity and signer identity—not split cleanliness, accuracy, or sandboxed execution of arbitrary untrusted pickle types.
