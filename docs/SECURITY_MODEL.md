# Security Model Summary

Caliper treats datasets, uploaded archives, serialized models, and bundle directories as untrusted until validated. See [SECURITY.md](../SECURITY.md), [ADR-004](decisions/0004-hmac-signed-model-artifacts.md), [ADR-005](decisions/0005-bounded-ingestion-and-memory-ceilings.md), and [ADR-009](decisions/0009-ed25519-bundle-manifest-and-release-gate.md) for the complete threat matrix.

| Layer | Boundary | Primary Controls |
|---|---|---|
| **Bounded Ingestion** (`src/caliper/io/`) | Untrusted CSV, TSV, JSON/L, Parquet, XLSX, XML, HTML, SQLite | `200 MB` upload, `1,000,000` rows, `200` cols, `20,000,000` cells, `400 MB` deep RAM cap; `.xlsx` ZIP-bomb check (`100:1` ratio at `>= 50 MB`, `100 MB` uncompressed); XML DTD rejection; read-only SQLite authorizer; CSV formula escaping on export |
| **Release Bundles** (`src/caliper/bundle/`) | Cross-host CI build to serving verification | Canonical RFC 8785 `manifest.json` (`schema_version = "1.1"`), detached Ed25519 `manifest.sig` (external keys, never inside bundle), duplicate-key rejection in keyrings, `MAX_BUNDLE_FILES = 64` / `MAX_BUNDLE_ENTRIES = 256` / `100 MB` per file / `200 MB` total, in-memory single-read verification before `joblib.load(io.BytesIO(...))` (`exit 4` on failure) |
| **Local UI Signing** (`Models/`) | Single-host Workbench convenience persistence | Symmetric `HMAC-SHA256` sidecars (`.joblib.sig`) keyed by `Models/.model_signing_key` (`0o600`, temp file + `fsync` + `os.link` with `O_CREAT \| O_EXCL` fallback) |
| **Deserialization Scope** | Pickle / `joblib` execution | Signatures establish **byte integrity and signer identity**—not split cleanliness, model accuracy, or sandboxed execution of arbitrary untrusted pickle opcodes |
