# Ed25519 Release Bundles & Single-Read Verification

`caliper.bundle` provides cross-host cryptographic integrity and signer provenance for promotion artifacts across CI build and serving environments ([ADR-009](../decisions/0009-ed25519-bundle-manifest-and-release-gate.md)).

## 1. Bundle anatomy

`caliper package` produces an immutable self-contained directory containing:
- `audit.json`, `evaluation.json`, optional `drift.json`, and optional `policy.toml` (when `--policy` is explicitly passed)
- `feature_schema.json`, `environment.json`, `model.joblib` (<= 100 MB), and versioned `model_card.json`
- `manifest.json` (`schema_version = "1.1"`, legacy `"1.0"` accepted on verify) formatted using canonical RFC 8785 deterministic JSON (`canonical_json_bytes`), recording exact byte lengths, SHA-256 digests, and `key_id`
- Detached `manifest.sig` Ed25519 signature over the exact `manifest.json` bytes

Private keys (`*.pem`) are never copied into bundles; `load_private_signing_key()` rejects private keys located inside the target output directory.

## 2. Strict fail-closed verification sequence

`verify_bundle()` and `read_verified_artifact_bytes()` enforce five ordered invariants before any `pickle` / `joblib` deserialization can run:

1. **Resource & filesystem containment:** Rejects bundles exceeding `MAX_BUNDLE_FILES = 64`, `MAX_BUNDLE_ENTRIES = 256`, `MAX_BUNDLE_FILE_BYTES = 100 MB`, `MAX_BUNDLE_TOTAL_BYTES = 200 MB`, symlinks, `..` traversal, or duplicate path entries.
2. **Canonical manifest parsing:** Rejects oversized (`> 5 MB`) or malformed manifests and requires exact match between `manifest.sig` and declared metadata.
3. **Asymmetric keyring check:** Verifies `manifest.sig` against the pinned `trusted-keys.json` entry matching `key_id`, enforcing `algorithm == "ed25519"`, `revoked == False`, and optional `not_before` / `not_after` UTC timestamps.
4. **Exhaustive digest verification:** Reads every listed file, asserts exact byte size and SHA-256 hash, and rejects any unlisted file present on disk.
5. **Single-read TOCTOU-free load (`load_model`):** Reads `model.joblib` into memory **once** during verification (`read_verified_artifact_bytes`) and deserializes directly from `io.BytesIO(raw_bytes)`, eliminating disk swaps between verification and loading.

## 3. Provenance vs. deserialization safety

As summarized in [Security Model Summary](../SECURITY_MODEL.md), Ed25519 guarantees byte integrity and trusted-signer identity, not harmless execution of arbitrary `pickle` opcodes if an attacker compromises a trusted signing key.
