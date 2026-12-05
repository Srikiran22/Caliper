# ADR-009: Ed25519 signed release manifests, RFC 8785 digests, and joblib serialization policy

## Status
Accepted (extends [ADR-004](0004-hmac-signed-model-artifacts.md))

## Date
2026-12-05

## Context
[ADR-004](0004-hmac-signed-model-artifacts.md) added symmetric HMAC-SHA256 signing for local `Models/` artifacts using `Models/.model_signing_key`. While sufficient for single-host tamper detection, symmetric HMAC cannot verify provenance across machines or CI/production boundaries without distributing the signing secret. Additionally, a release decision depends not only on the model binary, but on all accompanying audit, evaluation, calibration, drift, schema, and policy evidence.

Regarding artifact serialization, the environment does not bundle `skops` in core dependencies or `[security]`, and [ADR-004](0004-hmac-signed-model-artifacts.md) noted translation gaps for custom estimator pipelines and `ColumnTransformer` configurations without auto-trusting arbitrary types.

## Decision
1. **Signed release bundle (`src/caliper/bundle/`):** `caliper package` writes a self-contained directory containing `model.joblib`, `feature_schema.json`, `model_card.json`, `audit.json`, `evaluation.json`, optional `drift.json`, `policy.toml`, `environment.json`, an RFC 8785 canonical `manifest.json` (`canonical_json_bytes`, SHA-256 digests and exact file sizes), and a detached Ed25519 `manifest.sig`.
2. **Asymmetric keyring verification (`caliper verify`, `caliper.load_model`):** Ed25519 signing keys (`cryptography` in `[security]` extra) live outside the bundle directory and outside `Models/`. Verification executes strictly before any deserialization: (1) enforce file count, size, total bytes, symlink, and path-containment limits; (2) verify `manifest.sig` against a pinned JSON keyring (`key_id`, revocation flag, optional `not_before`/`not_after`); (3) verify exact byte lengths and SHA-256 hashes of every file in `manifest.json` while rejecting unlisted files; (4) `load_model()` reads `model.joblib` once into memory (`read_verified_artifact_bytes`), verifies its digest against the verified manifest in that single pass, and passes `io.BytesIO(raw_bytes)` to `joblib.load()` without re-opening disk files (eliminating verify-to-load TOCTOU). Verification failures exit `4`.
3. **Serialization format status:** Keep `joblib` as a trusted-source format gated by Ed25519 manifest verification (or explicit `trusted=True` with a warning for legacy standalone `.joblib` files). Because `joblib` uses `pickle`, a valid Ed25519 signature proves byte integrity and trusted-signer provenance—not harmless deserialization of untrusted pickle types (`skops.io` or ONNX may be considered separately in future work if user demand warrants it). Do not auto-trust arbitrary pickle or `skops` types.
4. **Release gate (`caliper release check`, `src/caliper/release.py`):** Evaluates `[release]` policy over verified bundle evidence and outputs `APPROVED` (exit `0`), `REJECTED` (exit `1` on failed checks or `4` on verification failure), or `INCONCLUSIVE` (exit `1` by default when required evidence is missing or `SKIPPED`).
5. **Local HMAC convenience:** Retain `workbench/security/model_signing.py` HMAC-SHA256 signing strictly as local single-host integrity convenience for the Streamlit workbench.

## Consequences
- Any 1-byte modification anywhere in a bundle aborts in `verify_bundle()` with exit code `4` before `joblib.load()` is ever reached.
- A bundle verifies offline using only the public keyring (`trusted-keys.json`).
- Key distribution and rotation of trusted public keys in CI/production remains the caller's responsibility.

## Verification
- Modules: [src/caliper/bundle/](../../src/caliper/bundle/__init__.py), [src/caliper/release.py](../../src/caliper/release.py)
- Tests: [tests/test_release_bundle.py](../../tests/test_release_bundle.py)
