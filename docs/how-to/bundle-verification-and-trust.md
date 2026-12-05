# How to Verify Bundles and Configure Trust

Verify and gate release bundles offline before any deserialization runs.

## 1. Standalone offline verification (CI & serving startup)

```bash
caliper verify release_bundle --keyring config/trusted-keys.json --json
caliper release check release_bundle --policy caliper.toml --keyring config/trusted-keys.json --json
```

Only proceed to serving startup when both return exit code `0`.

## 2. Load the model safely in Python production code

Use `caliper.load_model()` against the **bundle directory** (not an unbundled `.joblib` path):

```python
import caliper

# Executes verification bounds, Ed25519 signature, and SHA-256 digest on exact captured bytes
model = caliper.load_model("release_bundle", keyring="config/trusted-keys.json")
preds = model.predict(X_serving)
```

`load_model()` captures `model.joblib` into memory during verification and passes `io.BytesIO(raw_bytes)` to `joblib.load()`, preventing verify-to-load TOCTOU disk swaps.

## 3. Legacy unbundled artifacts & unsigned testing

- Passing an unbundled `.joblib` path to `caliper.load_model()` fails closed with `BundleVerificationError` unless `trusted=True` is explicitly provided (intended only for verified local development files, emitting a runtime logger warning).
- Passing `--allow-unsigned` to `package` / `verify` (with `[release].require_signature = false`) verifies SHA-256 hashes without `manifest.sig`; reserve this for offline local experiments, not multi-host CI promotion.

See [Ed25519 Bundle Verification](../explanation/ed25519-bundles.md) and [Security Model Summary](../SECURITY_MODEL.md) for the exact `pickle`/provenance trust boundary.
