# Tutorial: Bundle Signing and Verification

This tutorial walks through creating a standalone Ed25519 keypair, assembling a verifiable release bundle, testing fail-closed tamper rejection (exit code `4`), and deserializing safely with `caliper.load_model()`.

**Prerequisites:** `pip install ".[security]"` (`cryptography`).

## 1. Generate keys strictly outside the bundle

```bash
caliper keygen \
  --key-id release-key-2026 \
  --private-key keys/release.pem \
  --keyring trusted-keys.json \
  --not-before 2026-01-01T00:00:00Z \
  --not-after 2027-01-01T00:00:00Z
```

Keep `keys/release.pem` in your CI secret store or HSM/KMS boundary. Ship only `trusted-keys.json` (public key material) to verifiers. Caliper refuses to package if the private key resides inside the output bundle directory.

## 2. Package evidence + trained model

```bash
caliper package \
  --audit audit.json \
  --evaluation evaluation.json \
  --drift drift.json \
  --model model.joblib \
  --output-dir release_bundle \
  --key keys/release.pem \
  --key-id release-key-2026
```

`release_bundle/` now contains `audit.json`, `evaluation.json`, optional `drift.json` and `policy.toml`, `feature_schema.json`, `environment.json`, `model.joblib`, `model_card.json`, RFC 8785 canonical `manifest.json`, and detached `manifest.sig`.

## 3. Verify and load safely in Python

```python
import caliper

# Offline verification (bound checks -> Ed25519 signature -> SHA-256 digests)
verify_report = caliper.verify_bundle("release_bundle", keyring_path="trusted-keys.json")
assert verify_report.passed

# Enforces [release] policy before approving
decision = caliper.release_check("release_bundle", keyring="trusted-keys.json")
print(decision.decision, decision.exit_code)  # APPROVED 0 (or REJECTED/INCONCLUSIVE)

# Single-read TOCTOU-free load from exact verified bytes in memory
model = caliper.load_model("release_bundle", keyring="trusted-keys.json")
```

If any byte of `model.joblib` or `audit.json` is modified, `caliper verify` and `caliper.load_model()` fail closed with `BundleVerificationError` / CLI exit code `4` before `joblib.load()` is ever reached. See `examples/drift_and_bundle_workflow.py` for an executable demonstration.
