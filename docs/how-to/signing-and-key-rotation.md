# How to Handle Ed25519 Signing and Key Rotation

Release bundle signing requires `caliper[security]` (`cryptography>=42.0.0`). Never co-locate private PEM keys inside bundle artifacts or version control.

## 1. Provision a new signing key with validity bounds

```bash
caliper keygen \
  --key-id ci-key-2026-q1 \
  --private-key /secure/keys/ci-q1.pem \
  --keyring config/trusted-keys.json \
  --not-before 2026-01-01T00:00:00Z \
  --not-after 2026-07-01T00:00:00Z
```

Store `/secure/keys/ci-q1.pem` in your CI secret manager (`CALIPER_SIGNING_PRIVATE_KEY` or `CALIPER_SIGNING_PRIVATE_KEY_PATH`) and commit only `config/trusted-keys.json` (which contains base64 raw Ed25519 public keys).

## 2. Rotate to a new key with overlap window

1. Generate the successor keypair (`ci-key-2026-q2`) pointing to the **same** `config/trusted-keys.json`. `add_key_to_keyring` appends or updates by `key_id` without removing `ci-key-2026-q1`, allowing older active release bundles to continue verifying cleanly during migration.
2. Update CI secrets to sign newly built bundles with `ci-key-2026-q2`.
3. Once all older bundles are retired, mark `ci-key-2026-q1` as `"revoked": true` inside `config/trusted-keys.json`.

## 3. Emergency key revocation

Set `"revoked": true` on the compromised `key_id` in `config/trusted-keys.json`:

```json
{
  "schema_version": "1.0",
  "keys": [
    {
      "key_id": "ci-key-2026-q1",
      "algorithm": "ed25519",
      "public_key": "...",
      "revoked": true
    }
  ]
}
```

Any call to `caliper verify`, `caliper release check`, or `caliper.load_model()` immediately rejects bundles signed by revoked or expired keys with exit code `4` (`BundleVerificationError`).
