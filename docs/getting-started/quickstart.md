# Quickstart: Audit, Evaluation & First Release Gate

Reach a failing-then-passing leakage audit, quantify split optimism gaps, and run a signed release check offline.

## 1. Run your first leakage audit (hero demo)

From a source checkout, run the deterministic UCI Oxford Parkinsons demonstration (`195` recordings across `32` repeated subjects):

```bash
python examples/hero_demo.py
```

Expected sequence:
1. Naive row-level `train_test_split` leaks subjects across partitions -> `caliper audit` exits **`1`** (`group_leakage` fails with `26` shared groups) while naive ROC-AUC looks artificially high (`0.982`).
2. Disjoint `GroupShuffleSplit` separates subjects -> `caliper audit` exits **`0`** and reveals realistic unseen-subject ROC-AUC (`0.804`).

## 2. Run your first cross-fitted evaluation and optimism check

```bash
# Measure how naive random splitting overstates ROC-AUC vs subject-grouped splits
caliper compare-splits \
  --data examples/data/parkinsons.csv \
  --target status \
  --group-col subject_id \
  --id-col name \
  --json

# Run deployment-matched grouped evaluation with policy bounds matching dataset size
caliper evaluate \
  --data examples/data/parkinsons.csv \
  --target status \
  --strategy group \
  --group-col subject_id \
  --id-col name \
  --model random_forest \
  --policy examples/ci_release_gate/caliper.toml \
  -o evaluation.json \
  --json
```

## 3. Package, sign, and verify your first release gate

Run the self-contained CI release-gate example (`caliper[security]` required):

```bash
python examples/ci_release_gate/run_release_gate.py
```

Or run the equivalent CLI sequence manually with your split CSVs, `model.joblib`, and a `[release]` policy:

```bash
# 1. Audit splits
caliper audit --train train.csv --test test.csv --group-col subject_id --target-col status --id-col name -o audit.json --json

# 2. Generate Ed25519 keypair outside the bundle directory
caliper keygen --key-id ci-key-1 --private-key keys/ci.pem --keyring trusted-keys.json

# 3. Assemble & sign bundle
caliper package --audit audit.json --evaluation evaluation.json --model model.joblib \
  --output-dir release_bundle --key keys/ci.pem --key-id ci-key-1

# 4. Verify integrity and enforce [release] policy
caliper verify release_bundle --keyring trusted-keys.json
caliper release check release_bundle --policy caliper.toml --keyring trusted-keys.json
```

Next steps: read [Leakage Detection Tutorial](../tutorials/leakage-detection.md) or [Configure Policy](../how-to/configure-policy.md).
