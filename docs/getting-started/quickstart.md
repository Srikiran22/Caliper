# Quickstart: Audit, Evaluation & First Release Gate

Run an audit, measure split optimism, and execute a signed release check offline.

## 1. Leakage audit (`hero_demo.py`)

Runs deterministically against UCI Oxford Parkinsons (`195` recordings, `32` subjects):

```bash
python examples/hero_demo.py
```

1. Naive `train_test_split` leaks 26 subjects -> `caliper audit` exits `1` (`group_leakage` fails; naive ROC-AUC `0.982`).
2. `GroupShuffleSplit` separates subjects -> `caliper audit` exits `0` (ROC-AUC `0.804`).

## 2. Optimism gap & grouped evaluation

```bash
# Quantify optimism gap (naive - safe) across subject-grouped splits
caliper compare-splits \
  --data examples/data/parkinsons.csv \
  --target status \
  --group-col subject_id \
  --id-col name \
  --json

# Run deployment-matched grouped evaluation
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

## 3. Package, sign, and release check

Run the automated end-to-end gate (`caliper[security]` required):

```bash
python examples/ci_release_gate/run_release_gate.py
```

Or step by step with your split CSVs, `model.joblib`, and `caliper.toml`:

```bash
caliper audit --train train.csv --test test.csv --group-col subject_id --target-col status --id-col name -o audit.json --json
caliper keygen --key-id ci-key-1 --private-key keys/ci.pem --keyring trusted-keys.json
caliper package --audit audit.json --evaluation evaluation.json --model model.joblib \
  --output-dir release_bundle --key keys/ci.pem --key-id ci-key-1
caliper verify release_bundle --keyring trusted-keys.json
caliper release check release_bundle --policy caliper.toml --keyring trusted-keys.json
```

Next: [Leakage Detection Tutorial](../tutorials/leakage-detection.md) or [Configure Policy](../how-to/configure-policy.md).
