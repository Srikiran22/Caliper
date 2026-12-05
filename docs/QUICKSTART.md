# Caliper Quickstart (5-Minute Walkthrough)

Reach a failing-then-passing leakage audit, quantify split optimism gaps, and run a signed release check in under five minutes.

## 1. Install

Headless CLI (CSV/TSV/JSON/JSONL only):

```bash
pip install -e .
```

Full toolchain with Ed25519 signing, Parquet/Excel support, and Streamlit UI:

```bash
pip install -e ".[all]"
```

## 2. Fail then pass on real UCI Parkinsons data

```bash
python examples/hero_demo.py
```

Or run the CLI commands directly:

```bash
# Measure how much naive random splitting overstates ROC-AUC vs subject-grouped splits
caliper compare-splits --data examples/data/parkinsons.csv --target status --group-col subject_id --id-col name
```

## 3. Audit, evaluate, package, and gate a model

```bash
# 1. Audit splits
caliper audit --train train.csv --test test.csv --group-col subject_id --target-col status --id-col name -o audit.json --json

# 2. Evaluate cleanly with cross-fitted calibration and worst-slice CIs
caliper evaluate --data examples/data/parkinsons.csv --target status --strategy group --group-col subject_id --id-col name --model logistic_regression -o evaluation.json --json

# 3. Generate an Ed25519 keypair outside any bundle
caliper keygen --key-id ci-key-1 --private-key keys/ci.pem --keyring trusted-keys.json

# 4. Package and sign the release bundle
caliper package --audit audit.json --evaluation evaluation.json --model model.joblib --output-dir release_bundle --key keys/ci.pem --key-id ci-key-1

# 5. Verify offline and evaluate [release] policy
caliper verify release_bundle --keyring trusted-keys.json
caliper release check release_bundle --policy caliper.toml --keyring trusted-keys.json
```
