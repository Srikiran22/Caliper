# Caliper Examples

## Repeated-Entity Group Leakage Demo (`hero_demo.py`)

Run in one command (offline, < 3 seconds):

```bash
python examples/hero_demo.py
```

Uses the public UCI Oxford Parkinson's Disease Detection dataset (`examples/data/parkinsons.csv`, 195 acoustic recordings across 32 repeated subjects, Little et al. 2007):

1. A naive row-level `train_test_split` mixes recordings from the same patient into both splits, inflating `RandomForestClassifier` scores while failing `caliper audit --group-col subject_id` (exit code `1`).
2. Replacing the split with `GroupShuffleSplit` keeps subjects disjoint, exposes true unseen-patient performance, and passes `caliper audit` (exit code `0`).

## End-to-End CI Release Gate ([`ci_release_gate/`](ci_release_gate/README.md))

Run the full group-aware pipeline from split auditing through signed release verification:

```bash
python examples/ci_release_gate/run_release_gate.py
```

Executes `caliper audit -> caliper evaluate -> caliper drift -> caliper keygen -> caliper package -> caliper release check` and outputs `APPROVED` (`exit 0`). Copy [`ci_release_gate/workflow.yml`](ci_release_gate/workflow.yml) into `.github/workflows/` for CI integration.
