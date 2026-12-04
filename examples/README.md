# Caliper Examples

## Repeated-Entity Group Leakage Demo (`hero_demo.py`)

Run in one command (offline, < 3 seconds):

```bash
python examples/hero_demo.py
```

Uses the public UCI Oxford Parkinson's Disease Detection dataset (`examples/data/parkinsons.csv`, 195 acoustic recordings across 32 repeated subjects, Little et al. 2007):

1. A naive row-level `train_test_split` mixes recordings from the same patient into both splits, inflating `RandomForestClassifier` scores while failing `caliper audit --group-col subject_id` (exit code `1`).
2. Replacing the split with `GroupShuffleSplit` keeps subjects disjoint, exposes true unseen-patient performance, and passes `caliper audit` (exit code `0`).
