# Tutorial: Leakage Detection on Realistic Data

In this tutorial you will reproduce a silent repeated-subject split leak using the bundled UCI Oxford Parkinsons dataset (`195` voice recordings from `32` subjects), watch `caliper audit` fail with exit code `1`, and fix the split so the audit passes.

**Prerequisites:** core install (`pip install -e .`).

## 1. Why a naive row split leaks here

Each patient (`subject_id`) contributed roughly 6 voice recordings in `examples/data/parkinsons.csv`. A random row split places recordings from the same patient in both `train` and `test`, so a tree model memorizes patient voice signatures instead of learning Parkinson's markers.

Run the bundled beginner walkthrough to see both outcomes immediately:

```bash
python examples/hero_demo.py
```

Observed output highlights:

- **Naive random split:** ROC-AUC `0.982`, Accuracy `0.959`, `caliper audit` returns **`FAIL`** (exit code `1`, `26` shared `subject_id` groups across `49/49` test rows).
- **GroupShuffleSplit on `subject_id`:** ROC-AUC `0.804`, Accuracy `0.812`, `caliper audit` returns **`PASS`** (exit code `0`, `0` shared groups).

## 2. Inspect individual audit checks in Python

```python
import pandas as pd
from sklearn.model_selection import train_test_split
import caliper

df = pd.read_csv("examples/data/parkinsons.csv")
train_naive, test_naive = train_test_split(df, test_size=0.25, random_state=42, stratify=df["status"])

naive_report = caliper.audit(
    train_naive,
    test_naive,
    group_col="subject_id",
    target_col="status",
    id_col="name",
)
print(naive_report.decision, naive_report.exit_code)  # REJECTED 1
for check in naive_report.results:
    print(f"[{check.status.value}] {check.check_id}: {check.message}")
```

## 3. Remediate with `group_holdout_split`

Replace `train_test_split` with `caliper.group_holdout_split`:

```python
train_safe, test_safe = caliper.group_holdout_split(df, group_col="subject_id", test_size=0.25, seed=42)
safe_report = caliper.audit(
    train_safe,
    test_safe,
    group_col="subject_id",
    target_col="status",
    id_col="name",
)
assert safe_report.passed
```

Notice `schema_novelty`, `conflicting_labels`, and `target_proxy` emit `WARN` by default unless promoted under policy (excluding `name` via `--id-col name` removes ID column noise); hard gates (`exact_duplicate_overlap`, `group_leakage`, `temporal_leakage`, `feature_contract`) determine pass/fail by default. See [Checks Catalog](../reference/checks.md) to interpret each `CheckResult`.
