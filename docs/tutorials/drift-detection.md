# Tutorial: Drift Detection with Profiles

Compare current production or validation batches against either a raw reference dataset or a compact, shareable `DriftProfile` JSON file without storing full training data in serving environments.

## 1. Save a reusable reference profile

```python
import numpy as np
import pandas as pd
import caliper

rng = np.random.default_rng(42)
ref_df = pd.DataFrame(
    {
        "age": rng.normal(40, 10, size=300),
        "spend": rng.lognormal(3.0, 0.5, size=300),
        "plan": rng.choice(["free", "pro", "team"], size=300, p=[0.6, 0.3, 0.1]),
    }
)
cur_df = pd.DataFrame(
    {
        "age": rng.normal(52, 10, size=300),  # +1.2 SD mean shift
        "spend": rng.lognormal(3.0, 0.5, size=300),
        "plan": rng.choice(["free", "pro", "enterprise"], size=300, p=[0.5, 0.3, 0.2]),
    }
)

profile = caliper.build_reference_profile(ref_df)
caliper.save_reference_profile(profile, "reference_profile.json")
```

Or generate via CLI:

```bash
caliper drift --reference ref.csv --current cur.csv --save-profile reference_profile.json --json
```

## 2. Evaluate drift against the profile and gate critical columns

```python
policy = caliper.DriftPolicy(critical_features=("age",))
report = caliper.run_drift(profile="reference_profile.json", current=cur_df, policy=policy)

print("Decision:", report.decision, "Exit code:", report.exit_code)
print("Note:", report.performance_impact_note)
for feat in report.features:
    print(feat["feature"], feat.get("ks_qvalue"), feat.get("wasserstein_normalized"), feat.get("tvd"))
```

Look closely at two design behaviors:
- By default (`fail_on_drift = False`, `critical_features = ()`), numeric (`KS q < 0.05` & Wasserstein-IQR) and categorical (`TVD >= 0.20` or unseen categories) drift emit **`WARN`** with exit code `0`, keeping `passed=True` while surfacing alerts.
- Listing `age` in `critical_features` (or setting `fail_on_drift = True`) promotes shifts in that column to **`FAIL`** (`exit_code = 1`).
- Use `--multivariate` (with `--reference`) to train a bounded 5-fold domain classifier separating reference vs. current batches.

Run `python examples/drift_and_bundle_workflow.py` to execute this workflow alongside bundle packaging.
