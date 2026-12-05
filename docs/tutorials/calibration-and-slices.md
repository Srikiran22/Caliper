# Tutorial: Calibration and Slice Evaluation

Aggregate accuracy or ROC-AUC often hides miscalibrated confidence scores and silent regressions inside minority subgroups. This tutorial walks through `caliper evaluate` with cross-fitted probability calibration and bounded worst-slice auditing.

## 1. Run grouped evaluation from CLI

```bash
caliper evaluate \
  --data examples/data/parkinsons.csv \
  --target status \
  --strategy group \
  --group-col subject_id \
  --id-col name \
  --model random_forest \
  --policy examples/ci_release_gate/caliper.toml \
  --n-splits 5 \
  --json
```

What `caliper evaluate` executes internally:

1. Outer split (`group_holdout_split` when `strategy="group"`, keeping `subject_id` disjoint).
2. Outer CV on training partition via `caliper.splitting.collect_oof_predictions`, keeping preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside fold-isolated scikit-learn `Pipeline` objects.
3. Cross-fitted probability calibration (`sigmoid` or `isotonic`) on training folds only, emitting `SKIPPED` if positive examples per fold fall below `[evaluation].min_calibration_positives` (default `50`).
4. Binary threshold selection (`threshold_metric = "f1"`) tuned solely on training OOF probabilities and frozen before holdout scoring.
5. Worst-slice auditing on the holdout set up to depth 2 (`max_slices = 20`) with bootstrap 95% confidence intervals (cluster-resampled when `--group-col` is supplied).

## 2. Inspect calibration binning & slice gaps in Python

```python
import caliper

policy = caliper.EvaluationPolicy(
    metric="f1_macro",
    calibration_method="sigmoid",
    calibration_binning="quantile",  # equal-mass bins avoid sparse uniform tails
    calibration_bins=8,
    min_calibration_positives=10,
    slice_metric="balanced_accuracy",
    min_slice_rows=15,
    max_worst_slice_gap=0.20,
)

report = caliper.evaluate(
    "examples/data/parkinsons.csv",
    target_col="status",
    strategy="group",
    group_col="subject_id",
    id_col="name",
    model="logistic_regression",
    policy=policy,
)

holdout_cal = report.calibration.get("holdout", {})
print("Decision:", report.decision, "| Holdout metrics:", report.metrics)
print("Calibration:", holdout_cal.get("uniform_ece"), holdout_cal.get("adaptive_ece"))
print("Slices evaluated:", report.slices.get("slices_evaluated"))
```

See [Calibration & Binning](../explanation/calibration-and-binning.md) and [Multiple-Slice Evaluation](../explanation/slice-evaluation.md) for mathematical definitions.
