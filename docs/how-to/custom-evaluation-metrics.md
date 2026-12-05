# How to Configure Custom Evaluation Metrics & Estimators

Caliper supports explicit primary metrics, threshold objectives, slice metrics, and custom scikit-learn estimators while preserving fold isolation.

## 1. Separate primary, threshold, and slice metrics in `caliper.toml`

Under heavy class imbalance, default `accuracy` on slices can hide complete recall collapse on the minority class. Configure metrics explicitly:

```toml
[evaluation]
metric = "pr_auc"
min_holdout_metric = 0.65
threshold_metric = "mcc"        # maximize Matthews Correlation Coefficient on OOF probs
positive_class = 1
slice_metric = "balanced_accuracy"
calibration_binning = "quantile"
```

Supported values:
- `metric`: `accuracy`, `f1`, `f1_macro`, `roc_auc`, `pr_auc`, `mcc`, `rmse`, `mae`, `r2`
- `threshold_metric`: `f1`, `f1_macro`, `accuracy`, `mcc`
- `slice_metric`: `accuracy`, `f1`, `f1_macro`, `recall`, `precision`, `balanced_accuracy`

## 2. Pass a custom scikit-learn estimator or factory in Python SDK

Pass any unfitted scikit-learn estimator instance (cloned per fold) or callable factory into `caliper.evaluate()` or `caliper.compare_splits()`:

```python
from sklearn.ensemble import ExtraTreesClassifier
import caliper

# Factory or unfitted estimator gets cloned safely inside each fold
report = caliper.evaluate(
    "examples/data/parkinsons.csv",
    target_col="status",
    strategy="group",
    group_col="subject_id",
    id_col="name",
    model=lambda seed: ExtraTreesClassifier(n_estimators=100, random_state=seed),
    policy=caliper.EvaluationPolicy(metric="roc_auc", min_calibration_positives=10),
)
print(report.metrics)
```

For reproducible pipelines combining your own preprocessing steps, wrap them inside an `sklearn.pipeline.Pipeline` inside the factory so scaling/encoding always stays isolated per fold.
