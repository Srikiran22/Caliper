# Tutorial: Grouped and Temporal Validation

Learn how to choose and verify deployment-matched splitting protocols using `caliper.splitting` and `caliper compare-splits`.

## 1. Entity-grouped holdout and CV (`caliper.splitting`)

When deployment predicts on unseen patients, customers, or devices:

```python
import pandas as pd
import caliper

df = pd.read_csv("examples/data/parkinsons.csv")
train_df, test_df = caliper.group_holdout_split(df, group_col="subject_id", test_size=0.25, seed=42)

folds = caliper.stratified_group_kfold_split(
    train_df,
    y=train_df["status"],
    group_col="subject_id",
    n_splits=5,
    seed=42,
)
print(f"Created {len(folds)} disjoint-subject CV folds")
```

## 2. Chronological holdout and temporal embargo (`--min-time-gap`)

When scoring future events after training cutoffs, sort chronologically and verify with an explicit embargo (`label_end_col` and `min_time_gap`):

```python
dates = pd.date_range("2026-01-01", periods=120, freq="D")
ts_df = pd.DataFrame(
    {
        "event_time": dates,
        "label_end": dates + pd.Timedelta(days=3),
        "signal": [i * 0.1 for i in range(120)],
        "target": [0 if i % 2 == 0 else 1 for i in range(120)],
    }
)

train_ts, test_ts = caliper.time_holdout_split(ts_df, time_col="event_time", test_size=0.2)
audit_ts = caliper.audit(
    train_ts,
    test_ts,
    time_col="event_time",
    label_end_col="label_end",
    min_time_gap="7d",
    target_col="target",
)
print(audit_ts.decision, [c.message for c in audit_ts.results if c.check_id == "temporal_leakage"])
```

If labels settle 3 days after `event_time` and `min_time_gap="7d"`, `temporal_leakage` flags rows inside the trailing window so you add an explicit gap between `train_ts` and `test_ts`.

## 3. Quantify optimism gap (`caliper compare-splits`)

Compare paired naive random splits against safe grouped or chronological splits:

```bash
# Paired Student-t optimism CI for repeated subjects
caliper compare-splits \
  --data examples/data/parkinsons.csv \
  --target status \
  --group-col subject_id \
  --id-col name \
  --repeats 10 \
  --json
```

For chronological data (`--strategy time --time-col ...`), `compare-splits` samples naive splits from the identical `[0, end_pos)` prefix pool and computes Bartlett overlap-adjusted HAC Student-$t$ intervals (`overlap_hac_t`). You can also run `python examples/temporal_evaluation_walkthrough.py` to see this end-to-end.
