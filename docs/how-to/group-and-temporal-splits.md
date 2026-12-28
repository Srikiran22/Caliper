# How to Choose Group and Temporal Split Strategies

Caliper does not guess deployment boundaries from column names. Match your split flags and protocol to how predictions will be served in production.

## 1. Entity vs. time mapping

| Production Inference Assumption | Split Flags / SDK Parameters | Helper Function |
|---|---|---|
| Multiple rows per patient, clinic, or household | `--strategy group --group-col patient_id` | `caliper.group_holdout_split`, `stratified_group_kfold_split` |
| Cross-validation fold assignment column already materialized | `--folds fold_id --group-col patient_id` | Checked automatically by `check_group_leakage` |
| Predicting future events after a chronological deployment cutoff | `--strategy time --time-col event_time` | `caliper.time_holdout_split` |
| Prediction runs at `prediction_time` for delayed labels settling at `label_end` | `--time-col event_time --prediction-time-col pred_ts --label-end-col label_end_ts` plus `[audit].min_time_gap = "7d"` in `caliper.toml` | Checked by `check_temporal_leakage` |

## 2. Enforce prediction-time and delayed-label hygiene

In forecasting or fraud/credit risk pipelines where outcome settlement lags behind the event timestamp, configure `min_time_gap` (and optionally `allow_boundary_ties`) in `caliper.toml` (or pass them to the Python SDK `caliper.audit(...)`) and run:

```bash
caliper audit \
  --train train.csv \
  --test test.csv \
  --time-col event_time \
  --prediction-time-col scored_at \
  --label-end-col outcome_settled_at \
  --json
```

`check_temporal_leakage` verifies that:
1. No training event occurs at or after `test_min - min_time_gap` (strict unless `[audit].allow_boundary_ties = true` in `caliper.toml` or `allow_boundary_ties=True` in the SDK).
2. `prediction_time_col` does not precede `time_col` (`prediction_time < event_time` indicates misaligned timestamps).
3. Training `label_end_col` finishes strictly before `test_min` so delayed labels cannot leak future knowledge.
