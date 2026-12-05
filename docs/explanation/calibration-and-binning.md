# Calibration Metrics & Binning

Predicted class probabilities from ensembles and boosted trees can drift from true conditional frequencies even when discrimination metrics (`roc_auc`, `f1_macro`) look strong.

## 1. Strictly out-of-fold cross-fitting

`caliper evaluate` never calibrates on holdout test targets and never fits calibrators on the same fold predictions used for threshold selection. Instead, `caliper.splitting.collect_oof_predictions()` wraps inner `CalibratedClassifierCV` (`sigmoid` Platt scaling or `isotonic` regression) inside each outer training fold using the same declared split strategy (`stratified`, `group`, or `time`).

## 2. Uniform vs. quantile binning (`uniform_ece` and `adaptive_ece`)

`compute_calibration_metrics()` always computes both calibration estimators regardless of `[evaluation].calibration_binning`:

- **`uniform_ece` (`binning = "uniform"`):** partitions $[0, 1]$ into $B$ equal-width intervals. Intuitive, yet sparse or empty upper/middle bins on sharply skewed classifiers can distort weights.
- **`adaptive_ece` (`binning = "quantile"`):** partitions sorted predictions into $B$ equal-mass quantile bins (`non_empty_bins`, `sparse_bins` with $< 10$ samples), keeping bin variance more balanced under class imbalance.

## 3. Sufficiency & applicability rules

- **Binary only:** Multiclass classification, regression, and estimators without `predict_proba` return `CheckStatus.NOT_APPLICABLE`.
- **Minimum positive support:** If any outer training fold has fewer positive labels than `[evaluation].min_calibration_positives` (default `50`), calibration emits `CheckStatus.SKIPPED` (`sufficient_evidence = false`) so uncalibrated small-sample estimates cannot falsely pass release gates.
