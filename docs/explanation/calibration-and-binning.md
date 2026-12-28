# Calibration Metrics & Binning

Predicted class probabilities from ensembles and boosted trees can drift from true conditional frequencies even when discrimination metrics (`roc_auc`, `f1_macro`) look strong.

## 1. Strictly out-of-fold cross-fitting

`caliper evaluate` never calibrates on holdout test targets and never fits calibrators on the same fold predictions used for threshold selection. Instead, `caliper.splitting.collect_oof_predictions()` wraps inner `CalibratedClassifierCV` (`sigmoid` Platt scaling or `isotonic` regression) inside each outer training fold using the same declared split strategy (`stratified`, `group`, or `time`).

## 2. Uniform vs. quantile binning, debiased CE, and noise floor

`compute_calibration_metrics()` always computes multiple calibration diagnostics regardless of `[evaluation].calibration_binning`:

- **`uniform_ece` (`binning = "uniform"`):** partitions $[0, 1]$ into $B$ equal-width intervals. Intuitive, yet sparse or empty bins on imbalanced models (`pos_rate <= 5%`) distort bin counts (`sparse_bins`).
- **`adaptive_ece` (`binning = "quantile"`):** partitions sorted predictions into $B$ equal-mass quantile bins (`0` empty bins).
- **`debiased_rms_ce` & `expected_null_ece_noise`:** reports the debiased root-L2 calibration error alongside the analytical expected finite-sample $L_1$ noise floor ($\sum_b w_b \sqrt{\frac{2}{\pi} p_b(1 - p_b) / n_b}$) and `finite_sample_reliable` flag.

## 3. Sufficiency & applicability rules

- **Binary only:** Multiclass classification, regression, and estimators without `predict_proba` return `CheckStatus.NOT_APPLICABLE`.
- **Minimum positive & holdout noise-floor support:** If any outer training fold has fewer positive labels than `[evaluation].min_calibration_positives` (default `50`), **or** the holdout split has `< 5` positives/negatives or `expected_null_ece_noise >= policy.max_ece`, calibration emits `CheckStatus.SKIPPED` (`sufficient_evidence = false`, yielding `INCONCLUSIVE` in strict release gates rather than noise-driven failures).

**See also:** [Tutorial: Calibration & Slice Evaluation](../tutorials/calibration-and-slices.md) · [Statistical Validation](statistical-validation.md) · [Configuration Reference](../reference/configuration.md)
