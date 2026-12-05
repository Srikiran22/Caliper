# Exceptions & Warnings Reference

## Public SDK Exceptions

Every custom exception in `src/caliper/` subclasses `ValueError` so existing `ValueError` callers catch validation and parsing rejections safely while still enabling fine-grained exception handling.

| Exception | Module | Raised When | Useful Attributes / CLI Exit Mapping |
|---|---|---|---|
| `BundleVerificationError` | `caliper.bundle` (`caliper.BundleVerificationError`) | Release bundle fails size/count bounds, path containment, Ed25519 signature verification, keyring revocation/expiry, manifest SHA-256 verification, or `load_model()` receives an unbundled `.joblib` file without `trusted=True`. | Maps to CLI exit code **`4`**. |
| `UnstructuredInputError` | `caliper.io.limits` | `read_tabular()` receives `.txt`/`.log`/`.md`/`.pdf` or HTML/text containing no parseable delimited or tabular structure. | `.raw_text` (bounded text preview), `.filename`. Maps to CLI exit code **`2`**. |
| `MissingOptionalDependencyError` | `caliper.io.limits` | Reading Parquet/Excel (`caliper[data]`) or generating/verifying Ed25519 keys (`caliper[security]`) without the required optional extra installed. | Install hint message (`pip install "caliper[data]"` or `"caliper[security]"`). Maps to CLI exit code **`2`**. |
| `ValueError` | Built-in | Invalid `caliper.toml` keys/types/`NaN`, missing target/group/time columns, invalid split bounds (`test_size`, `n_splits`), or `caliper.io` size/dimension/RAM/ZIP-bomb/DTD violations. | Maps to CLI exit code **`2`**. |
| `FileNotFoundError` / `IsADirectoryError` | Built-in | Missing dataset/bundle/model path, or passing a directory where a file is expected (or vice versa). | Maps to CLI exit code **`2`**. |

## Diagnostic Warnings & Non-Fatal Signals

Caliper surfaces statistical and trust caveats explicitly rather than hiding fallback behavior:

- **Trusted unbundled `.joblib` load (`logger.warning` in `caliper.bundle.loader`):** Calling `caliper.load_model(path, trusted=True)` on a raw `.joblib` file emits a warning that pickle deserialization can execute arbitrary Python types.
- **Temporal OOF excluded initial window (`CrossFitResult.notes` / `EvaluationReport.notes`):** `TimeSeriesSplit` does not validate rows in its initial training block or single-class folds; those rows stay excluded from `oof_indices` and trigger diagnostic notes instead of fabricating probabilities.
- **Calibration skipped (`CheckStatus.SKIPPED`):** Binary classification folds with fewer positives than `EvaluationPolicy.min_calibration_positives` (default `50`) record explicit skip diagnostics rather than fitting degenerate calibration curves.
- **Class-imbalance `slice_metric` warning (`worst_slice` summary / message):** Evaluating slices with `accuracy` on imbalanced binary classification datasets (minority fraction `< 20%`) emits a warning recommending `balanced_accuracy`, `f1`, or `recall`.
- **Unlabeled drift caveat (`DriftReport.performance_impact_note`):** When `target_col` is absent or null on current data, every drift report records that model accuracy impact cannot be measured without ground-truth labels.
