# Python SDK API Reference (`caliper`)

> **Scope:** This page documents only the supported headless Python SDK in [`src/caliper/`](../../src/caliper/__init__.py) (shipped in the `caliper` wheel and sdist). Internal Streamlit workbench helpers in `utils/` live in [Internal Workbench API](../workbench/internal-api.md) and are not part of the public SDK contract.

All top-level symbols in `caliper.__all__` load lazily via PEP 562 (`caliper.__getattr__`) so security/release submodules (`caliper.bundle.verify`, `caliper.release`, `caliper.io.limits`) run without importing `pandas`, `numpy`, `scipy`, `scikit-learn`, or `joblib`.

## 1. Results and Status Contract (`caliper.results`)

- `CheckStatus` (`Enum`): `PASS`, `WARN`, `FAIL`, `SKIPPED`, `NOT_APPLICABLE`, `ERROR`.
- `CheckResult(check_id, status, message, metric=None, threshold=None, check_version="1", sufficient_evidence=True, evidence=..., details=...)`: Frozen canonical result emitted by every audit, evaluation, drift, bundle, and release check.

## 2. Policy Configuration (`caliper.policy`)

- `AuditPolicy(max_duplicate_overlap_rate=0.0, max_conflicting_label_rows=None, max_shared_groups=0, max_future_leak_rows=0, min_time_gap=None, promote_warnings=(), max_null_rate=0.5, allow_boundary_ties=False, forbidden_columns=())`
- `EvaluationPolicy(metric=None, min_holdout_f1=None, min_holdout_metric=None, max_holdout_rmse=None, max_holdout_mae=None, min_holdout_r2=None, max_ece=0.08, calibration_method="sigmoid", calibration_binning="uniform", calibration_bins=10, min_calibration_positives=50, max_worst_slice_gap=0.15, min_slice_rows=50, min_slice_fraction=0.01, max_slices=20, slice_cols=(), slice_metric=None, slice_bootstrap_samples=200, min_lift_over_baseline=0.0, threshold_metric="f1", positive_class=None)`
- `DriftPolicy(max_unseen_category_rate=0.02, max_tvd=0.2, max_wasserstein_iqr=0.5, max_missingness_shift=0.1, fdr_alpha=0.05, min_samples_for_significance=30, fail_on_drift=False, critical_features=(), max_sample_rows=50000)`
- `ReleasePolicy(required_checks=("group_leakage", "exact_duplicate_overlap", "calibration", "artifact_signature"), require_signature=True, fail_on_warning=False, inconclusive_exit_code=1)`
- Loaders: `load_policy(path=None) -> AuditPolicy`, `load_evaluation_policy(path=None) -> EvaluationPolicy`, `load_drift_policy(path=None) -> DriftPolicy`, `load_release_policy(path=None) -> ReleasePolicy`. Reject unknown sections/keys, booleans in numeric fields, `NaN`/`Infinity`, or out-of-range values.

## 3. Bounded Headless Ingestion (`caliper.io`)

- `caliper.io.read_tabular(source, filename=None, max_rows=None, sep=None) -> pd.DataFrame`: Parses CSV, TSV, JSON, JSONL, NDJSON, Parquet (`caliper[data]`), Excel (`caliper[data]`), XML, and HTML under centralized byte, row, column, cell, deep-RAM, ZIP-bomb, and XML DTD limits.
- `caliper.io.ResourcePolicy` and limits (`caliper.io.limits` — canonical source of resource limits):
  - Module-level & `ResourcePolicy` constants: `MAX_UPLOAD_BYTES = 200 * 1024 * 1024`, `MAX_AGGREGATE_UPLOAD_BYTES = 250 * 1024 * 1024`, `MAX_UPLOAD_FILES = 20`, `MAX_INGESTION_ROWS = 1_000_000`, `MAX_COMBINED_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`
  - Additional `ResourcePolicy` attributes: `MAX_DATAFRAME_MEMORY_BYTES = 400 * 1024 * 1024`, `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000`, `MAX_MODEL_FILE_SIZE = 100 * 1024 * 1024`, `MAX_VISUALIZATION_ROWS = 25_000`, `MAX_ANALYSIS_ROWS = 50_000`
  - Format sets: `CSV_ENCODINGS`, `TABULAR_EXTENSIONS`, `SUPPORTED_DATASET_EXTENSIONS`
- Exceptions: `UnstructuredInputError(ValueError)` (carries `.raw_text` and `.filename`) and `MissingOptionalDependencyError(ValueError)`.

## 4. Leakage Audits (`caliper.audit`)

- `caliper.audit(train, test, *, group_col=None, target_col=None, time_col=None, id_col=None, folds_col=None, prediction_time_col=None, label_end_col=None, feature_cols=None, forbidden_columns=None, max_overlap_rate=None, max_conflicting_label_rows=None, max_shared_groups=None, max_future_leak_rows=None, min_time_gap=None, normalize_strings=False, policy=None, include_timestamp=True) -> AuditReport` (alias: `audit_splits`). Accepts `DataFrame` or file paths loaded under `caliper.io`.
- `run_audit(train_df, test_df, ...) -> list[CheckResult]`: DataFrame-only execution returning raw `CheckResult` list.
- Report helpers: `AuditReport`, `audit_to_dict(...)`, `compute_decision(...)`, `compute_exit_code(...)`, `render_audit_html(...)`.
- Individual check functions:
  - `check_exact_duplicate_overlap(...) -> CheckResult`
  - `check_conflicting_labels(...) -> CheckResult`
  - `check_group_leakage(...) -> CheckResult`
  - `check_temporal_leakage(...) -> CheckResult`
  - `check_feature_contract(...) -> CheckResult`
  - `check_target_proxy(...) -> CheckResult`
  - `check_schema_novelty(...) -> CheckResult`

## 5. Leak-Free Splitting & Cross-Fitting (`caliper.splitting`)

- Holdout & CV partitioners:
  - `group_holdout_split(df, *, group_col, test_size=0.2, seed=42) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `group_kfold_split(df, *, group_col, n_splits=5) -> list[tuple[np.ndarray, np.ndarray]]`
  - `stratified_group_kfold_split(df, *, y, group_col, n_splits=5, seed=42) -> list[tuple[np.ndarray, np.ndarray]]`
  - `time_holdout_split(df, *, time_col, test_size=0.2) -> tuple[pd.DataFrame, pd.DataFrame]`
- Unified OOF collector:
  - `build_cv_splits(X, y=None, *, strategy="stratified", n_splits=5, groups=None, seed=42)`
  - `collect_oof_predictions(estimator_or_factory, X, y, *, splits, problem_type="Classification", classes=None, strategy="stratified", groups=None, calibration_method=None, min_calibration_positives=50, positive_class=None, seed=42) -> CrossFitResult`

## 6. Evaluation, Calibration, Slices & Optimism Gap (`caliper.evaluation`)

- `caliper.evaluate(data, *, target_col, strategy="stratified", group_col=None, time_col=None, id_col=None, feature_cols=None, exclude_cols=None, slice_cols=None, model="default", problem_type="auto", test_size=0.25, n_splits=5, seed=42, policy=None, include_timestamp=True) -> EvaluationReport`
- `compute_calibration_metrics(y_true, y_prob_pos, *, positive_class, n_bins=10, binning="uniform") -> dict[str, Any]`
- `evaluate_slices(X_eval, y_true, y_pred, *, problem_type, policy, positive_class=None, slice_cols=(), slice_metric=None, groups=None, seed=42) -> tuple[CheckResult, dict[str, Any]]` (uses cluster/group bootstrap `bootstrap_unit="group"` when `groups` has >= 2 distinct clusters)
- `caliper.compare_splits(data, *, target_col, group_col=None, time_col=None, id_col=None, feature_cols=None, exclude_cols=None, strategy="auto", model="random_forest", problem_type="auto", metric=None, test_size=0.25, n_repeats=10, seed=42, policy=None, include_timestamp=True) -> CompareSplitsReport`:
  - Group splits use paired 95% Student-$t$ CIs (`ci_method="student_t"`).
  - Chronological splits sample naive splits from the identical `[0, end_pos)` prefix pool and compute Bartlett overlap-adjusted HAC Student-$t$ intervals (`ci_method="overlap_hac_t"`, recording `window_overlap_fraction` and `effective_sample_size`). This HAC correction approximates positive lag correlation across overlapping rolling windows and remains noisy on short series or very few windows.
  - Fewer than 2 completed repeats emit `INCONCLUSIVE` (`passed=False`, fail-closed exit code `1`).

## 7. Evidence-First Drift Analysis (`caliper.drift`)

- `caliper.run_drift(*, reference=None, current, profile=None, feature_cols=None, target_col=None, id_col=None, exclude_cols=None, save_profile_path=None, multivariate=False, policy=None, seed=42, include_timestamp=True) -> DriftReport` (alias: `caliper.drift`).
- Reference profiles: `DriftProfile`, `build_reference_profile(...)`, `save_reference_profile(...)`, `load_reference_profile(...)`.
- Core drift primitives: `benjamini_hochberg_correction(p_values)`, `compute_wasserstein_iqr(ref_values, cur_values, *, ref_iqr=None, ref_weights=None)`, `compute_tvd_and_novelty(ref_source, cur_series, *, ref_probs_already=False)`, `schema_diff(df_a, df_b)`.

## 8. Release Bundles, Signing & Gate Decisions (`caliper.bundle`, `caliper.release`)

- Key management (requires `caliper[security]`): `TrustedKeyEntry`, `generate_ed25519_keypair(...)`, `add_key_to_keyring(...)`, `load_keyring(...)`.
- Packaging & verification: `package_bundle(...)`, `build_manifest_payload(...)`, `build_model_card(...)`, `canonical_json_bytes(...)`, `verify_bundle(...) -> VerifyReport`, `assert_verified_bundle(...)`, `BundleVerificationError`.
- Safe model deserialization: `caliper.load_model(bundle_or_path, keyring=None, *, trusted=False, require_signature=True, now=None)`: verifies bounds, pinned keyring signature, and SHA-256 hashes on a single read before `joblib.load(io.BytesIO(...))`; unbundled `.joblib` paths fail closed unless `trusted=True`.
- Release policy gate: `caliper.release_check(bundle_dir, *, policy=None, keyring=None, output_path=None, now=None, include_timestamp=True) -> ReleaseDecisionReport`.
