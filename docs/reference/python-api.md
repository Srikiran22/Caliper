# Python SDK API Reference (`caliper`)

> **Scope:** This reference documents only the supported headless Python SDK in `src/caliper/` (shipped in the `caliper` wheel and sdist). Internal Streamlit workbench modules under `workbench/` are documented separately in [Internal Workbench API](../workbench/internal-api.md).

All top-level symbols in `caliper.__all__` load lazily via PEP 562 (`caliper.__getattr__`) so security and policy submodules (`caliper.bundle.verify`, `caliper.release`, `caliper.io.limits`) run without eagerly importing `pandas`, `numpy`, `scipy`, `scikit-learn`, or `joblib`.

## Results & Status Contract (`caliper.results`)

::: caliper.results
    options:
      members:
        - CheckStatus
        - CheckResult

## Policy Configuration (`caliper.policy`)

::: caliper.policy
    options:
      members:
        - AuditPolicy
        - EvaluationPolicy
        - DriftPolicy
        - ReleasePolicy
        - parse_min_time_gap
        - resolve_policy_path
        - load_policy
        - load_evaluation_policy
        - load_drift_policy
        - load_release_policy

## Bounded Headless Ingestion (`caliper.io`)

::: caliper.io.limits
    options:
      members:
        - ResourcePolicy
        - UnstructuredInputError
        - MissingOptionalDependencyError

::: caliper.io.readers
    options:
      members:
        - read_tabular

::: caliper.io.frames
    options:
      members:
        - normalize_and_deduplicate_columns
        - sanitize_for_csv_export

## Leakage Audits (`caliper.audit`)

::: caliper.audit.runner
    options:
      members:
        - run_audit
        - audit_splits

::: caliper.audit.report
    options:
      members:
        - AuditReport
        - audit_to_dict
        - compute_decision
        - compute_exit_code
        - render_audit_html

::: caliper.audit.duplicates
    options:
      members:
        - check_exact_duplicate_overlap
        - check_conflicting_labels

::: caliper.audit.groups
    options:
      members:
        - check_group_leakage

::: caliper.audit.temporal
    options:
      members:
        - check_temporal_leakage

::: caliper.audit.contract
    options:
      members:
        - check_feature_contract

::: caliper.audit.proxy
    options:
      members:
        - check_target_proxy

::: caliper.audit.schema_checks
    options:
      members:
        - check_schema_novelty

## Leak-Free Splitting & Cross-Fitting (`caliper.splitting`)

::: caliper.splitting.strategies
    options:
      members:
        - group_holdout_split
        - group_kfold_split
        - stratified_group_kfold_split
        - time_holdout_split

::: caliper.splitting.crossfit
    options:
      members:
        - CrossFitResult
        - build_cv_splits
        - collect_oof_predictions

## Evaluation, Calibration, Slices & Optimism Gap (`caliper.evaluation`)

::: caliper.evaluation.runner
    options:
      members:
        - EvaluationReport
        - evaluate

::: caliper.evaluation.optimism
    options:
      members:
        - CompareSplitsReport
        - compare_splits

::: caliper.evaluation.calibration
    options:
      members:
        - compute_calibration_metrics
        - evaluate_calibration_gate

::: caliper.evaluation.slices
    options:
      members:
        - evaluate_slices

::: caliper.evaluation.thresholds
    options:
      members:
        - infer_default_positive_class
        - resolve_positive_class
        - select_oof_threshold
        - evaluate_classification_metrics

## Evidence-First Drift Analysis (`caliper.drift`)

::: caliper.drift.runner
    options:
      members:
        - DriftReport
        - run_drift
        - schema_diff

::: caliper.drift.profile
    options:
      members:
        - DriftProfile
        - sample_frame_bounded
        - build_reference_profile
        - save_reference_profile
        - load_reference_profile

::: caliper.drift.numeric
    options:
      members:
        - benjamini_hochberg_correction
        - compute_ks_two_sample
        - compute_ks_against_profile
        - compute_wasserstein_iqr

::: caliper.drift.categorical
    options:
      members:
        - compute_tvd_and_novelty

## Release Bundles, Signing & Gate Decisions (`caliper.bundle`, `caliper.release`)

::: caliper.bundle.signing
    options:
      members:
        - BundleVerificationError
        - TrustedKeyEntry
        - generate_ed25519_keypair
        - add_key_to_keyring
        - load_keyring
        - load_private_signing_key
        - sign_manifest_bytes
        - verify_manifest_signature

::: caliper.bundle.manifest
    options:
      members:
        - canonical_json_bytes
        - build_manifest_payload
        - write_canonical_manifest

::: caliper.bundle.model_card
    options:
      members:
        - build_model_card

::: caliper.bundle.packager
    options:
      members:
        - package_bundle

::: caliper.bundle.verify
    options:
      members:
        - VerifyReport
        - verify_bundle
        - assert_verified_bundle
        - read_verified_artifact_bytes

::: caliper.bundle.loader
    options:
      members:
        - load_model

::: caliper.release
    options:
      members:
        - ReleaseDecisionReport
        - release_check
