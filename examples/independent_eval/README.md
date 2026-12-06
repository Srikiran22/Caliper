# Caliper Independent Evaluation Package

Run Caliper end-to-end inside a **clean virtual environment** without modifying repository code. Designed for ML engineers, data scientists, and ML platform practitioners evaluating Caliper for external tabular workflows.

## 1. Clean Installation (No Source Modification)

Create an isolated Python `3.11+` virtual environment and install the headless SDK:

```bash
python -m venv caliper-eval
source caliper-eval/bin/activate   # Windows: caliper-eval\Scripts\activate

# Once published to TestPyPI (or after local wheel build `pip install dist/caliper-*.whl`):
pip install "caliper[security]"
```

Verify the standalone install contains only `caliper` (no Streamlit/workbench dependencies):

```bash
caliper --version
python -I -c "import importlib.util, caliper; assert importlib.util.find_spec('workbench') is None; print(caliper.__version__)"
```

## 2. Quickstart Against the Bundled Sample Dataset

The kit bundles a deterministic `300`-row grouped sample fixture ([`data/patient_cohort_sample.csv`](data/patient_cohort_sample.csv), `60` patients x `5` visits).

Run the standalone evaluation script (uses only public `caliper` APIs):

```bash
python run_independent_eval.py --output-json eval_summary.json
```

Or run on your own tabular CSV:

```bash
python run_independent_eval.py \
  --csv /path/to/your_dataset.csv \
  --target-col label \
  --group-col entity_id \
  --time-col event_time \
  --id-col row_id
```

### Expected Output (`patient_cohort_sample.csv`)

1. **`naive_split_audit`:** `"decision": "REJECTED"` (`exit_code: 1`) failing `group_leakage` (and `temporal_leakage` when dates overlap).
2. **`safe_split_audit`:** `"decision": "APPROVED"` (`exit_code: 0`) on patient-disjoint holdout.
3. **`evaluation`:** Cross-fitted ROC-AUC, holdout calibration noise-floor check, and FWER-controlled worst-slice checks.
4. **`compare_splits`:** Paired optimism gap (`naive - safe`) across `n_repeats=5`.
5. **`drift`:** Clean split triggers zero false alarms on sampled features; `+2.0 SD` shifted numeric feature triggers drift detection.
6. **`release_bundle` (with `[security]`):** Produces `"decision": "APPROVED"` (`exit_code: 0`) and `"tamper_rejected": true` after mutating 1 byte of `model.joblib`.

## 3. Reproducible CLI & Benchmark Commands

To also inspect reproducible benchmark fault recall (`N1`/`N2` controls and `F1..F10` fault scenarios) from a checkout:

```bash
python benchmarks/run.py --tier pr --output-json pr_benchmarks.json
python benchmarks/run.py --tier full --output-json full_benchmarks.json
```

## 4. Environment & Dependency Capture

Include the `environment` JSON object printed by `run_independent_eval.py` (or run the snippet below) in any evaluation feedback:

```bash
python -c "import platform, caliper; print({'caliper': caliper.__version__, 'python': platform.python_version(), 'platform': platform.platform()})"
```

## 5. Known Limitations to Keep in Mind

1. **Exact canonical duplicate hashing (`F7`):** `caliper audit` hashes exact canonical row values (`BLAKE2b`), not approximate nearest neighbors; `$10^{-3}\sigma$` perturbations do not collide.
2. **Literal entity keys (`F8` / `F9`):** Opaque renamed group IDs (`subj_1` -> `id_a9f`) or unnormalized whitespace/casing differences in `group_col` cannot be matched automatically.
3. **Label-free drift (`WARN`):** `caliper drift` detects $P(X)$ distribution shifts without assuming $P(Y \mid X)$ degradation; set `fail_on_drift = true` or declare `critical_features` to block CI.
4. **Underpowered holdouts (`INCONCLUSIVE`):** Small holdouts where finite-sample L1 ECE noise approaches `max_ece` (or clusters with $G_{\text{eff}} < 4$) intentionally emit `SKIPPED`/`INCONCLUSIVE` instead of guessing.
5. **PyPI distribution naming note:** Upstream `caliper` is already claimed on production `pypi.org`; TestPyPI and external-eval wheels test the standalone `caliper` SDK package directly (`caliper-ml` is reserved as the clean distribution candidate if publishing publicly to `pypi.org`).

## 6. Submit Genuine External Evaluation Feedback

Please share real usage notes, schema edge cases, false positives, missed bugs, or onboarding friction using [`.github/ISSUE_TEMPLATE/external_evaluation_feedback.yml`](../../.github/ISSUE_TEMPLATE/external_evaluation_feedback.yml).
