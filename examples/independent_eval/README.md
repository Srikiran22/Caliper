# Caliper Independent Evaluation Package

Test Caliper in a clean virtual environment without source modifications.

## 1. Install in clean venv

```bash
python -m venv caliper-eval
source caliper-eval/bin/activate   # Windows: caliper-eval\Scripts\activate
# Install from a source checkout (until public PyPI distribution naming is finalized):
pip install ".[security]"
# Or install a locally built wheel (POSIX):
# WHL=$(ls dist/caliper-*.whl) && pip install "${WHL}[security]"
# PowerShell:
# $whl = (Get-Item dist\caliper-*.whl).FullName; pip install "${whl}[security]"

caliper --version
python -I -c "import importlib.util, caliper; assert importlib.util.find_spec('workbench') is None; print(caliper.__version__)"
```

## 2. Run evaluation kit

Uses deterministic fixture [`data/patient_cohort_sample.csv`](data/patient_cohort_sample.csv) (`300` rows: `60` patients x `5` visits):

```bash
python run_independent_eval.py --output-json eval_summary.json

# Or on a custom CSV:
python run_independent_eval.py \
  --csv /path/to/your_dataset.csv \
  --target-col label --group-col entity_id --time-col event_time --id-col row_id
```

Expected stages on `patient_cohort_sample.csv`:
1. `naive_split_audit`: `REJECTED` (`exit_code: 1`, `group_leakage` failed).
2. `safe_split_audit`: `APPROVED` (`exit_code: 0`).
3. `evaluation`: cross-fitted ROC-AUC, holdout calibration noise floor, and FWER-controlled worst-slice checks.
4. `compare_splits`: paired optimism (`naive - safe`) over `n_repeats=5`.
5. `drift`: zero false alarms on clean holdout; triggers on `+2.0 SD` shifted numeric feature.
6. `release_bundle`: `APPROVED` (`exit_code: 0`) and `tamper_rejected: true` on 1-byte mutation.

## 3. Checkout benchmarks & environment capture

```bash
python benchmarks/run.py --tier pr --output-json pr_benchmarks.json
python -c "import platform, caliper; print({'caliper': caliper.__version__, 'python': platform.python_version(), 'platform': platform.platform()})"
```

## 4. Known scope limits & feedback

* Exact BLAKE2b duplicate hashing misses $10^{-3}\sigma$ perturbations (`F7`), renamed entity keys (`F8`), and unnormalized `group_col` whitespace/case (`F9`).
* `caliper drift` defaults to non-blocking `WARN` unless `fail_on_drift = true` or `critical_features` is set.
* Tiny/imbalanced holdouts near the L1 ECE noise floor (or $G_{\text{eff}} < 4$ clusters) emit `SKIPPED`/`INCONCLUSIVE`.
* Upstream `caliper` is already claimed on `pypi.org`; public PyPI distribution name selection is still pending (see [`docs/developer/releasing.md`](../../docs/developer/releasing.md)).

Submit findings via [`.github/ISSUE_TEMPLATE/external_evaluation_feedback.yml`](../../.github/ISSUE_TEMPLATE/external_evaluation_feedback.yml).
