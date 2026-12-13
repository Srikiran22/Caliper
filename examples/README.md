# Caliper Examples

Self-contained offline examples using deterministic data:

| Example | Required extra | Scope |
|---|---|---|
| [`hero_demo.py`](hero_demo.py) | `pip install .` | Catches repeated-patient leakage in [`data/parkinsons.csv`](data/parkinsons.csv): naive `0.982` AUC fails `caliper audit` (`1`); `GroupShuffleSplit` gives `0.804` (`0`). |
| [`temporal_evaluation_walkthrough.py`](temporal_evaluation_walkthrough.py) | `pip install .` | Delayed label settlement failure under `min_time_gap="7d"`, embargo fix, chronological `caliper.evaluate`, calibration/slices, and `overlap_hac_t` `compare-splits`. |
| [`drift_and_bundle_workflow.py`](drift_and_bundle_workflow.py) | `pip install ".[security]"` | Reusable `DriftProfile`, `WARN` vs `critical_features` `FAIL`, external Ed25519 packaging, `release_check`, `load_model()`, and tamper rejection. |
| [`ci_release_gate/`](ci_release_gate/README.md) | `pip install ".[security]"` | End-to-end CLI gate (`audit -> evaluate -> drift -> package -> release check`) and GitHub Actions template ([`workflow.yml`](ci_release_gate/workflow.yml)). |
| [`independent_eval/`](independent_eval/README.md) | `caliper[security]` | Clean-venv evaluation kit for `patient_cohort_sample.csv` or custom CSVs. |

```bash
python examples/hero_demo.py
python examples/temporal_evaluation_walkthrough.py
python examples/drift_and_bundle_workflow.py
python examples/ci_release_gate/run_release_gate.py
```
