# Caliper Examples

All examples run completely offline with deterministic results and no hidden dataset downloads.

| Level | Example | Dependencies | What It Demonstrates |
|---|---|---|---|
| **Beginner** | [`hero_demo.py`](hero_demo.py) | Minimal core (`pip install .`) | Catches repeated-patient leakage in `examples/data/parkinsons.csv`: naive split inflates ROC-AUC (`0.982`) and fails `caliper audit` (exit `1`), while `GroupShuffleSplit` shows realistic performance (`0.804`) and passes (exit `0`). |
| **Intermediate** | [`temporal_evaluation_walkthrough.py`](temporal_evaluation_walkthrough.py) | Minimal core (`pip install .`) | Synthetic 360-day transaction stream demonstrating delayed label settlement failure under `min_time_gap="7d"`, embargo remediation, chronological `caliper.evaluate`, calibration/slices, and equal-pool `overlap_hac_t` optimism CIs (`caliper.compare_splits`). |
| **Intermediate / Advanced** | [`drift_and_bundle_workflow.py`](drift_and_bundle_workflow.py) | `pip install ".[security]"` | Builds a compact `DriftProfile`, compares `WARN` vs `critical_features` `FAIL`, packages and signs an Ed25519 release bundle externally, approves via `release_check`, loads via single-read `caliper.load_model()`, and catches 1-byte tampering via `BundleVerificationError`. |
| **Advanced (CI/CD)** | [`ci_release_gate/`](ci_release_gate/README.md) | `pip install ".[security]"` | Complete CLI workflow (`caliper audit -> evaluate -> drift -> package -> release check`) plus a two-job GitHub Actions template ([`workflow.yml`](ci_release_gate/workflow.yml)) separating signing secrets from deployment verification. |
| **External Evaluation Kit** | [`independent_eval/`](independent_eval/README.md) | Clean `caliper[security]` | Self-contained practitioner kit (`patient_cohort_sample.csv` or custom CSV) testing leaked vs. safe splits, evaluation, optimism CI, drift, Ed25519 tampering, and environment capture outside repo checkouts. |

## Quick execution check

```bash
python examples/hero_demo.py
python examples/temporal_evaluation_walkthrough.py
python examples/drift_and_bundle_workflow.py
python examples/ci_release_gate/run_release_gate.py
```

Every example exits `0` on success and surfaces explicit non-zero failure paths when safety contracts are violated.
