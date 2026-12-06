# Independent External Evaluation Package

Caliper provides a standalone, zero-checkout-modification **Independent Evaluation Kit** under [`examples/independent_eval/`](../../examples/independent_eval/README.md) for ML engineers, data scientists, and platform teams assessing Caliper on isolated environments and real tabular schemas.

## Included Components

- **Standalone runner:** [`examples/independent_eval/run_independent_eval.py`](../../examples/independent_eval/run_independent_eval.py) exercises `caliper.audit`, `caliper.evaluate`, `caliper.compare_splits`, `caliper.run_drift`, and optional Ed25519 `caliper.package_bundle` / `caliper.release_check` / `caliper.load_model` tamper rejection using only public SDK imports.
- **Bundled compact sample fixture:** [`examples/independent_eval/data/patient_cohort_sample.csv`](../../examples/independent_eval/data/patient_cohort_sample.csv) (`180` rows, `36` grouped patients, `5` chronological visits each).
- **Custom CSV mode:** Pass `--csv`, `--target-col`, `--group-col`, `--time-col`, and `--id-col` to test Caliper on any local CSV without cloning or editing Caliper source files.
- **Structured feedback template:** [`external_evaluation_feedback.yml`](../../.github/ISSUE_TEMPLATE/external_evaluation_feedback.yml) captures role, exact package versions, dataset schema shape, false positives/misses, and installation friction without accepting proprietary data.

See [`examples/independent_eval/README.md`](../../examples/independent_eval/README.md) for exact clean-venv setup steps, expected JSON outputs, exit codes, and known limitations.
