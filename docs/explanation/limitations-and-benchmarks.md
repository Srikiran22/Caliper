# Known Limitations & Benchmark Methodology

Calibrated validation gates depend on honest declaration of known blind spots alongside reproducible measurement ([ADR-006](../decisions/0006-product-identity-release-gate.md)).

## 1. Documented fault classes outside scope

Measured directly in [`BENCHMARKS.md`](../BENCHMARKS.md) (`0/96` on `F7` and `0/88` on `F8`/`F9` recall intentionally expected):
1. **Noisy near-duplicates (`F7_near_duplicate_noise`):** Canonical `BLAKE2b` row hashing matches exact normalized values (`1 == 1.0`, `-0.0 == 0.0`, shared null tags) rather than $L_2$-tolerant locality-sensitive hashing; tiny random perturbations ($10^{-3}\sigma$) do not collide.
2. **Opaque bijective group renames (`F8_renamed_group_ids`):** If identical entities are renamed asymmetrically (`subj_1` vs. `id_a9f`), `check_group_leakage()` cannot infer latent identity without a shared mapping column.
3. **Unnormalized whitespace/casing in entity keys (`F9_group_case_whitespace`):** `normalize_strings=True` normalizes feature cells in duplicate checks, whereas `group_col` values are compared literally (`"A1"` != `" a1 "`). Normalize entity identifiers during upstream ETL.
4. **Unlabeled covariate drift (`drift` without `target_col`):** `caliper drift` monitors $P(X)$ marginal and domain-classifier shifts; without labeled current targets, production accuracy change ($P(Y \mid X)$) remains unmeasured.

## 2. Benchmark architecture (`benchmarks/run.py`)

- **Frozen cross-platform fixtures:** Benchmark datasets live offline as canonical LF CSVs under `benchmarks/data/` paired with TOML specs recording SHA-256 dataset checksums, feature provenance vs. generated group/time columns.
- **Separated negative controls:** Hard audit false-failure rates (`N1_iid_no_shift` `0/96` and `N2_grouped_temporal_clean_split` `0/96`, using domain duplicate tolerance `max_duplicate_overlap_rate = 0.002` on quantized `uci_bike_sharing`) are separated cleanly from non-blocking statistical drift warnings (`6/96` IID null warnings at `fdr_alpha = 0.05`; `35/96` real cohort/window differences across disjoint grouped splits).
- **Scale envelope:** Benchmark probes span `195`–`17,379` row datasets (`20` seeds for `<10k` datasets, `8` seeds for `>=10k` datasets, giving `88–96` trials per fault) paired with stress probes (`10k`–`500k` rows) for ingestion/audit throughput.

**See also:** [Measured Benchmarks](../BENCHMARKS.md) · [External Comparison](../benchmarks/external-comparison.md) · [Independent Evaluation Kit](../benchmarks/independent-evaluation.md)
