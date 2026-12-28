# Architecture Decision Records

Architecture Decision Records (ADRs) capture significant design trade-offs with their context, rationale, consequences, and verification strategy. Records progress from **Proposed** to **Accepted**, and later **Superseded** or **Deprecated** if replaced; existing records are retained for historical traceability.

## Index

| ID | Title | Status | Date |
|---|---|---|---|
| [ADR-001](0001-local-first-tabular-workbench.md) | Local tabular workflow over cloud GenAI assistant | Accepted | 2026-11-16 |
| [ADR-002](0002-leak-free-pipelines-and-threshold-tuning.md) | Pipeline-encapsulated preprocessing and out-of-fold threshold tuning | Accepted | 2026-11-16 |
| [ADR-003](0003-statistical-drift-ks-fdr-and-tvd.md) | Statistical drift checks with two-sample KS, Benjamini-Hochberg FDR, and TVD | Accepted | 2026-11-16 |
| [ADR-004](0004-hmac-signed-model-artifacts.md) | HMAC-SHA256 signing boundary for joblib model files | Accepted | 2026-11-11 |
| [ADR-005](0005-bounded-ingestion-and-memory-ceilings.md) | Bounded local ingestion and memory limits | Accepted | 2026-11-11 |
| [ADR-006](0006-product-identity-release-gate.md) | Product identity as a tabular ML validation and release-gate toolkit | Accepted | 2026-12-05 |
| [ADR-007](0007-sdk-and-thin-ui-boundary.md) | Standalone SDK in `src/caliper` with Streamlit UI as a thin client | Accepted | 2026-12-05 |
| [ADR-008](0008-lean-headless-packaging-and-extras.md) | Lean headless `caliper` distribution with optional UI and data extras | Accepted | 2026-12-05 |
| [ADR-009](0009-ed25519-bundle-manifest-and-release-gate.md) | Ed25519 signed release manifests, RFC 8785 digests, and joblib serialization policy | Accepted | 2026-12-05 |
| [ADR-010](0010-workbench-application-layer.md) | Domain-structured `workbench/` application layer replacing `utils/` | Accepted | 2026-12-05 |

## Adding a New ADR

1. Copy the next sequence number (`0011-<short-slug>.md`).
2. Include the five required sections verified by `tests/test_documentation.py`: `## Status`, `## Context`, `## Decision`, `## Consequences`, and `## Verification`.
3. Register the new record in the index table above and in `mkdocs.yml`.
