# JSON Schemas Reference

Caliper bundles versioned JSON Schemas inside the installed package under `caliper/schemas/*.json` (`src/caliper/schemas/` in source checkouts) and validates JSON output envelopes against them during tests.

| File | Schema `$id` | Command / Artifact |
|---|---|---|
| `audit-1.0.json` | `https://caliper.dev/schemas/audit-1.0.json` | `caliper audit --json` / `AuditReport.to_dict()` |
| `evaluate-1.0.json` | `https://caliper.dev/schemas/evaluate-1.0.json` | `caliper evaluate --json` / `EvaluationReport.to_dict()` |
| `compare-splits-1.0.json` | `https://caliper.dev/schemas/compare-splits-1.0.json` | `caliper compare-splits --json` / `CompareSplitsReport.to_dict()` |
| `drift-1.0.json` | `https://caliper.dev/schemas/drift-1.0.json` | `caliper drift --json` / `DriftReport.to_dict()` |
| `model_card-1.0.json` | `https://caliper.dev/schemas/model_card-1.0.json` | `model_card.json` generated inside `caliper package` bundles |
| `release-1.0.json` | `https://caliper.dev/schemas/release-1.0.json` | `caliper release check --json` / `ReleaseDecisionReport.to_dict()` |

## Shared Command Envelope Fields

Every command schema (`audit`, `evaluate`, `compare-splits`, `drift`, `release`) shares canonical envelope fields:

- **Required:** `schema_version` (`"1.0"`), `tool`, `command`, `decision` (`"APPROVED"`, `"REJECTED"`, or `"INCONCLUSIVE"`), `passed` (`bool`), `exit_code` (`0`, `1`, `2`, `3`, or `4`), `policy`, `environment`, `checks` (list of `CheckResult` objects).
- **Optional:** `generated_at` (omitted when `--no-timestamp` / `include_timestamp=False` is set), `error` (populated on CLI input or runtime failures).

## Command-Specific Fields

### `audit-1.0.json`

- Required addition: `inputs` (`train` and `test` schema fingerprints, paths, row/col counts).
- Optional: `train_rows`, `test_rows`.

### `evaluate-1.0.json`

- Required additions: `inputs`, `problem_type`, `model`, `strategy`, `metric`, `metric_source`, `splits`, `metrics`, `baseline`, `calibration`, `slices`.
- Optional: `threshold` (binary OOF threshold object or `null`), `notes`.

### `compare-splits-1.0.json`

- Required additions: `inputs`, `problem_type`, `model`, `safe_strategy`, `metric`, `metric_source`, `n_repeats_requested`, `n_repeats_completed`, `naive`, `safe`, `optimism_gap`, `summary`, `repeats`.

### `drift-1.0.json`

- Required additions: `inputs`, `labels_available`, `performance_impact_note`, `sample_sizes`, `summary`, `features`.
- Optional: `profile_saved_to`.

### `model_card-1.0.json`

- Required fields: `schema_version`, `identity`, `intended_use`, `unsupported_use`, `dataset`, `split_protocol`, `performance`, `calibration`, `slices`, `threshold_and_objective`, `reproducibility`, `artifact_trust`, `limitations`.
- Optional: `generated_at`.

### `release-1.0.json`

- Required additions: `bundle_path`, `verified_key_id`, `required_checks`, `reasons`.
- Optional: `decision_file`.

## Validating Outputs Programmatically

```python
import importlib.resources as res
import json
import jsonschema

schema_text = res.files("caliper.schemas").joinpath("audit-1.0.json").read_text(encoding="utf-8")
schema = json.loads(schema_text)
jsonschema.validate(instance=audit_report.to_dict(), schema=schema)
```

!!! note "Release bundle manifest (`manifest.json`)"
    In addition to the six JSON Schemas above, `caliper package` writes a canonical RFC 8785 `manifest.json` (`schema_version = "1.1"`; legacy `"1.0"` remains accepted during verification) recording file paths, exact byte sizes, SHA-256 digests, and signing key metadata. See [Ed25519 Release Bundles](../explanation/ed25519-bundles.md).
