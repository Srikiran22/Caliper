# How to Configure Policy (`caliper.toml`)

Use `caliper.toml` to declare dataset contracts, holdout thresholds, drift tolerances, and release requirements in version control.

## Auto-discovery vs. explicit `--policy`

- Every CLI command and SDK entry point automatically loads `./caliper.toml` if present in the working directory.
- Pass `--policy path/to/custom.toml` (CLI) or `policy="path/to/custom.toml"` (Python SDK) to override discovery.
- Pass a typed policy dataclass (`AuditPolicy`, `EvaluationPolicy`, `DriftPolicy`, `ReleasePolicy`) in Python to bypass filesystem TOML loading.

## Fail-closed validation rules

Caliper rejects malformed policies immediately (exit code `2` / `ValueError`):
- Unknown top-level TOML sections or unknown keys inside known sections.
- Booleans passed into numeric fields (e.g. `max_shared_groups = true`).
- Non-finite floats (`nan`, `inf`) or invalid `min_time_gap` units.

## Promote non-blocking warnings to failures

By default, `target_proxy` and `schema_novelty` in `caliper audit` emit `WARN`. Promote them to blocking failures cleanly:

```toml
[audit]
promote_warnings = ["target_proxy", "schema_novelty"]

[features]
forbidden_columns = ["discharge_diagnosis", "post_event_flag"]
```

Or fail release decisions on **any** `WARN` check:

```toml
[release]
fail_on_warning = true
```

See [Configuration Reference](../reference/configuration.md) for every allowed key and bound.
