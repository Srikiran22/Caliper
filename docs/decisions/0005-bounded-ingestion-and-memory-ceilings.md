# ADR-005: Bounded Local Ingestion and Workstation Memory Ceilings

## Status
Accepted

## Date
2026-11-11

## Context
Caliper runs in a single-process Python/Streamlit runtime on a workstation or container. Unbounded CSVs, wide JSON objects, high-cardinality string columns, `.xlsx` ZIP bombs, XML DTDs, or spreadsheet formula payloads can exhaust host RAM, stall the UI, or trigger formula execution on CSV export.

## Decision
Centralize resource limits in `utils/limits.py` (`ResourcePolicy`) and enforce them across parsing, caching, visualization, and export:
1. **Upload and dimensional ceilings (`utils/limits.py`, `utils/parsing/`, `utils/paths/`):**
   - `MAX_UPLOAD_BYTES = 200 MB` per file; `MAX_AGGREGATE_UPLOAD_BYTES = 250 MB` across `MAX_UPLOAD_FILES = 20` files per batch.
   - `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`.
   - `MAX_DATAFRAME_MEMORY_BYTES = 400 MB` deep RAM (`memory_usage(index=True, deep=True).sum()`), checked per delimited chunk (`chunksize=25_000`) and post-parse.
   - `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000` guard against CPython string heap amplification.
2. **Parser hardening (`utils/parsing/`, `utils/markup_parsing.py`, `utils/paths/`):**
   - Inspect `.xlsx` archives via `_check_zip_bomb()` (100 MB uncompressed ceiling and `>100:1` ratio above 50 MB).
   - Reject XML `<!DOCTYPE` and `<!ENTITY` via `_reject_dtd()` (expat SAX + UTF-16/UTF-32 byte scan) and bound nesting (`MAX_XML_DEPTH = 50`).
   - Stream JSON, Parquet, and delimited buffers bounded by `nrows`.
3. **Cache and chart caps (`utils/dataset_ui.py`, `utils/sampling.py`, `utils/charts.py`):**
   - `BoundedDatasetMemoryCache` caps cached frames at `256 MB` (`MAX_DATASET_CACHE_BYTES`) with LRU eviction and deep-copy-on-read isolation.
   - `sample_for_visualization` caps plots at `25_000` rows (`downsample_timeseries` preserves bucket min/max/endpoints); `sample_for_analysis` caps statistical checks at `50_000` rows.
4. **Export sanitization (`utils/frames.py`):**
   - `sanitize_for_csv_export()` prepends `'` to formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`) before writing CSVs.

## Alternatives Considered

### Relying Only on Streamlit's Upload Limit
- Pros: No custom parser wrappers.
- Cons: A 50 MB compressed `.xlsx` or sparse JSON can expand into gigabytes in RAM; default `pd.read_xml` / `pd.read_csv` do not block XXE or formula injection.
- Rejected: Fails under adversarial or malformed workstation files.

### Distributed Backends (Dask / Spark / Polars Cluster)
- Pros: Scales past workstation RAM.
- Cons: Heavy operational complexity incompatible with a single-container local workbench.
- Rejected: Out of scope for Caliper.

## Consequences
- Memory growth during ingestion, caching, and rendering remains bounded on workstations and single containers.
- Inputs exceeding 1,000,000 rows, 200 columns, 20,000,000 cells, or 400 MB deep RAM fail fast with `ValueError`.
- In-memory DataFrames remain unescaped so numerical computations are unaffected; `sanitize_for_csv_export()` escapes only on CSV/TSV export.

## Verification
- **Implementing modules:** [utils/limits.py](../../utils/limits.py), [utils/parsing/bounds.py](../../utils/parsing/bounds.py), [utils/parsing/delimited.py](../../utils/parsing/delimited.py), [utils/parsing/json_stream.py](../../utils/parsing/json_stream.py), [utils/parsing/structured.py](../../utils/parsing/structured.py), [utils/parsing/cache.py](../../utils/parsing/cache.py), [utils/paths/security.py](../../utils/paths/security.py), [utils/paths/readers.py](../../utils/paths/readers.py), [utils/markup_parsing.py](../../utils/markup_parsing.py), [utils/frames.py](../../utils/frames.py), [utils/dataset_ui.py](../../utils/dataset_ui.py)
- **Enforcing tests:** [tests/test_security_boundaries.py](../../tests/test_security_boundaries.py), [tests/test_ingestion_parsers.py](../../tests/test_ingestion_parsers.py), [tests/test_caching_and_performance.py](../../tests/test_caching_and_performance.py), [tests/test_audit_regressions.py](../../tests/test_audit_regressions.py)
