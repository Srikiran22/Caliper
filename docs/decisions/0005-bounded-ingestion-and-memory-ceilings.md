# ADR-005: Bounded local ingestion and memory limits

## Status
Accepted

## Date
2026-11-11

## Context
Caliper runs in a single Python/Streamlit process on a workstation or container. Unbounded CSV files, wide JSON payloads, high-cardinality string columns, `.xlsx` ZIP bombs, XML DTDs, or spreadsheet formulas can exhaust host RAM, freeze the UI, or trigger formula execution on CSV export.

## Decision
Keep resource limits in `utils/limits.py` (`ResourcePolicy`) and apply them across parsing, caching, charts, and exports:
1. Upload and dimensional limits (`utils/limits.py`, `utils/parsing/`, `utils/paths/`):
   - `MAX_UPLOAD_BYTES = 200 MB` per file; `MAX_AGGREGATE_UPLOAD_BYTES = 250 MB` across up to `MAX_UPLOAD_FILES = 20` files per batch.
   - `MAX_INGESTION_ROWS = 1_000_000`, `MAX_INGESTION_COLUMNS = 200`, `MAX_INGESTION_CELLS = 20_000_000`.
   - `MAX_DATAFRAME_MEMORY_BYTES = 400 MB` deep RAM (`memory_usage(index=True, deep=True).sum()`), checked per delimited chunk (`chunksize=25_000`) and after parsing.
   - `MAX_HIGH_CARDINALITY_STRING_CELLS = 5_000_000` to cap CPython string heap growth.
2. Parser checks (`utils/parsing/`, `utils/markup_parsing.py`, `utils/paths/`):
   - Inspect `.xlsx` archives with `_check_zip_bomb()` (100 MB uncompressed ceiling and `>100:1` ratio above 50 MB).
   - Reject XML `<!DOCTYPE` and `<!ENTITY` with `_reject_dtd()` (expat SAX + UTF-16/UTF-32 byte scan) and bound nesting (`MAX_XML_DEPTH = 50`).
   - Stream JSON, Parquet, and delimited buffers up to `nrows`.
3. Cache and chart caps (`utils/dataset_ui.py`, `utils/sampling.py`, `utils/charts.py`):
   - `BoundedDatasetMemoryCache` caps cached frames at `256 MB` (`MAX_DATASET_CACHE_BYTES`) with LRU eviction and deep-copy reads.
   - `sample_for_visualization` caps plots at `25_000` rows (`downsample_timeseries` preserves bucket min/max/endpoints); `sample_for_analysis` caps statistical checks at `50_000` rows.
4. Export escaping (`utils/frames.py`):
   - `sanitize_for_csv_export()` prepends `'` to formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`) before writing CSVs.

## Alternatives considered

### Relying only on Streamlit upload limits
Using default Streamlit limits avoids custom parser wrappers, but a 50 MB compressed `.xlsx` or sparse JSON expands into gigabytes in RAM, and raw `pd.read_xml` or `pd.read_csv` does not block XXE or formula injection. Rejected.

### Distributed backends (Dask, Spark, or Polars cluster)
Cluster engines scale beyond workstation RAM at the expense of operational setup incompatible with a single-container local tool. Out of scope for Caliper.

## Consequences
- Memory usage during ingestion, caching, and plotting stays bounded on workstations and containers.
- Inputs over 1,000,000 rows, 200 columns, 20,000,000 cells, or 400 MB deep RAM fail early with `ValueError`.
- In-memory DataFrames stay unescaped so statistics are unaffected; `sanitize_for_csv_export()` escapes only on CSV/TSV export.

## Verification
- Modules: [utils/limits.py](../../utils/limits.py), [utils/parsing/bounds.py](../../utils/parsing/bounds.py), [utils/parsing/delimited.py](../../utils/parsing/delimited.py), [utils/parsing/json_stream.py](../../utils/parsing/json_stream.py), [utils/parsing/structured.py](../../utils/parsing/structured.py), [utils/parsing/cache.py](../../utils/parsing/cache.py), [utils/paths/security.py](../../utils/paths/security.py), [utils/paths/readers.py](../../utils/paths/readers.py), [utils/markup_parsing.py](../../utils/markup_parsing.py), [utils/frames.py](../../utils/frames.py), [utils/dataset_ui.py](../../utils/dataset_ui.py)
- Tests: [tests/test_security_boundaries.py](../../tests/test_security_boundaries.py), [tests/test_ingestion_parsers.py](../../tests/test_ingestion_parsers.py), [tests/test_caching_and_performance.py](../../tests/test_caching_and_performance.py), [tests/test_audit_regressions.py](../../tests/test_audit_regressions.py)
