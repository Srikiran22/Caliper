# How to Manage Dataset Ingestion & Resource Limits

Caliper enforces uniform upload, dimension, string-heap, XML DTD, and ZIP-bomb ceilings through `caliper.io.read_tabular` (`caliper.io.limits.ResourcePolicy`).

## Built-in safety limits

| Limit | Default | Module Constant |
|---|---:|---|
| Maximum file size | `200 MB` | `ResourcePolicy.MAX_UPLOAD_BYTES` |
| Maximum batch aggregate bytes | `250 MB` (`20` files max) | `ResourcePolicy.MAX_AGGREGATE_UPLOAD_BYTES` / `MAX_UPLOAD_FILES` |
| Maximum rows / combined rows | `1,000,000` | `ResourcePolicy.MAX_INGESTION_ROWS` |
| Maximum columns | `200` | `ResourcePolicy.MAX_INGESTION_COLUMNS` |
| Maximum cells | `20,000,000` | `ResourcePolicy.MAX_INGESTION_CELLS` |
| Maximum DataFrame deep RAM | `400 MB` | `ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES` |
| High-cardinality string cell cap | `5,000,000` | `ResourcePolicy.MAX_HIGH_CARDINALITY_STRING_CELLS` |

## Bounded preview reads (`max_rows`)

To inspect schema or iterate safely without reading full files into memory:

```python
from caliper.io import read_tabular

sample_df = read_tabular("large_events.csv", max_rows=5_000)
```

## Working with Parquet and Excel

Install the `[data]` optional extra before ingesting `.parquet`, `.xlsx`, or `.xls`:

```bash
pip install "caliper[data]"
```

Missing optional dependencies raise `MissingOptionalDependencyError` (CLI exit code `2`). Unsupported suffixes in `caliper.io.read_tabular` raise `UnstructuredInputError`, while the optional Streamlit workbench reader (`workbench.data.readers`) adds `.xml`/`.html` table extraction and `.raw_text` previews for unstructured `.txt`/`.pdf`/non-tabular `.html` files.

## CSV formula injection defense

Sanitize untrusted string values before writing CSV/TSV exports opened in spreadsheets:

```python
from caliper.io.frames import sanitize_for_csv_export

safe_df = sanitize_for_csv_export(df)
safe_df.to_csv("export.csv", index=False)
```
