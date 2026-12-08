"""Structured (JSON, JSONL, Parquet) bounded readers with lazy optional imports."""

from __future__ import annotations

import io
import json
from typing import Any

import pandas as pd

from caliper.io import limits as default_limits
from caliper.io.frames import _decode_text_buffer, _sanitize_unhashable_cells
from caliper.io.json_stream import _stream_json_array, _stream_json_from_buffer
from caliper.io.limits import CSV_ENCODINGS, MissingOptionalDependencyError


def _materialize_json_records(records: list[Any], *, limits_mod: Any = None) -> pd.DataFrame:
    active_limits = limits_mod or default_limits
    unique_keys: set[Any] = set()
    for item in records:
        if isinstance(item, dict):
            unique_keys.update(item.keys())
            if len(unique_keys) > active_limits.MAX_INGESTION_COLUMNS:
                raise ValueError(
                    f"JSON dataset has {len(unique_keys):,}+ unique column keys, "
                    f"exceeding the maximum limit of {active_limits.MAX_INGESTION_COLUMNS} columns."
                )
    try:
        norm_df = pd.json_normalize(records)
        if records and norm_df.shape[1] == 0:
            norm_df = pd.DataFrame(records)
    except TypeError:
        norm_df = pd.DataFrame(records)
    return _sanitize_unhashable_cells(norm_df)


def _materialize_json_streamed(streamed: list[Any] | dict[str, list[Any]], *, limits_mod: Any = None) -> pd.DataFrame:
    active_limits = limits_mod or default_limits
    if isinstance(streamed, dict):
        if len(streamed) > active_limits.MAX_INGESTION_COLUMNS:
            raise ValueError(
                f"JSON dataset has {len(streamed):,} columns, "
                f"exceeding the maximum limit of {active_limits.MAX_INGESTION_COLUMNS} columns."
            )
        return _sanitize_unhashable_cells(pd.DataFrame(streamed))
    return _materialize_json_records(streamed, limits_mod=active_limits)


def _read_json_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    active_limits = limits_mod or default_limits
    buffer.seek(0)
    try:
        if nrows is not None and nrows > 0:
            streamed = _stream_json_from_buffer(buffer, nrows)
            if streamed is not None:
                return _materialize_json_streamed(streamed, limits_mod=active_limits)

        buf_size = 0
        if hasattr(buffer, "seek") and hasattr(buffer, "tell"):
            buffer.seek(0, 2)
            buf_size = buffer.tell()
            buffer.seek(0)

        if buf_size > 2 * 1024 * 1024:
            raise ValueError(
                f"JSON dataset exceeds bounded streaming capacity ({buf_size / (1024 * 1024):.1f} MB) "
                "and structure cannot be parsed incrementally. Maximum allowed for unstreamable JSON is 2 MB. "
                "Ensure the JSON root is an array of objects or columnar dictionary, or convert to JSON Lines / Parquet."
            )

        text = _decode_text_buffer(buffer)
        if nrows is not None and nrows > 0:
            streamed = _stream_json_array(text, nrows)
            if streamed is not None:
                return _materialize_json_streamed(streamed, limits_mod=active_limits)

        data = json.loads(text)
        if isinstance(data, dict):
            if (
                len(data) > 0
                and all(isinstance(v, list) for v in data.values())
                and len({len(v) for v in data.values()}) == 1
                and all(not any(isinstance(x, dict) for x in v) for v in data.values())
            ):
                if len(data) > active_limits.MAX_INGESTION_COLUMNS:
                    raise ValueError(
                        f"JSON dataset has {len(data):,} columns, "
                        f"exceeding the maximum limit of {active_limits.MAX_INGESTION_COLUMNS} columns."
                    )
                if nrows is not None and nrows > 0:
                    data = {k: v[:nrows] for k, v in data.items()}
                return _sanitize_unhashable_cells(pd.DataFrame(data))

            record_list_keys = [
                k
                for k, v in data.items()
                if isinstance(v, list) and (len(v) == 0 or any(isinstance(x, dict) for x in v))
            ]
            if len(record_list_keys) > 1:
                raise ValueError(
                    f"Ambiguous JSON structure: multiple top-level record lists found ({', '.join(sorted(record_list_keys))}). "
                    "Extract the target list before ingestion."
                )
            data = data[record_list_keys[0]] if len(record_list_keys) == 1 else [data]

        if isinstance(data, list):
            if nrows is not None and len(data) > nrows:
                data = data[:nrows]
            return _materialize_json_records(data, limits_mod=active_limits)
    except ValueError:
        raise
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"Failed to parse JSON dataset: {exc}") from exc
    return pd.DataFrame()


def _inspect_jsonl_header_width(
    buffer: io.BytesIO | io.IOBase | Any,
    *,
    nrows: int | None = None,
    limits_mod: Any = None,
) -> None:
    """Enforce per-line byte size and multi-line column width bounds before JSONL parsing."""
    active_limits = limits_mod or default_limits
    max_cols = active_limits.MAX_INGESTION_COLUMNS
    max_line_bytes = getattr(active_limits, "MAX_JSONL_LINE_BYTES", default_limits.MAX_JSONL_LINE_BYTES)
    seen_keys: set[str] = set()
    rows_inspected = 0
    try:
        buffer.seek(0)
        while True:
            if nrows is not None and nrows > 0 and rows_inspected >= nrows:
                break
            raw_line = buffer.readline(max_line_bytes + 1)
            if not raw_line:
                break
            if len(raw_line) > max_line_bytes:
                raise ValueError(
                    f"JSONL line {rows_inspected + 1:,} exceeds maximum line size limit of {max_line_bytes:,} bytes."
                )
            stripped = raw_line.strip()
            if not stripped:
                continue
            rows_inspected += 1
            try:
                obj = json.loads(stripped.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if len(obj) > max_cols:
                    raise ValueError(
                        f"Dataset contains {len(obj):,} columns on line {rows_inspected:,}, which exceeds the maximum "
                        f"supported limit of {max_cols} columns. Filter or transpose the file before ingestion."
                    )
                seen_keys.update(str(k) for k in obj)
                if len(seen_keys) > max_cols:
                    raise ValueError(
                        f"Dataset contains {len(seen_keys):,}+ columns across JSONL lines, which exceeds the maximum "
                        f"supported limit of {max_cols} columns. Filter or transpose the file before ingestion."
                    )
    except ValueError:
        raise
    except Exception:
        pass
    finally:
        buffer.seek(0)


def _read_jsonl_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    _inspect_jsonl_header_width(buffer, nrows=nrows, limits_mod=limits_mod)
    last_error = None
    for encoding in CSV_ENCODINGS:
        try:
            buffer.seek(0)
            df = pd.read_json(buffer, lines=True, nrows=nrows, encoding=encoding)
            return _sanitize_unhashable_cells(df)
        except UnicodeDecodeError as error:
            last_error = error
        except (ValueError, TypeError):
            break
    if last_error:
        raise last_error
    buffer.seek(0)
    df = pd.read_json(buffer, lines=True, nrows=nrows)
    return _sanitize_unhashable_cells(df)


def _read_parquet_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    active_limits = limits_mod or default_limits
    policy = active_limits.ResourcePolicy
    buffer.seek(0)
    effective_limit = nrows if (nrows is not None and nrows > 0) else active_limits.MAX_INGESTION_ROWS
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "Parquet support requires the optional 'data' extra (`pip install \"caliper[data]\"`)."
        ) from exc

    try:
        pf = pq.ParquetFile(buffer)
        total_rows = pf.metadata.num_rows
        total_cols = pf.metadata.num_columns
        if nrows is None and total_rows > active_limits.MAX_INGESTION_ROWS:
            raise ValueError(
                f"Parquet dataset contains {total_rows:,} rows, which exceeds the maximum supported limit "
                f"of {active_limits.MAX_INGESTION_ROWS:,} rows. Filter or split the file before ingestion."
            )
        if total_cols > active_limits.MAX_INGESTION_COLUMNS:
            raise ValueError(
                f"Parquet dataset contains {total_cols:,} columns, which exceeds the maximum supported limit "
                f"of {active_limits.MAX_INGESTION_COLUMNS} columns. Filter or transpose the file before ingestion."
            )
        if nrows is None and (total_rows * total_cols) > active_limits.MAX_INGESTION_CELLS:
            raise ValueError(
                f"Parquet dataset contains {total_rows * total_cols:,} cells ({total_rows:,} rows × {total_cols:,} columns), "
                f"which exceeds the maximum supported limit of {active_limits.MAX_INGESTION_CELLS:,} cells. "
                "Filter, sample, or split the file before ingestion."
            )
        if total_rows == 0 or (nrows is not None and nrows == 0):
            return _sanitize_unhashable_cells(pf.schema_arrow.empty_table().to_pandas())

        target_rows = min(total_rows, effective_limit)
        frames: list[pd.DataFrame] = []
        count = 0
        running_bytes = 0
        batch_size = max(1, min(target_rows, 10000))
        for batch in pf.iter_batches(batch_size=batch_size):
            batch_df = batch.to_pandas()
            if count + len(batch_df) > target_rows:
                batch_df = batch_df.head(target_rows - count)
            running_bytes += int(batch_df.memory_usage(index=True, deep=True).sum())
            if running_bytes > policy.MAX_DATAFRAME_MEMORY_BYTES:
                raise ValueError(
                    f"Parquet dataset in-memory footprint exceeds the maximum allowed memory budget "
                    f"of {policy.MAX_DATAFRAME_MEMORY_BYTES // (1024 * 1024)} MB."
                )
            frames.append(batch_df)
            count += len(batch_df)
            if count >= target_rows:
                break
        if frames:
            combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
            return _sanitize_unhashable_cells(combined)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to read Parquet dataset safely: {exc}") from exc
    return pd.DataFrame()
