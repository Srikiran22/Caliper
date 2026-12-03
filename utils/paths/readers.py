"""Lightweight row counting and unified bounded dataset/tabular readers."""

from __future__ import annotations

import contextlib
import csv
import io
import os
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pyarrow.parquet as pq

from utils.frames import _decode_text_buffer, normalize_and_deduplicate_columns
from utils.limits import (
    CSV_ENCODINGS,
    DOCUMENT_EXTENSIONS,
    MAX_INGESTION_CELLS,
    MAX_INGESTION_COLUMNS,
    MAX_INGESTION_ROWS,
    TEXT_EXTENSIONS,
    AIConversionRequired,
    ResourcePolicy,
)
from utils.logsys import get_logger, log_event, timed_operation
from utils.parsing import (
    MAX_TEXT_EXTRACT_CHARS,
    _inspect_delimited_header_width,
    _read_csv_from_buffer,
    _read_delimited_buffer,
    _read_delimited_text,
    _read_html_from_buffer,
    _read_json_from_buffer,
    _read_jsonl_from_buffer,
    _read_parquet_from_buffer,
    _read_pdf_from_buffer,
    _read_tsv_from_buffer,
    _read_xml_from_buffer,
)
from utils.paths._compat import _limit_attr, _paths_attr
from utils.paths.resolution import resolve_dataset_path
from utils.paths.security import _check_zip_bomb, enforce_size_limit

logger = get_logger("Paths")

_ORIG_MAX_INGESTION_ROWS = MAX_INGESTION_ROWS
_ORIG_MAX_INGESTION_COLUMNS = MAX_INGESTION_COLUMNS
_ORIG_MAX_INGESTION_CELLS = MAX_INGESTION_CELLS

_ROW_COUNT_CACHE: dict[tuple[str, int, int], int] = {}


def get_dataset_row_count(dataset: str) -> int | None:
    """Determine source row count without full dataset materialization."""
    path = _paths_attr("resolve_dataset_path", resolve_dataset_path)(dataset)
    suffix = path.suffix.lower()

    try:
        st_stat = path.stat()
        cache_key = (str(path), st_stat.st_mtime_ns, st_stat.st_size)
        if cache_key in _ROW_COUNT_CACHE:
            return _ROW_COUNT_CACHE[cache_key]
    except OSError:
        cache_key = None

    row_count = None

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        try:
            with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f, delimiter=delimiter)
                header = next(reader, None)
                if header is None:
                    row_count = 0
                else:
                    row_count = sum(1 for row in reader if row and any(cell.strip() for cell in row))
        except Exception as exc:
            logger.debug("suppressed error in %s: %s", "get_dataset_row_count", exc)

    elif suffix == ".parquet":
        try:
            row_count = pq.read_metadata(path).num_rows
        except Exception as exc:
            logger.debug("suppressed error in %s: %s", "get_dataset_row_count", exc)

    elif suffix in {".jsonl", ".ndjson"}:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                row_count = sum(1 for line in f if line.strip())
        except Exception as exc:
            logger.debug("suppressed error in %s: %s", "get_dataset_row_count", exc)

    elif suffix in {".xlsx", ".xls"}:
        try:
            wb = openpyxl.load_workbook(path, read_only=True)
            sheet = wb.worksheets[0] if wb.worksheets else wb.active
            row_count = max(sheet.max_row - 1, 0) if sheet.max_row is not None else None
            wb.close()
        except Exception as exc:
            logger.debug("suppressed error in %s: %s", "get_dataset_row_count", exc)

    if cache_key is not None and row_count is not None:
        if len(_ROW_COUNT_CACHE) >= 256:
            _ROW_COUNT_CACHE.pop(next(iter(_ROW_COUNT_CACHE)), None)
        _ROW_COUNT_CACHE[cache_key] = row_count

    return row_count


def _coerce_source_buffer(source: Any, name: str) -> Any:
    if isinstance(source, str):
        enforce_size_limit(len(source.encode("utf-8")), label=f"File '{name}'")
        return io.BytesIO(source.encode("utf-8"))
    if isinstance(source, io.StringIO):
        payload_bytes = source.getvalue().encode("utf-8")
        enforce_size_limit(len(payload_bytes), label=f"File '{name}'")
        return io.BytesIO(payload_bytes)
    if isinstance(source, (bytes, bytearray)):
        enforce_size_limit(len(source), label=f"File '{name}'")
        return io.BytesIO(source)

    if hasattr(source, "size"):
        enforce_size_limit(source.size, label=f"File '{name}'")
    elif hasattr(source, "fileno"):
        with contextlib.suppress(OSError, io.UnsupportedOperation):
            enforce_size_limit(os.fstat(source.fileno()).st_size, label=f"File '{name}'")
    elif hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            cur_pos = source.tell()
            source.seek(0, io.SEEK_END)
            stream_len = source.tell()
            source.seek(cur_pos)
            enforce_size_limit(stream_len, label=f"File '{name}'")
        except (OSError, io.UnsupportedOperation, AttributeError):
            pass
    if hasattr(source, "seek"):
        source.seek(0)
    return source


def _read_delimited_with_width_guard(
    buffer: Any,
    delimiter: str,
    fetch_rows: int,
    limit_check: bool,
    max_cells: int,
    reader_fn: Any,
    **reader_kwargs: Any,
) -> pd.DataFrame:
    num_cols = 1
    inspect_fn = _paths_attr("_inspect_delimited_header_width", _inspect_delimited_header_width)
    for encoding in CSV_ENCODINGS:
        try:
            num_cols = inspect_fn(buffer, encoding, sep=delimiter)
            break
        except UnicodeDecodeError:
            continue
    max_cell_rows = (max_cells // max(1, num_cols)) + 1
    effective_rows = min(fetch_rows, max_cell_rows) if limit_check else fetch_rows
    return reader_fn(buffer, nrows=effective_rows, **reader_kwargs)


def read_tabular(
    source: Any,
    filename: str | None = None,
    max_rows: int | None = None,
    sep: str | None = None,
) -> pd.DataFrame:
    """Read a supported dataset from a path, file-like object, or bytes.

    Formats without a native tabular structure raise ``AIConversionRequired``
    carrying bounded extracted raw text.
    """
    if isinstance(source, (str, Path)) and filename is None:
        return read_dataset(source, max_rows=max_rows)

    name = Path(str(filename or getattr(source, "name", "dataset.csv"))).name
    suffix = Path(name).suffix.lower()
    with timed_operation(logger, "dataset_ingest", extension=suffix or "none") as op_fields:
        buffer = _coerce_source_buffer(source, name)
        if suffix in DOCUMENT_EXTENSIONS:
            return _paths_attr("_read_pdf_from_buffer", _read_pdf_from_buffer)(buffer, filename=name)

        max_ing_rows = _limit_attr("MAX_INGESTION_ROWS", _ORIG_MAX_INGESTION_ROWS)
        max_ing_cols = _limit_attr("MAX_INGESTION_COLUMNS", _ORIG_MAX_INGESTION_COLUMNS)
        max_ing_cells = _limit_attr("MAX_INGESTION_CELLS", _ORIG_MAX_INGESTION_CELLS)

        limit_check = max_rows is None
        fetch_rows = (max_ing_rows + 1) if limit_check else min(max_rows, max_ing_rows)

        df = None
        if sep is not None:
            reader = _paths_attr("_read_delimited_buffer", _read_delimited_buffer)
            df = _read_delimited_with_width_guard(buffer, sep, fetch_rows, limit_check, max_ing_cells, reader, sep=sep)
        elif suffix in {".csv", ""}:
            reader = _paths_attr("_read_csv_from_buffer", _read_csv_from_buffer)
            df = _read_delimited_with_width_guard(buffer, ",", fetch_rows, limit_check, max_ing_cells, reader)
        elif suffix == ".tsv":
            reader = _paths_attr("_read_tsv_from_buffer", _read_tsv_from_buffer)
            df = _read_delimited_with_width_guard(buffer, "\t", fetch_rows, limit_check, max_ing_cells, reader)
        elif suffix in {".xlsx", ".xls"}:
            if suffix == ".xlsx":
                _paths_attr("_check_zip_bomb", _check_zip_bomb)(buffer, max_uncompressed_bytes=100 * 1024 * 1024)
            if hasattr(buffer, "seek"):
                buffer.seek(0)
            try:
                df = pd.read_excel(buffer, nrows=fetch_rows)
            except ImportError as exc:
                if suffix == ".xls" and "xlrd" in str(exc).lower():
                    raise ValueError(
                        "Legacy .xls Excel format requires the 'xlrd' package (pip install xlrd>=2.0.1). "
                        "Alternatively, save or convert the file to modern .xlsx or .csv."
                    ) from exc
                raise
        elif suffix == ".json":
            df = _paths_attr("_read_json_from_buffer", _read_json_from_buffer)(buffer, nrows=fetch_rows)
        elif suffix in {".jsonl", ".ndjson"}:
            df = _paths_attr("_read_jsonl_from_buffer", _read_jsonl_from_buffer)(buffer, nrows=fetch_rows)
        elif suffix == ".parquet":
            df = _paths_attr("_read_parquet_from_buffer", _read_parquet_from_buffer)(
                buffer, nrows=fetch_rows if not limit_check else None
            )
        elif suffix == ".xml":
            df = _paths_attr("_read_xml_from_buffer", _read_xml_from_buffer)(buffer, nrows=fetch_rows)
        elif suffix in {".html", ".htm"}:
            df = _paths_attr("_read_html_from_buffer", _read_html_from_buffer)(buffer, nrows=fetch_rows)
            if max_rows is not None and len(df) > max_rows:
                df = df.head(max_rows)
        elif suffix in TEXT_EXTENSIONS:
            buffer.seek(0)
            sample_text = _decode_text_buffer(io.BytesIO(buffer.read(65536)))

            delimited_candidate = _paths_attr("_read_delimited_text", _read_delimited_text)(
                sample_text, nrows=fetch_rows
            )
            if delimited_candidate is not None:
                sample_lines = [line for line in sample_text.splitlines() if line.strip()][:20]
                try:
                    dialect = csv.Sniffer().sniff("\n".join(sample_lines), delimiters=",;\t|")
                    for encoding in CSV_ENCODINGS:
                        try:
                            buffer.seek(0)
                            df = pd.read_csv(buffer, sep=dialect.delimiter, encoding=encoding, nrows=fetch_rows)
                            break
                        except UnicodeDecodeError:
                            continue
                    if df is None:
                        buffer.seek(0)
                        df = pd.read_csv(buffer, sep=dialect.delimiter, nrows=fetch_rows)
                except Exception as exc:
                    logger.debug("suppressed error in %s: %s", "read_tabular", exc)

            if df is None:
                buffer.seek(0)
                extracted = _decode_text_buffer(io.BytesIO(buffer.read(MAX_TEXT_EXTRACT_CHARS * 4)))
                raise AIConversionRequired(
                    "Plain text could not be parsed as a table; AI conversion required.",
                    raw_text=extracted[:MAX_TEXT_EXTRACT_CHARS],
                    filename=name,
                )
        else:
            raise AIConversionRequired(
                f"Unsupported dataset format: {suffix or 'none'}",
                raw_text="",
                filename=name,
            )

        if df is not None:
            if limit_check and len(df) > max_ing_rows:
                log_event(logger, "WARNING", "dataset_rejected", reason="row_limit", row_count=len(df))
                raise ValueError(
                    f"Dataset contains over {max_ing_rows:,} rows, which exceeds the maximum supported limit "
                    f"of {max_ing_rows:,} rows. Filter or split the file before ingestion."
                )
            if not limit_check and max_rows is not None and len(df) > max_rows:
                df = df.head(max_rows)
            if df.shape[1] > max_ing_cols:
                log_event(logger, "WARNING", "dataset_rejected", reason="column_limit", col_count=df.shape[1])
                raise ValueError(
                    f"Dataset contains {df.shape[1]:,} columns, which exceeds the maximum supported limit "
                    f"of {max_ing_cols} columns. Filter or transpose the file before ingestion."
                )
            total_cells = len(df) * df.shape[1]
            if limit_check and total_cells > max_ing_cells:
                log_event(logger, "WARNING", "dataset_rejected", reason="cell_limit", cell_count=total_cells)
                raise ValueError(
                    f"Dataset contains {total_cells:,} cells ({len(df):,} rows × {df.shape[1]:,} columns), "
                    f"which exceeds the maximum supported limit of {max_ing_cells:,} cells. "
                    "Filter, sample, or split the dataset before ingestion."
                )
            df_deep_bytes = int(df.memory_usage(index=True, deep=True).sum())
            if limit_check and df_deep_bytes > ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES:
                log_event(logger, "WARNING", "dataset_rejected", reason="memory_limit", deep_bytes=df_deep_bytes)
                raise ValueError(
                    f"Dataset in-memory footprint ({df_deep_bytes / (1024 * 1024):.1f} MB) exceeds "
                    f"the maximum allowed memory budget of {ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES // (1024 * 1024)} MB. "
                    "Filter, sample, or downcast columns before ingestion."
                )
            op_fields["row_count"] = len(df)
            op_fields["col_count"] = df.shape[1]
            op_fields["deep_bytes"] = df_deep_bytes
            return normalize_and_deduplicate_columns(df)
        raise AIConversionRequired("Unsupported tabular payload.", raw_text="", filename=name)


def read_dataset(dataset: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = _paths_attr("resolve_dataset_path", resolve_dataset_path)(str(dataset))
    enforce_size_limit(path.stat().st_size, label=f"Dataset '{path.name}'")
    with path.open("rb") as handle:
        return _paths_attr("read_tabular", read_tabular)(handle, filename=path.name, max_rows=max_rows)
