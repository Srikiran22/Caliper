"""Lightweight row counting and unified bounded dataset/tabular readers."""

from __future__ import annotations

import contextlib
import csv
import io
import os
import sqlite3
from pathlib import Path
from typing import IO, Any, cast

import pandas as pd

from caliper.io import bounds as _core_bounds
from caliper.io import delimited as _core_delimited
from caliper.io import readers as _core_readers
from caliper.io import structured as _core_structured
from caliper.io.delimited import _read_delimited_text
from caliper.io.frames import _decode_text_buffer, normalize_and_deduplicate_columns
from workbench.config import limits
from workbench.config.limits import (
    CSV_ENCODINGS,
    DOCUMENT_EXTENSIONS,
    TEXT_EXTENSIONS,
    ResourcePolicy,
    UnstructuredInputError,
)
from workbench.config.logging import get_logger, log_event, timed_operation
from workbench.config.paths import resolve_dataset_path
from workbench.data.markup import MAX_TEXT_EXTRACT_CHARS, _read_html_from_buffer, _read_xml_from_buffer
from workbench.security.upload_guards import _check_zip_bomb, enforce_size_limit

MAX_PDF_PAGES = 30
MAX_PDF_EXTRACT_CHARS = 50_000


def _read_delimited_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    return _core_delimited._read_delimited_buffer(buffer, sep=sep, encoding=encoding, nrows=nrows, limits_mod=limits)


def _read_csv_from_buffer(buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None, sep: str | None = None) -> pd.DataFrame:
    return _core_delimited._read_csv_from_buffer(buffer, nrows=nrows, sep=sep, limits_mod=limits)


def _read_tsv_from_buffer(buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None) -> pd.DataFrame:
    return _core_delimited._read_tsv_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _read_json_from_buffer(buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None) -> pd.DataFrame:
    return _core_structured._read_json_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _read_jsonl_from_buffer(buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None) -> pd.DataFrame:
    return _core_structured._read_jsonl_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _read_parquet_from_buffer(buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None) -> pd.DataFrame:
    return _core_structured._read_parquet_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _inspect_delimited_header_width(buffer: io.BytesIO | io.IOBase | Any, encoding: str, sep: str = ",") -> int:
    return _core_bounds._inspect_delimited_header_width(buffer, encoding, sep=sep, limits_mod=limits)


def _read_pdf_from_buffer(buffer: io.BytesIO | io.IOBase | Any, filename: str = "") -> pd.DataFrame:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ValueError("PDF ingestion requires the optional 'pypdf' package (pip install pypdf).") from error

    buffer.seek(0)
    reader = PdfReader(cast(IO[Any], buffer))
    pages_text = []
    total_chars = 0
    for idx, page in enumerate(reader.pages):
        if idx >= MAX_PDF_PAGES or total_chars >= MAX_PDF_EXTRACT_CHARS:
            break
        text = page.extract_text() or ""
        pages_text.append(text)
        total_chars += len(text)
    extracted = "\n".join(pages_text)
    raise UnstructuredInputError(
        "PDF documents do not contain a structured tabular schema.",
        raw_text=extracted[:MAX_PDF_EXTRACT_CHARS],
        filename=filename,
    )

logger = get_logger("Paths")

_ROW_COUNT_CACHE: dict[tuple[str, int, int], int] = {}


def get_dataset_row_count(dataset: str) -> int | None:
    """Determine source row count without full dataset materialization."""
    path = resolve_dataset_path(dataset)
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
            import pyarrow.parquet as pq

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
        if suffix == ".xlsx":
            with path.open("rb") as archive_handle:
                _check_zip_bomb(archive_handle, max_uncompressed_bytes=100 * 1024 * 1024)
        try:
            import openpyxl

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
    for encoding in CSV_ENCODINGS:
        try:
            num_cols = _inspect_delimited_header_width(buffer, encoding, sep=delimiter)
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

    Formats without a native tabular structure raise ``UnstructuredInputError``
    carrying bounded extracted raw text.
    """
    if isinstance(source, (str, Path)) and filename is None:
        return read_dataset(source, max_rows=max_rows)

    name = Path(str(filename or getattr(source, "name", "dataset.csv"))).name
    suffix = Path(name).suffix.lower()
    with timed_operation(logger, "dataset_ingest", extension=suffix or "none") as op_fields:
        buffer = _coerce_source_buffer(source, name)
        if suffix in DOCUMENT_EXTENSIONS:
            return _read_pdf_from_buffer(buffer, filename=name)

        max_ing_rows = limits.MAX_INGESTION_ROWS
        max_ing_cols = limits.MAX_INGESTION_COLUMNS
        max_ing_cells = limits.MAX_INGESTION_CELLS

        limit_check = max_rows is None
        fetch_rows = (max_ing_rows + 1) if max_rows is None else min(max_rows, max_ing_rows)

        df = None
        if sep is not None:
            df = _read_delimited_with_width_guard(
                buffer, sep, fetch_rows, limit_check, max_ing_cells, _read_delimited_buffer, sep=sep
            )
        elif suffix in {".csv", ""}:
            df = _read_delimited_with_width_guard(
                buffer, ",", fetch_rows, limit_check, max_ing_cells, _read_csv_from_buffer
            )
        elif suffix == ".tsv":
            df = _read_delimited_with_width_guard(
                buffer, "\t", fetch_rows, limit_check, max_ing_cells, _read_tsv_from_buffer
            )
        elif suffix in {".xlsx", ".xls"}:
            df = _core_readers._read_excel_from_buffer(
                buffer, suffix=suffix, fetch_rows=fetch_rows, limits_mod=limits
            )
        elif suffix == ".json":
            df = _read_json_from_buffer(buffer, nrows=fetch_rows)
        elif suffix in {".jsonl", ".ndjson"}:
            df = _read_jsonl_from_buffer(buffer, nrows=fetch_rows)
        elif suffix == ".parquet":
            df = _read_parquet_from_buffer(buffer, nrows=fetch_rows if not limit_check else None)
        elif suffix == ".xml":
            df = _read_xml_from_buffer(buffer, nrows=fetch_rows)
        elif suffix in {".html", ".htm"}:
            df = _read_html_from_buffer(buffer, nrows=fetch_rows)
            if max_rows is not None and len(df) > max_rows:
                df = df.head(max_rows)
        elif suffix in TEXT_EXTENSIONS:
            buffer.seek(0)
            sample_text = _decode_text_buffer(io.BytesIO(buffer.read(65536)))

            delimited_candidate = _read_delimited_text(sample_text, nrows=fetch_rows)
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
                raise UnstructuredInputError(
                    "Plain text could not be parsed as a tabular dataset.",
                    raw_text=extracted[:MAX_TEXT_EXTRACT_CHARS],
                    filename=name,
                )
        else:
            raise UnstructuredInputError(
                f"Unsupported dataset format: {suffix or 'none'}",
                raw_text="",
                filename=name,
            )

        if df is not None:
            if not limit_check and max_rows is not None and len(df) > max_rows:
                df = df.head(max_rows)
            df_deep_bytes = int(df.memory_usage(index=True, deep=True).sum())
            _enforce_tabular_limits(
                row_count=len(df),
                col_count=df.shape[1],
                deep_bytes=df_deep_bytes,
                max_rows=max_ing_rows if limit_check else None,
                max_cols=max_ing_cols,
                max_cells=max_ing_cells if limit_check else None,
            )
            op_fields["row_count"] = len(df)
            op_fields["col_count"] = df.shape[1]
            op_fields["deep_bytes"] = df_deep_bytes
            return normalize_and_deduplicate_columns(df)
        raise UnstructuredInputError("Unsupported tabular payload.", raw_text="", filename=name)


def _enforce_tabular_limits(
    *,
    row_count: int,
    col_count: int,
    deep_bytes: int,
    max_rows: int | None,
    max_cols: int,
    max_cells: int | None,
    max_memory_bytes: int = ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES,
) -> None:
    """Enforce row, column, cell, and deep RAM ingestion limits uniformly."""
    if max_rows is not None and row_count > max_rows:
        log_event(logger, "WARNING", "dataset_rejected", reason="row_limit", row_count=row_count)
        raise ValueError(
            f"Dataset contains over {max_rows:,} rows, which exceeds the maximum supported limit "
            f"of {max_rows:,} rows. Filter or split the file before ingestion."
        )
    if col_count > max_cols:
        log_event(logger, "WARNING", "dataset_rejected", reason="column_limit", col_count=col_count)
        raise ValueError(
            f"Dataset contains {col_count:,} columns, which exceeds the maximum supported limit "
            f"of {max_cols} columns. Filter or transpose the file before ingestion."
        )
    total_cells = row_count * col_count
    if max_cells is not None and total_cells > max_cells:
        log_event(logger, "WARNING", "dataset_rejected", reason="cell_limit", cell_count=total_cells)
        raise ValueError(
            f"Dataset contains {total_cells:,} cells ({row_count:,} rows × {col_count:,} columns), "
            f"which exceeds the maximum supported limit of {max_cells:,} cells. "
            "Filter, sample, or split the dataset before ingestion."
        )
    if deep_bytes > max_memory_bytes:
        log_event(logger, "WARNING", "dataset_rejected", reason="memory_limit", deep_bytes=deep_bytes)
        raise ValueError(
            f"Dataset in-memory footprint ({deep_bytes / (1024 * 1024):.1f} MB) exceeds "
            f"the maximum allowed memory budget of {max_memory_bytes // (1024 * 1024)} MB. "
            "Filter, sample, or downcast columns before ingestion."
        )


_SQLITE_ALLOWED_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
})


def _sqlite_read_only_authorizer(
    action: int,
    _arg1: str | None,
    _arg2: str | None,
    _db_name: str | None,
    _trigger_name: str | None,
) -> int:
    """Permit strictly read-only SELECT queries; deny PRAGMA, ATTACH, and writes."""
    return sqlite3.SQLITE_OK if action in _SQLITE_ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _connect_sqlite_readonly(db_path: Path | str) -> sqlite3.Connection:
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise ValueError(f"SQLite database file not found: {db_path}")
    enforce_size_limit(resolved.stat().st_size, label=f"SQLite database '{resolved.name}'")
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    conn.set_authorizer(_sqlite_read_only_authorizer)
    return conn


def list_sqlite_tables(db_path: Path | str) -> list[str]:
    """List user tables in an uploaded SQLite database opened in read-only mode."""
    conn = _connect_sqlite_readonly(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        return [str(row[0]) for row in cursor.fetchall()]
    finally:
        conn.close()


def read_sqlite_query(db_path: Path | str, query: str) -> pd.DataFrame:
    """Execute a read-only SQLite SELECT query under full row, column, cell, and RAM caps."""
    if not query or not query.strip():
        raise ValueError("SQL query must not be empty.")
    conn = _connect_sqlite_readonly(db_path)
    try:
        max_rows = limits.MAX_INGESTION_ROWS
        max_cols = limits.MAX_INGESTION_COLUMNS
        max_cells = limits.MAX_INGESTION_CELLS

        chunks: list[pd.DataFrame] = []
        total_rows = 0
        running_mem = 0
        for chunk in pd.read_sql_query(query, conn, chunksize=25_000):
            total_rows += len(chunk)
            running_mem += int(chunk.memory_usage(index=True, deep=True).sum())
            _enforce_tabular_limits(
                row_count=total_rows,
                col_count=chunk.shape[1],
                deep_bytes=running_mem,
                max_rows=max_rows,
                max_cols=max_cols,
                max_cells=max_cells,
            )
            chunks.append(chunk)

        if not chunks:
            return pd.DataFrame()
        combined = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
        _enforce_tabular_limits(
            row_count=len(combined),
            col_count=combined.shape[1],
            deep_bytes=int(combined.memory_usage(index=True, deep=True).sum()),
            max_rows=max_rows,
            max_cols=max_cols,
            max_cells=max_cells,
        )
        return normalize_and_deduplicate_columns(combined)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise ValueError(f"SQLite query rejected or failed under read-only policy: {exc}") from exc
    finally:
        conn.close()


def read_dataset(dataset: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = resolve_dataset_path(str(dataset))
    enforce_size_limit(path.stat().st_size, label=f"Dataset '{path.name}'")
    with path.open("rb") as handle:
        return read_tabular(handle, filename=path.name, max_rows=max_rows)
