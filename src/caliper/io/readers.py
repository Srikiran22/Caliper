"""Standalone bounded tabular dataset reader for the Caliper SDK and CLI."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
from typing import Any

import pandas as pd

from caliper.io import limits as default_limits
from caliper.io.bounds import _inspect_delimited_header_width
from caliper.io.delimited import _read_csv_from_buffer, _read_delimited_buffer, _read_tsv_from_buffer
from caliper.io.frames import normalize_and_deduplicate_columns
from caliper.io.limits import CSV_ENCODINGS, MissingOptionalDependencyError, UnstructuredInputError
from caliper.io.security import _check_zip_bomb, enforce_size_limit
from caliper.io.structured import (
    _read_json_from_buffer,
    _read_jsonl_from_buffer,
    _read_parquet_from_buffer,
)


def coerce_source_buffer(source: Any, name: str, *, limits_mod: Any = None) -> Any:
    """Normalize a path, string, bytes, or stream into a size-checked readable buffer."""
    if isinstance(source, str):
        payload_bytes = source.encode("utf-8")
        enforce_size_limit(len(payload_bytes), label=f"File '{name}'", limits_mod=limits_mod)
        return io.BytesIO(payload_bytes)
    if isinstance(source, io.StringIO):
        payload_bytes = source.getvalue().encode("utf-8")
        enforce_size_limit(len(payload_bytes), label=f"File '{name}'", limits_mod=limits_mod)
        return io.BytesIO(payload_bytes)
    if isinstance(source, (bytes, bytearray)):
        enforce_size_limit(len(source), label=f"File '{name}'", limits_mod=limits_mod)
        return io.BytesIO(source)

    if hasattr(source, "size"):
        enforce_size_limit(source.size, label=f"File '{name}'", limits_mod=limits_mod)
    elif hasattr(source, "fileno"):
        with contextlib.suppress(OSError, io.UnsupportedOperation):
            enforce_size_limit(os.fstat(source.fileno()).st_size, label=f"File '{name}'", limits_mod=limits_mod)
    elif hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            cur_pos = source.tell()
            source.seek(0, io.SEEK_END)
            stream_len = source.tell()
            source.seek(cur_pos)
            enforce_size_limit(stream_len, label=f"File '{name}'", limits_mod=limits_mod)
        except (OSError, io.UnsupportedOperation, AttributeError):
            pass
    if hasattr(source, "seek"):
        source.seek(0)
    return source


_coerce_source_buffer = coerce_source_buffer


def _read_delimited_with_width_guard(
    buffer: Any,
    delimiter: str,
    fetch_rows: int,
    limit_check: bool,
    max_cells: int,
    reader_fn: Any,
    *,
    limits_mod: Any = None,
    **reader_kwargs: Any,
) -> pd.DataFrame:
    num_cols = 1
    for encoding in CSV_ENCODINGS:
        try:
            num_cols = _inspect_delimited_header_width(buffer, encoding, sep=delimiter, limits_mod=limits_mod)
            break
        except UnicodeDecodeError:
            continue
    max_cell_rows = (max_cells // max(1, num_cols)) + 1
    effective_rows = min(fetch_rows, max_cell_rows) if limit_check else fetch_rows
    return reader_fn(buffer, nrows=effective_rows, **reader_kwargs)


def enforce_tabular_limits(
    *,
    row_count: int,
    col_count: int,
    deep_bytes: int,
    max_rows: int | None,
    max_cols: int,
    max_cells: int | None,
    max_memory_bytes: int | None = None,
) -> None:
    """Enforce row, column, cell, and deep RAM ingestion limits uniformly."""
    mem_limit = (
        max_memory_bytes if max_memory_bytes is not None else default_limits.ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES
    )
    if max_rows is not None and row_count > max_rows:
        raise ValueError(
            f"Dataset contains over {max_rows:,} rows, which exceeds the maximum supported limit "
            f"of {max_rows:,} rows. Filter or split the file before ingestion."
        )
    if col_count > max_cols:
        raise ValueError(
            f"Dataset contains {col_count:,} columns, which exceeds the maximum supported limit "
            f"of {max_cols} columns. Filter or transpose the file before ingestion."
        )
    total_cells = row_count * col_count
    if max_cells is not None and total_cells > max_cells:
        raise ValueError(
            f"Dataset contains {total_cells:,} cells ({row_count:,} rows × {col_count:,} columns), "
            f"which exceeds the maximum supported limit of {max_cells:,} cells. "
            "Filter, sample, or split the dataset before ingestion."
        )
    if deep_bytes > mem_limit:
        raise ValueError(
            f"Dataset in-memory footprint ({deep_bytes / (1024 * 1024):.1f} MB) exceeds "
            f"the maximum allowed memory budget of {mem_limit // (1024 * 1024)} MB. "
            "Filter, sample, or downcast columns before ingestion."
        )


_enforce_tabular_limits = enforce_tabular_limits


def _read_excel_from_buffer(
    buffer: Any,
    *,
    suffix: str,
    fetch_rows: int,
    limits_mod: Any = None,
) -> pd.DataFrame:
    if suffix == ".xlsx":
        try:
            import openpyxl  # noqa: F401
        except ImportError as exc:
            raise MissingOptionalDependencyError(
                "Excel (.xlsx) support requires the optional 'data' extra (`pip install \"caliper[data]\"`)."
            ) from exc
        _check_zip_bomb(buffer, max_uncompressed_bytes=100 * 1024 * 1024, limits_mod=limits_mod)
    elif suffix == ".xls":
        try:
            import xlrd  # noqa: F401
        except ImportError as exc:
            raise MissingOptionalDependencyError(
                "Legacy Excel (.xls) support requires the optional 'data' extra (`pip install \"caliper[data]\"`)."
            ) from exc
    if hasattr(buffer, "seek"):
        buffer.seek(0)
    try:
        return pd.read_excel(buffer, nrows=fetch_rows)
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            f"Excel ({suffix}) support requires the optional 'data' extra (`pip install \"caliper[data]\"`)."
        ) from exc


def read_tabular(
    source: Any,
    filename: str | None = None,
    max_rows: int | None = None,
    sep: str | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    """Read a tabular dataset safely under centralized byte, row, column, and RAM bounds.

    Supports CSV, TSV, JSON, JSONL, NDJSON, Parquet (``caliper[data]``), and Excel
    (``caliper[data]``). XML, HTML, TXT, PDF, and SQLite handling lives in the
    optional Streamlit workbench reader.

    Args:
        source: Filesystem path, binary/text file-like stream, or ``bytes``.
        filename: Explicit filename used to infer format when ``source`` is a stream or bytes.
        max_rows: Optional positive row limit capping records read.
        sep: Optional explicit delimiter overriding suffix-based CSV/TSV sniffing.
        limits_mod: Optional override module supplying resource constants (defaults to
            :mod:`caliper.io.limits`).

    Returns:
        DataFrame with normalized, deduplicated column headers.

    Raises:
        FileNotFoundError: If a path ``source`` does not exist.
        IsADirectoryError: If a path ``source`` points to a directory.
        ValueError: If size, dimension, memory, or ZIP-bomb guards are exceeded.
        UnstructuredInputError: If the file format is unsupported by the headless reader.
        MissingOptionalDependencyError: If Parquet or Excel extras are not installed.
    """
    active_limits = limits_mod or default_limits
    if isinstance(source, (str, Path)) and filename is None:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Expected a file path, got directory: {path}")
        with path.open("rb") as handle:
            return read_tabular(handle, filename=path.name, max_rows=max_rows, sep=sep, limits_mod=active_limits)

    name = Path(str(filename or getattr(source, "name", "dataset.csv"))).name
    suffix = Path(name).suffix.lower()
    buffer = _coerce_source_buffer(source, name, limits_mod=active_limits)

    max_ing_rows = active_limits.MAX_INGESTION_ROWS
    max_ing_cols = active_limits.MAX_INGESTION_COLUMNS
    max_ing_cells = active_limits.MAX_INGESTION_CELLS
    limit_check = max_rows is None
    fetch_rows = (max_ing_rows + 1) if max_rows is None else min(max_rows, max_ing_rows)

    if sep is not None:
        df = _read_delimited_with_width_guard(
            buffer,
            sep,
            fetch_rows,
            limit_check,
            max_ing_cells,
            _read_delimited_buffer,
            limits_mod=active_limits,
            sep=sep,
        )
    elif suffix in {".csv", ""}:
        df = _read_delimited_with_width_guard(
            buffer,
            ",",
            fetch_rows,
            limit_check,
            max_ing_cells,
            _read_csv_from_buffer,
            limits_mod=active_limits,
        )
    elif suffix == ".tsv":
        df = _read_delimited_with_width_guard(
            buffer,
            "\t",
            fetch_rows,
            limit_check,
            max_ing_cells,
            _read_tsv_from_buffer,
            limits_mod=active_limits,
        )
    elif suffix in {".xlsx", ".xls"}:
        df = _read_excel_from_buffer(buffer, suffix=suffix, fetch_rows=fetch_rows, limits_mod=active_limits)
    elif suffix == ".json":
        df = _read_json_from_buffer(buffer, nrows=fetch_rows, limits_mod=active_limits)
    elif suffix in {".jsonl", ".ndjson"}:
        df = _read_jsonl_from_buffer(buffer, nrows=fetch_rows, limits_mod=active_limits)
    elif suffix == ".parquet":
        df = _read_parquet_from_buffer(
            buffer,
            nrows=fetch_rows if not limit_check else None,
            limits_mod=active_limits,
        )
    else:
        raise UnstructuredInputError(
            f"Unsupported dataset format: {suffix or 'none'}",
            raw_text="",
            filename=name,
        )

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
        max_memory_bytes=active_limits.ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES,
    )
    return normalize_and_deduplicate_columns(df)


def load_tabular_frame(data: pd.DataFrame | Path | str) -> tuple[pd.DataFrame, Path | None]:
    """Load a DataFrame copy or bounded tabular file into memory alongside its resolved path."""
    if isinstance(data, pd.DataFrame):
        return data.copy(), None
    path = Path(data)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file path, got directory: {path}")
    with path.open("rb") as handle:
        return read_tabular(handle, filename=path.name), path
