"""Structured (JSON, JSONL, Parquet) and PDF extraction parsers."""

from __future__ import annotations

import io
import json
from typing import IO, Any, cast

import pandas as pd

from utils import limits
from utils.frames import _decode_text_buffer, _sanitize_unhashable_cells
from utils.limits import CSV_ENCODINGS, UnstructuredInputError
from utils.logsys import get_logger
from utils.parsing.json_stream import _stream_json_array, _stream_json_from_buffer

logger = get_logger("Parsing")

MAX_PDF_PAGES = 30
MAX_PDF_EXTRACT_CHARS = 50_000


def _materialize_json_records(records: list[Any]) -> pd.DataFrame:
    unique_keys: set[Any] = set()
    for item in records:
        if isinstance(item, dict):
            unique_keys.update(item.keys())
            if len(unique_keys) > limits.MAX_INGESTION_COLUMNS:
                raise ValueError(
                    f"JSON dataset has {len(unique_keys):,}+ unique column keys, "
                    f"exceeding the maximum limit of {limits.MAX_INGESTION_COLUMNS} columns."
                )
    try:
        norm_df = pd.json_normalize(records)
        if records and norm_df.shape[1] == 0:
            norm_df = pd.DataFrame(records)
    except TypeError:
        norm_df = pd.DataFrame(records)
    return _sanitize_unhashable_cells(norm_df)


def _materialize_json_streamed(streamed: list[Any] | dict[str, list[Any]]) -> pd.DataFrame:
    if isinstance(streamed, dict):
        if len(streamed) > limits.MAX_INGESTION_COLUMNS:
            raise ValueError(
                f"JSON dataset has {len(streamed):,} columns, "
                f"exceeding the maximum limit of {limits.MAX_INGESTION_COLUMNS} columns."
            )
        return _sanitize_unhashable_cells(pd.DataFrame(streamed))
    return _materialize_json_records(streamed)


def _read_json_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    buffer.seek(0)
    try:
        if nrows is not None and nrows > 0:
            streamed = _stream_json_from_buffer(buffer, nrows)
            if streamed is not None:
                return _materialize_json_streamed(streamed)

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
                return _materialize_json_streamed(streamed)

        data = json.loads(text)
        if isinstance(data, dict):
            if (
                len(data) > 0
                and all(isinstance(v, list) for v in data.values())
                and len({len(v) for v in data.values()}) == 1
                and all(not any(isinstance(x, dict) for x in v) for v in data.values())
            ):
                if len(data) > limits.MAX_INGESTION_COLUMNS:
                    raise ValueError(
                        f"JSON dataset has {len(data):,} columns, "
                        f"exceeding the maximum limit of {limits.MAX_INGESTION_COLUMNS} columns."
                    )
                if nrows is not None and nrows > 0:
                    data = {k: v[:nrows] for k, v in data.items()}
                return _sanitize_unhashable_cells(pd.DataFrame(data))

            record_list_keys = [
                k for k, v in data.items()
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
            return _materialize_json_records(data)
    except ValueError:
        raise
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(f"Failed to parse JSON dataset: {exc}") from exc
    return pd.DataFrame()


def _inspect_jsonl_header_width(buffer: io.BytesIO | io.IOBase | Any) -> None:
    try:
        buffer.seek(0)
        first_line = buffer.readline()
        if first_line:
            first_obj = json.loads(first_line.decode("utf-8", errors="replace"))
            if isinstance(first_obj, dict) and len(first_obj) > limits.MAX_INGESTION_COLUMNS:
                raise ValueError(
                    f"Dataset contains {len(first_obj):,} columns, which exceeds the maximum supported limit "
                    f"of {limits.MAX_INGESTION_COLUMNS} columns. Filter or transpose the file before ingestion."
                )
    except ValueError:
        raise
    except Exception as exc:
        logger.debug("suppressed error in %s: %s", "_inspect_jsonl_header_width", exc)
    finally:
        buffer.seek(0)


def _read_jsonl_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    _inspect_jsonl_header_width(buffer)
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
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    buffer.seek(0)
    effective_limit = nrows if (nrows is not None and nrows > 0) else limits.MAX_INGESTION_ROWS
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(buffer)
        total_rows = pf.metadata.num_rows
        total_cols = pf.metadata.num_columns
        if nrows is None and total_rows > limits.MAX_INGESTION_ROWS:
            raise ValueError(
                f"Parquet dataset contains {total_rows:,} rows, which exceeds the maximum supported limit "
                f"of {limits.MAX_INGESTION_ROWS:,} rows. Filter or split the file before ingestion."
            )
        if total_cols > limits.MAX_INGESTION_COLUMNS:
            raise ValueError(
                f"Parquet dataset contains {total_cols:,} columns, which exceeds the maximum supported limit "
                f"of {limits.MAX_INGESTION_COLUMNS} columns. Filter or transpose the file before ingestion."
            )
        if nrows is None and (total_rows * total_cols) > limits.MAX_INGESTION_CELLS:
            raise ValueError(
                f"Parquet dataset contains {total_rows * total_cols:,} cells ({total_rows:,} rows × {total_cols:,} columns), "
                f"which exceeds the maximum supported limit of {limits.MAX_INGESTION_CELLS:,} cells. "
                "Filter, sample, or split the file before ingestion."
            )
        if total_rows == 0 or (nrows is not None and nrows == 0):
            return _sanitize_unhashable_cells(pf.schema_arrow.empty_table().to_pandas())

        target_rows = min(total_rows, effective_limit)
        batches = []
        count = 0
        batch_size = max(1, min(target_rows, 10000))
        for batch in pf.iter_batches(batch_size=batch_size):
            batches.append(batch)
            count += len(batch)
            if count >= target_rows:
                break
        if batches:
            tbl = pa.Table.from_batches(batches)
            return _sanitize_unhashable_cells(tbl.to_pandas().head(target_rows))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to read Parquet dataset safely: {exc}") from exc
    return pd.DataFrame()


def _read_pdf_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, filename: str = ""
) -> pd.DataFrame:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ValueError(
            "PDF ingestion requires the optional 'pypdf' package (pip install pypdf)."
        ) from error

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

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        raise ValueError("No extractable text found in the PDF (it may be scanned images).")

    raise UnstructuredInputError(
        "PDF file contains unstructured text rather than a native table.",
        raw_text=full_text,
        filename=filename,
    )


_read_json_buffer = _read_json_from_buffer
_read_parquet_buffer = _read_parquet_from_buffer
