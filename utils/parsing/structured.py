"""Structured (JSON, JSONL, Parquet) wrappers plus PDF extraction parser."""

from __future__ import annotations

import io
from typing import IO, Any, cast

import pandas as pd

from caliper.io import structured as _core_structured
from utils import limits
from utils.limits import UnstructuredInputError
from utils.logsys import get_logger

logger = get_logger("Parsing")

MAX_PDF_PAGES = 30
MAX_PDF_EXTRACT_CHARS = 50_000


def _materialize_json_records(records: list[Any]) -> pd.DataFrame:
    return _core_structured._materialize_json_records(records, limits_mod=limits)


def _materialize_json_streamed(streamed: list[Any] | dict[str, list[Any]]) -> pd.DataFrame:
    return _core_structured._materialize_json_streamed(streamed, limits_mod=limits)


def _read_json_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    return _core_structured._read_json_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _inspect_jsonl_header_width(buffer: io.BytesIO | io.IOBase | Any) -> None:
    return _core_structured._inspect_jsonl_header_width(buffer, limits_mod=limits)


def _read_jsonl_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    return _core_structured._read_jsonl_from_buffer(buffer, nrows=nrows, limits_mod=limits)


def _read_parquet_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    return _core_structured._read_parquet_from_buffer(buffer, nrows=nrows, limits_mod=limits)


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
    extracted = "\n".join(pages_text)
    raise UnstructuredInputError(
        "PDF documents do not contain a structured tabular schema.",
        raw_text=extracted[:MAX_PDF_EXTRACT_CHARS],
        filename=filename,
    )


_read_json_buffer = _read_json_from_buffer
_read_parquet_buffer = _read_parquet_from_buffer
