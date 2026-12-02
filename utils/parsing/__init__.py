"""Bounded tabular, structured, and markup ingestion parsers for Caliper."""

from __future__ import annotations

import pandas as pd

from utils import limits
from utils.markup_parsing import (
    _DTD_BYTE_PATTERNS,
    MAX_TEXT_EXTRACT_CHARS,
    MAX_XML_DEPTH,
    _detect_xml_encoding,
    _flatten_xml_element,
    _HTMLTableParser,
    _read_html_from_buffer,
    _read_xml_from_buffer,
    _reject_dtd,
    _TranscodingStream,
)
from utils.parsing.bounds import (
    _check_string_cardinality_amplification,
    _inspect_delimited_header_width,
    _read_chunked_delimited_buffer,
)
from utils.parsing.cache import cached_load_dataframe
from utils.parsing.delimited import (
    _detect_csv_delimiter,
    _read_csv_buffer,
    _read_csv_from_buffer,
    _read_delimited_buffer,
    _read_delimited_text,
    _read_tsv_from_buffer,
)
from utils.parsing.json_stream import _stream_json_array, _stream_json_from_buffer
from utils.parsing.structured import (
    MAX_PDF_EXTRACT_CHARS,
    MAX_PDF_PAGES,
    _inspect_jsonl_header_width,
    _read_json_buffer,
    _read_json_from_buffer,
    _read_jsonl_from_buffer,
    _read_parquet_buffer,
    _read_parquet_from_buffer,
    _read_pdf_from_buffer,
)

__all__ = [
    "MAX_PDF_EXTRACT_CHARS",
    "MAX_PDF_PAGES",
    "MAX_TEXT_EXTRACT_CHARS",
    "MAX_XML_DEPTH",
    "_DTD_BYTE_PATTERNS",
    "_HTMLTableParser",
    "_TranscodingStream",
    "_check_string_cardinality_amplification",
    "_detect_csv_delimiter",
    "_detect_xml_encoding",
    "_flatten_xml_element",
    "_inspect_delimited_header_width",
    "_inspect_jsonl_header_width",
    "_read_chunked_delimited_buffer",
    "_read_csv_buffer",
    "_read_csv_from_buffer",
    "_read_delimited_buffer",
    "_read_delimited_text",
    "_read_html_from_buffer",
    "_read_json_buffer",
    "_read_json_from_buffer",
    "_read_jsonl_from_buffer",
    "_read_parquet_buffer",
    "_read_parquet_from_buffer",
    "_read_pdf_from_buffer",
    "_read_tsv_from_buffer",
    "_read_xml_from_buffer",
    "_reject_dtd",
    "_stream_json_array",
    "_stream_json_from_buffer",
    "cached_load_dataframe",
    "limits",
    "pd",
]
