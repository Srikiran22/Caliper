"""Streamlit TTL-cached DataFrame loader."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import limits
from utils.frames import normalize_and_deduplicate_columns
from utils.limits import ResourcePolicy
from utils.markup_parsing import _read_html_from_buffer, _read_xml_from_buffer
from utils.parsing.delimited import _read_csv_from_buffer, _read_tsv_from_buffer
from utils.parsing.structured import _read_json_from_buffer, _read_parquet_from_buffer
from utils.paths.security import enforce_size_limit


@st.cache_data(ttl=3600, max_entries=50, show_spinner=False)
def cached_load_dataframe(file_payload: bytes | str, file_name: str) -> pd.DataFrame:
    """Memory-bounded, TTL-cached DataFrame parser supporting multiple tabular extensions."""
    raw_bytes = file_payload if isinstance(file_payload, (bytes, bytearray)) else file_payload.encode("utf-8")
    enforce_size_limit(len(raw_bytes), label=f"Dataset '{Path(file_name).name}'")
    buf = io.BytesIO(raw_bytes)
    ext = Path(file_name).suffix.lower()
    fetch_rows = limits.MAX_INGESTION_ROWS + 1
    if ext == ".tsv":
        df = _read_tsv_from_buffer(buf, nrows=fetch_rows)
    elif ext in (".json", ".jsonl", ".ndjson"):
        df = _read_json_from_buffer(buf, nrows=fetch_rows)
    elif ext == ".parquet":
        df = _read_parquet_from_buffer(buf)
    elif ext == ".xml":
        df = _read_xml_from_buffer(buf, nrows=fetch_rows)
    elif ext in (".html", ".htm"):
        df = _read_html_from_buffer(buf, nrows=fetch_rows)
    else:
        df = _read_csv_from_buffer(buf, nrows=fetch_rows)

    if df is not None:
        if len(df) > limits.MAX_INGESTION_ROWS:
            raise ValueError(f"Dataset exceeds row limit ({len(df):,} > {limits.MAX_INGESTION_ROWS:,}).")
        if df.shape[1] > limits.MAX_INGESTION_COLUMNS:
            raise ValueError(f"Dataset exceeds column limit ({df.shape[1]:,} > {limits.MAX_INGESTION_COLUMNS:,}).")
        total_cells = len(df) * df.shape[1]
        if total_cells > limits.MAX_INGESTION_CELLS:
            raise ValueError(f"Dataset exceeds cell limit ({total_cells:,} > {limits.MAX_INGESTION_CELLS:,}).")
        mem_usage = int(df.memory_usage(index=True, deep=True).sum())
        if mem_usage > ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES:
            raise ValueError(
                f"Loaded DataFrame exceeds memory budget ({mem_usage} > {ResourcePolicy.MAX_DATAFRAME_MEMORY_BYTES} bytes)"
            )
        return normalize_and_deduplicate_columns(df)
    return df
