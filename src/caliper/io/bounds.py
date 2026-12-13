"""Bounded delimited-file inspection and chunked streaming helpers."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from caliper.io import limits as default_limits


def _inspect_delimited_header_width(
    buffer: io.BytesIO | io.IOBase | Any,
    encoding: str,
    sep: str = ",",
    *,
    limits_mod: Any = None,
) -> int:
    """Inspect header column count before full parsing to reject overly wide files early."""
    active_limits = limits_mod or default_limits
    buffer.seek(0)
    try:
        hdr = pd.read_csv(buffer, sep=sep, encoding=encoding, nrows=0)
        if isinstance(hdr, list) and len(hdr) > 0 and hasattr(hdr[0], "columns"):
            num_cols = len(hdr[0].columns)
        elif hasattr(hdr, "columns"):
            num_cols = len(hdr.columns)
        elif isinstance(hdr, (list, tuple)):
            num_cols = len(hdr)
        else:
            num_cols = 1
        if num_cols > active_limits.MAX_INGESTION_COLUMNS:
            raise ValueError(
                f"Dataset contains {num_cols:,} columns, which exceeds the maximum supported limit "
                f"of {active_limits.MAX_INGESTION_COLUMNS} columns. Filter or transpose the file before ingestion."
            )
        return num_cols
    except (UnicodeDecodeError, pd.errors.EmptyDataError):
        return 1
    finally:
        buffer.seek(0)


def _check_string_cardinality_amplification(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str = "utf-8",
    max_rows: int | None = None,
    *,
    limits_mod: Any = None,
) -> None:
    """Reject large datasets whose sampled high-cardinality text would exceed the string-cell budget."""
    active_limits = limits_mod or default_limits
    policy = active_limits.ResourcePolicy
    try:
        if not (hasattr(buffer, "seek") and hasattr(buffer, "tell")):
            return
        buffer.seek(0, io.SEEK_END)
        total_bytes = buffer.tell()
        buffer.seek(0)

        if total_bytes <= 10 * 1024 * 1024:
            return

        sample_df = pd.read_csv(buffer, sep=sep, encoding=encoding, nrows=200)
        buffer.seek(0)
        if sample_df.empty or sample_df.shape[1] == 0 or len(sample_df) < 50:
            return

        string_cols = [
            c for c in sample_df.columns if pd.api.types.is_string_dtype(sample_df[c]) or sample_df[c].dtype == object
        ]
        if not string_cols:
            return

        high_card_cols = [c for c in string_cols if (sample_df[c].nunique() / max(1, len(sample_df))) >= 0.7]
        if high_card_cols:
            sample_bytes = max(1, len(sample_df.to_csv(sep=sep, index=False)))
            est_bytes_per_row = max(1.0, sample_bytes / len(sample_df))
            est_total_rows = min(
                max_rows or active_limits.MAX_INGESTION_ROWS,
                int(total_bytes / est_bytes_per_row),
            )
            est_high_card_cells = est_total_rows * len(high_card_cols)

            if est_high_card_cells > policy.MAX_HIGH_CARDINALITY_STRING_CELLS:
                raise ValueError(
                    f"Dataset contains an estimated {est_high_card_cells:,} memory-risk high-cardinality string cells across "
                    f"{len(high_card_cols)} columns, exceeding the memory-safety limit of "
                    f"{policy.MAX_HIGH_CARDINALITY_STRING_CELLS:,} cells. "
                    "High-cardinality text at this scale requires excessive RAM (>1.5 GB). "
                    "Filter, chunk, or downcast string columns before ingestion."
                )
    except (UnicodeDecodeError, pd.errors.ParserError):
        pass
    finally:
        buffer.seek(0)


def _read_chunked_delimited_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str = "utf-8",
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    """Read a delimited buffer in bounded chunks while enforcing row, cell, memory, and string limits."""
    active_limits = limits_mod or default_limits
    policy = active_limits.ResourcePolicy
    if nrows is not None and nrows <= 10_000:
        buffer.seek(0)
        return pd.read_csv(buffer, sep=sep, encoding=encoding, nrows=nrows)

    chunks: list[pd.DataFrame] = []
    accumulated_rows = 0
    accumulated_deep_bytes = 0
    accumulated_high_cardinality_cells = 0
    string_cols = None
    chunk_size = 25_000

    buffer.seek(0)
    reader = pd.read_csv(buffer, sep=sep, encoding=encoding, nrows=nrows, chunksize=chunk_size)
    for chunk in reader:
        chunk_len = len(chunk)
        if chunk_len == 0:
            continue

        accumulated_rows += chunk_len
        if accumulated_rows > active_limits.MAX_INGESTION_ROWS:
            raise ValueError(
                f"Dataset contains over {active_limits.MAX_INGESTION_ROWS:,} rows, which exceeds the maximum supported limit "
                f"of {active_limits.MAX_INGESTION_ROWS:,} rows. Filter or split the file before ingestion."
            )

        num_cols = chunk.shape[1]
        accumulated_cells = accumulated_rows * num_cols
        if accumulated_cells > active_limits.MAX_INGESTION_CELLS:
            raise ValueError(
                f"Dataset contains over {active_limits.MAX_INGESTION_CELLS:,} cells ({accumulated_rows:,} rows × {num_cols:,} columns), "
                f"which exceeds the maximum supported limit of {active_limits.MAX_INGESTION_CELLS:,} cells. "
                "Filter, sample, or split the dataset before ingestion."
            )

        if string_cols is None:
            string_cols = [
                c for c in chunk.columns if pd.api.types.is_string_dtype(chunk[c]) or chunk[c].dtype == object
            ]

        accumulated_deep_bytes += int(chunk.memory_usage(index=True, deep=True).sum())

        if string_cols and chunk_len >= 10:
            chunk_high_card_cells = sum(
                chunk[c].nunique() for c in string_cols if (chunk[c].nunique() / max(1, chunk_len)) >= 0.7
            )
            if chunk_high_card_cells > 0:
                accumulated_high_cardinality_cells += chunk_high_card_cells
                if accumulated_high_cardinality_cells > policy.MAX_HIGH_CARDINALITY_STRING_CELLS:
                    raise ValueError(
                        f"Dataset contains over {policy.MAX_HIGH_CARDINALITY_STRING_CELLS:,} "
                        "high-cardinality string cell observations across chunks, exceeding the memory-safety limit. "
                        "High-cardinality text at this scale requires excessive RAM (>1.5 GB). "
                        "Filter, chunk, or downcast string columns before ingestion."
                    )

        # Reserve 50% concatenation headroom once multiple chunks exist because pd.concat
        # holds the chunk list and the concatenated DataFrame concurrently in memory.
        effective_peak_bytes = int(accumulated_deep_bytes * 1.5) if chunks else accumulated_deep_bytes
        if effective_peak_bytes > policy.MAX_DATAFRAME_MEMORY_BYTES:
            raise ValueError(
                f"Dataset in-memory footprint (including concatenation headroom) exceeds the maximum allowed memory budget "
                f"of {policy.MAX_DATAFRAME_MEMORY_BYTES // (1024 * 1024)} MB. "
                "Filter, sample, or downcast columns before ingestion."
            )

        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame()
    if len(chunks) == 1:
        return chunks[0]

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    return df
