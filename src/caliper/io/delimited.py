"""Delimited (CSV, TSV, custom separator) and structured plain-text parsing."""

from __future__ import annotations

import csv
import io
from typing import Any

import pandas as pd

from caliper.io.bounds import (
    _check_string_cardinality_amplification,
    _inspect_delimited_header_width,
    _read_chunked_delimited_buffer,
)
from caliper.io.limits import CSV_ENCODINGS


def _detect_csv_delimiter(sample_text: str) -> str:
    """Infer ';', '\\t', or '|' when default comma parsing produces a single column."""
    sample_lines = [line for line in sample_text.splitlines() if line.strip()][:25]
    if not sample_lines:
        return ","

    best_delim = ","
    best_cols = 1
    for delim in (";", "\t", "|"):
        try:
            reader = csv.reader(io.StringIO("\n".join(sample_lines)), delimiter=delim)
            counts = [len(row) for row in reader if row]
            if not counts:
                continue
            first_count = counts[0]
            if first_count >= 2 and all(c == first_count for c in counts) and first_count > best_cols:
                best_cols = first_count
                best_delim = delim
        except Exception:
            continue
    return best_delim


def _read_delimited_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str | None = None,
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    """Read a delimited buffer using bounded chunked streaming across candidate encodings."""
    encodings_to_try = [encoding] if encoding else CSV_ENCODINGS
    last_error = None
    for enc in encodings_to_try:
        try:
            _inspect_delimited_header_width(buffer, enc, sep=sep, limits_mod=limits_mod)
            _check_string_cardinality_amplification(
                buffer, sep=sep, encoding=enc, max_rows=nrows, limits_mod=limits_mod
            )
            buffer.seek(0)
            return _read_chunked_delimited_buffer(
                buffer, sep=sep, encoding=enc, nrows=nrows, limits_mod=limits_mod
            )
        except UnicodeDecodeError as error:
            last_error = error
    if last_error:
        raise last_error
    raise ValueError(f"Unable to decode delimited data with delimiter '{sep}'.")


def _read_csv_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    sep: str | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    if sep is not None:
        return _read_delimited_buffer(buffer, sep=sep, nrows=nrows, limits_mod=limits_mod)

    last_error = None
    buffer.seek(0)
    sample_bytes = buffer.read(64 * 1024)
    buffer.seek(0)

    for encoding in CSV_ENCODINGS:
        try:
            sample_text = sample_bytes.decode(encoding, errors="replace")
            _inspect_delimited_header_width(buffer, encoding, sep=",", limits_mod=limits_mod)
            _check_string_cardinality_amplification(
                buffer, sep=",", encoding=encoding, max_rows=nrows, limits_mod=limits_mod
            )
            buffer.seek(0)
            df = _read_chunked_delimited_buffer(
                buffer, sep=",", encoding=encoding, nrows=nrows, limits_mod=limits_mod
            )
            if df.shape[1] == 1:
                detected_sep = _detect_csv_delimiter(sample_text)
                if detected_sep != ",":
                    buffer.seek(0)
                    _inspect_delimited_header_width(buffer, encoding, sep=detected_sep, limits_mod=limits_mod)
                    _check_string_cardinality_amplification(
                        buffer, sep=detected_sep, encoding=encoding, max_rows=nrows, limits_mod=limits_mod
                    )
                    buffer.seek(0)
                    df = _read_chunked_delimited_buffer(
                        buffer, sep=detected_sep, encoding=encoding, nrows=nrows, limits_mod=limits_mod
                    )
            return df
        except UnicodeDecodeError as error:
            last_error = error
    if last_error:
        raise last_error
    raise ValueError("Unable to decode CSV file.")


def _read_tsv_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    *,
    limits_mod: Any = None,
) -> pd.DataFrame:
    return _read_delimited_buffer(buffer, sep="\t", nrows=nrows, limits_mod=limits_mod)


def _read_delimited_text(text: str, nrows: int | None = None) -> pd.DataFrame | None:
    """Parse plain text as a table only when a standard delimiter is consistent across lines."""
    sample_lines = [line for line in text.splitlines() if line.strip()][:20]
    if len(sample_lines) < 2:
        return None

    try:
        dialect = csv.Sniffer().sniff("\n".join(sample_lines), delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        return None

    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, engine="python", nrows=nrows)
    except Exception:
        return None
    if df.shape[1] < 2 or df.isna().all().any():
        return None
    return df


_read_csv_buffer = _read_csv_from_buffer
