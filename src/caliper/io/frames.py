"""Frame normalization helpers shared by ingestion, export, and reporting."""

from __future__ import annotations

import codecs
import json
import math
from typing import Any, overload

import numpy as np
import pandas as pd

from caliper.io.limits import CSV_ENCODINGS


def decode_text_buffer(buffer: Any, max_bytes: int | None = None) -> str:
    """Decode text bytes using BOM-aware Unicode detection and Caliper's encoding fallbacks."""
    buffer.seek(0)
    raw = bytes(buffer.read() if max_bytes is None else buffer.read(max_bytes))
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        try:
            return raw.decode("utf-32")
        except UnicodeDecodeError:
            pass
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    elif raw.startswith(codecs.BOM_UTF8):
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            pass
    for encoding in CSV_ENCODINGS:
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _decode_text_buffer(buffer: Any, max_bytes: int | None = None) -> str:
    return decode_text_buffer(buffer, max_bytes=max_bytes)


def _serialize_cell(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, set):
        return json.dumps(sorted(value))
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def normalize_and_deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to stripped strings and deduplicate collisions."""
    if df is None or not hasattr(df, "columns"):
        return df
    used_names: set[str] = set()
    counts: dict[str, int] = {}
    unique_columns: list[str] = []
    for col in df.columns:
        name = str(col).strip() or "unnamed"
        if name not in used_names:
            candidate = name
            counts[name] = 1
        else:
            count = counts.get(name, 1) + 1
            candidate = f"{name}_{count}"
            while candidate in used_names:
                count += 1
                candidate = f"{name}_{count}"
            counts[name] = count
        used_names.add(candidate)
        unique_columns.append(candidate)
    df.columns = unique_columns
    return df


def sanitize_unhashable_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Serialize list/dict/array cells into deterministic JSON strings."""
    for column in df.columns:
        col_data = df[column]
        if isinstance(col_data, pd.DataFrame):
            col_data = col_data.iloc[:, 0]
        if (col_data.dtype == object or pd.api.types.is_string_dtype(col_data)) and col_data.map(
            lambda value: isinstance(value, (list, dict, set, np.ndarray))
        ).any():
            df[column] = col_data.map(_serialize_cell)
    return df


_sanitize_unhashable_cells = sanitize_unhashable_cells


def _sanitize_formula_val(val: Any) -> Any:
    if not isinstance(val, str) or not val:
        return val
    lstripped = val.lstrip()
    if not lstripped:
        return val
    if val[0] in ("\t", "\r") or lstripped[0] in ("\t", "\r"):
        return f"'{val}"
    if lstripped[0] in ("=", "+", "-", "@"):
        try:
            parsed = float(lstripped)
            return val if math.isfinite(parsed) else f"'{val}"
        except ValueError:
            return f"'{val}"
    return val


@overload
def sanitize_for_csv_export(df: None) -> None: ...


@overload
def sanitize_for_csv_export(df: pd.DataFrame) -> pd.DataFrame: ...


def sanitize_for_csv_export(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Prepend single quote to formula triggers on CSV/TSV export."""
    if df is None:
        return None
    df_out = df.copy()
    df_out.columns = [_sanitize_formula_val(str(col)) for col in df_out.columns]
    for col in df_out.columns:
        if df_out[col].dtype == object or pd.api.types.is_string_dtype(df_out[col]):
            df_out[col] = df_out[col].map(_sanitize_formula_val)
    return df_out
