"""Compatibility wrapper forwarding delimited parsers to ``caliper.io.delimited``."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from caliper.io import delimited as _core_delimited
from caliper.io.delimited import _detect_csv_delimiter, _read_delimited_text
from utils import limits


def _read_delimited_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    return _core_delimited._read_delimited_buffer(
        buffer, sep=sep, encoding=encoding, nrows=nrows, limits_mod=limits
    )


def _read_csv_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int | None = None,
    sep: str | None = None,
) -> pd.DataFrame:
    return _core_delimited._read_csv_from_buffer(
        buffer, nrows=nrows, sep=sep, limits_mod=limits
    )


def _read_tsv_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int | None = None
) -> pd.DataFrame:
    return _core_delimited._read_tsv_from_buffer(buffer, nrows=nrows, limits_mod=limits)


_read_csv_buffer = _read_csv_from_buffer

__all__ = [
    "_detect_csv_delimiter",
    "_read_csv_buffer",
    "_read_csv_from_buffer",
    "_read_delimited_buffer",
    "_read_delimited_text",
    "_read_tsv_from_buffer",
]
