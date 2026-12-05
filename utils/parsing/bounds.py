"""Compatibility wrapper forwarding bounded delimited parsing to ``caliper.io.bounds``."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from caliper.io import bounds as _core_bounds
from utils import limits


def _inspect_delimited_header_width(
    buffer: io.BytesIO | io.IOBase | Any, encoding: str, sep: str = ","
) -> int:
    return _core_bounds._inspect_delimited_header_width(buffer, encoding, sep=sep, limits_mod=limits)


def _check_string_cardinality_amplification(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str = "utf-8",
    max_rows: int | None = None,
) -> None:
    return _core_bounds._check_string_cardinality_amplification(
        buffer, sep=sep, encoding=encoding, max_rows=max_rows, limits_mod=limits
    )


def _read_chunked_delimited_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    sep: str = ",",
    encoding: str = "utf-8",
    nrows: int | None = None,
) -> pd.DataFrame:
    return _core_bounds._read_chunked_delimited_buffer(
        buffer, sep=sep, encoding=encoding, nrows=nrows, limits_mod=limits
    )
