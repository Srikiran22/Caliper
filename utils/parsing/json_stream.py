"""Compatibility shim re-exporting JSON stream decoders from ``caliper.io.json_stream``."""

from __future__ import annotations

from caliper.io.json_stream import (
    _detect_bom_encoding,
    _stream_json_array,
    _stream_json_from_buffer,
)

__all__ = [
    "_detect_bom_encoding",
    "_stream_json_array",
    "_stream_json_from_buffer",
]
