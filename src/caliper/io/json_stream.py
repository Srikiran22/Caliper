"""Incremental row-bounded JSON stream decoders."""

from __future__ import annotations

import codecs
import io
import json
import re
from typing import Any

_KEY_ARRAY_RE = re.compile(r'"((?:\\.|[^"\\])*)"\s*:\s*\[')
_SCALAR_KEY_RE = re.compile(
    r'"(?:\\.|[^"\\])*"\s*:\s*(?:true|false|null|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|"(?:\\.|[^"\\])*")\s*(?:,|})'
)


def _detect_bom_encoding(buffer: io.BytesIO | io.IOBase | Any) -> str:
    pos = buffer.tell() if hasattr(buffer, "tell") else 0
    raw_head = buffer.read(4)
    if hasattr(buffer, "seek"):
        buffer.seek(pos)
    if raw_head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if raw_head.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le"
    if raw_head.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be"
    if raw_head.startswith(codecs.BOM_UTF32_LE):
        return "utf-32-le"
    if raw_head.startswith(codecs.BOM_UTF32_BE):
        return "utf-32-be"
    return "utf-8"


def _stream_json_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any, nrows: int
) -> list[dict[str, Any]] | dict[str, list[Any]] | None:
    """Stream up to ``nrows`` JSON records/columns from a buffer without full-payload materialization."""
    buffer.seek(0)
    enc = _detect_bom_encoding(buffer)
    inc_dec = codecs.getincrementaldecoder(enc)(errors="replace")

    def _chunk_gen():
        while chunk := buffer.read(65536):
            text = inc_dec.decode(chunk, False)
            if text:
                yield text
        tail = inc_dec.decode(b"", True)
        if tail:
            yield tail

    it = _chunk_gen()
    buf = ""

    def _need_more() -> bool:
        nonlocal buf
        try:
            buf += next(it)
            return True
        except StopIteration:
            return False

    while not buf.strip() and _need_more():
        pass
    buf = buf.lstrip()
    if not buf:
        return None

    decoder = json.JSONDecoder()

    if buf[0] == "[":
        buf = buf[1:]
        records: list[Any] = []
        while len(records) < nrows:
            while True:
                buf = buf.lstrip(" \t\r\n,")
                if buf or not _need_more():
                    break
            if not buf or buf[0] == "]":
                break
            while True:
                try:
                    obj, end_idx = decoder.raw_decode(buf)
                    records.append(obj)
                    buf = buf[end_idx:]
                    break
                except json.JSONDecodeError as err:
                    if not _need_more():
                        if buf.strip() and not buf.strip().startswith("]"):
                            raise ValueError(f"Malformed JSON dataset: {err}") from err
                        return records if records else None
                    if len(buf) > 10 * 1024 * 1024:
                        raise ValueError("Individual JSON row object exceeds maximum size limit (10MB).") from err
        return records

    if buf[0] == "{":
        while "[" not in buf and _need_more():
            if len(buf) > 5 * 1024 * 1024:
                break

        if "[" in buf:
            record_array_matches = []
            columnar_matches = []
            for m in _KEY_ARRAY_RE.finditer(buf):
                col_name = m.group(1)
                start_bracket = buf.find("[", m.start())
                idx_after = start_bracket + 1
                while idx_after < len(buf) and buf[idx_after] in " \t\r\n":
                    idx_after += 1
                if idx_after >= len(buf) and _need_more():
                    while idx_after < len(buf) and buf[idx_after] in " \t\r\n":
                        idx_after += 1
                if idx_after < len(buf) and buf[idx_after] == "{":
                    record_array_matches.append((col_name, start_bracket + 1))
                else:
                    columnar_matches.append((col_name, start_bracket + 1))

            if len(record_array_matches) > 1:
                keys = sorted(k for k, _ in record_array_matches)
                raise ValueError(
                    f"Ambiguous JSON structure: multiple top-level record lists found ({', '.join(keys)}). "
                    "Extract the target list before ingestion."
                )

            if len(record_array_matches) == 1:
                idx = record_array_matches[0][1]
                records = []
                while len(records) < nrows:
                    while idx < len(buf) and buf[idx] in " \t\r\n,":
                        idx += 1
                    if idx >= len(buf) and _need_more():
                        while idx < len(buf) and buf[idx] in " \t\r\n,":
                            idx += 1
                    if idx >= len(buf) or buf[idx] == "]":
                        break
                    while True:
                        try:
                            obj, next_idx = decoder.raw_decode(buf, idx)
                            records.append(obj)
                            idx = next_idx
                            break
                        except json.JSONDecodeError as err:
                            if not _need_more():
                                if buf.strip() and not buf.strip().startswith("]"):
                                    raise ValueError(f"Malformed JSON dataset: {err}") from err
                                return records if records else None
                return records

            has_scalar_keys = bool(_SCALAR_KEY_RE.search(buf))
            if columnar_matches and not record_array_matches and not has_scalar_keys:
                columns_data: dict[str, list[Any]] = {}
                for col_name, start_idx in columnar_matches:
                    idx = start_idx
                    col_vals: list[Any] | None = []
                    while col_vals is not None and len(col_vals) < nrows:
                        while idx < len(buf) and buf[idx] in " \t\r\n,":
                            idx += 1
                        if idx >= len(buf) and _need_more():
                            while idx < len(buf) and buf[idx] in " \t\r\n,":
                                idx += 1
                        if idx >= len(buf) or buf[idx] == "]":
                            break
                        try:
                            val, next_idx = decoder.raw_decode(buf, idx)
                            if isinstance(val, (dict, list)):
                                col_vals = None
                                break
                            col_vals.append(val)
                            idx = next_idx
                        except json.JSONDecodeError:
                            if not _need_more():
                                break
                            try:
                                val, next_idx = decoder.raw_decode(buf, idx)
                                if isinstance(val, (dict, list)):
                                    col_vals = None
                                    break
                                if col_vals is not None:
                                    col_vals.append(val)
                                idx = next_idx
                            except json.JSONDecodeError:
                                col_vals = None
                                break
                    if col_vals:
                        columns_data[col_name] = col_vals
                if columns_data and len({len(v) for v in columns_data.values()}) == 1:
                    return columns_data

    return None


def _stream_json_array(
    text: str, nrows: int
) -> list[dict[str, Any]] | dict[str, list[Any]] | None:
    """Stream up to ``nrows`` JSON records/columns from an already-decoded JSON string."""
    if not text or not text.lstrip():
        return None
    try:
        return _stream_json_from_buffer(io.BytesIO(text.encode("utf-8")), nrows)
    except ValueError as err:
        if str(err).startswith("Ambiguous JSON structure"):
            raise
        return None
