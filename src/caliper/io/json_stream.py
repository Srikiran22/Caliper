"""Incremental row-bounded JSON stream decoders using a JSON-aware token scanner."""

from __future__ import annotations

import codecs
import io
import json
from typing import Any

_CHUNK_BYTES = 65_536
_MAX_JSON_ITEM_CHARS = 10 * 1024 * 1024


def _detect_bom_encoding(buffer: io.BytesIO | io.IOBase | Any) -> str:
    """Detect BOM encoding, checking 4-byte UTF-32 BOMs before 2-byte UTF-16 BOMs."""
    pos = buffer.tell() if hasattr(buffer, "tell") else 0
    raw_head = buffer.read(4)
    if hasattr(buffer, "seek"):
        buffer.seek(pos)
    if raw_head.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if raw_head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if raw_head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    return "utf-8"


class _JsonStreamCursor:
    """Stateful incremental UTF character stream that compacts consumed prefixes."""

    def __init__(self, buffer: io.BytesIO | io.IOBase | Any, encoding: str) -> None:
        self._buffer = buffer
        self._dec = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._eof = False
        self.buf = ""
        self.pos = 0
        self._decoder = json.JSONDecoder()

    def compact(self) -> None:
        if self.pos >= _CHUNK_BYTES:
            self.buf = self.buf[self.pos :]
            self.pos = 0

    def remaining(self) -> int:
        return len(self.buf) - self.pos

    def feed(self) -> bool:
        if self._eof:
            return False
        while True:
            chunk = self._buffer.read(_CHUNK_BYTES)
            if not chunk:
                tail = self._dec.decode(b"", True)
                self._eof = True
                if tail:
                    self.buf += tail
                    return True
                return False
            text = self._dec.decode(chunk, False)
            if text:
                self.buf += text
                return True

    def peek(self) -> str | None:
        while self.pos >= len(self.buf):
            if not self.feed():
                return None
        return self.buf[self.pos]

    def consume_char(self) -> str | None:
        ch = self.peek()
        if ch is not None:
            self.pos += 1
            self.compact()
        return ch

    def skip_ws(self) -> str | None:
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos] in " \t\r\n":
                self.pos += 1
            self.compact()
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.feed():
                return None

    def skip_ws_and_commas(self) -> str | None:
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos] in " \t\r\n,":
                self.pos += 1
            self.compact()
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.feed():
                return None

    def decode_value(self) -> Any:
        self.skip_ws()
        while True:
            try:
                obj, end_idx = self._decoder.raw_decode(self.buf, self.pos)
                self.pos = end_idx
                self.compact()
                return obj
            except json.JSONDecodeError as err:
                if self.remaining() > _MAX_JSON_ITEM_CHARS:
                    raise ValueError("Individual JSON row object exceeds maximum size limit (10MB).") from err
                if not self.feed():
                    raise err

    def skip_string(self) -> bool:
        if self.consume_char() != '"':
            return False
        escaped = False
        while True:
            while self.pos >= len(self.buf):
                if not self.feed():
                    return False
            ch = self.buf[self.pos]
            if escaped:
                self.pos += 1
                escaped = False
                self.compact()
                continue
            if ch == "\\":
                self.pos += 1
                escaped = True
                self.compact()
                continue
            if ch == '"':
                self.pos += 1
                self.compact()
                return True
            next_quote = self.buf.find('"', self.pos)
            next_slash = self.buf.find("\\", self.pos)
            if next_quote == -1 and next_slash == -1:
                self.pos = len(self.buf)
                self.compact()
                if not self.feed():
                    return False
            elif next_slash != -1 and (next_quote == -1 or next_slash < next_quote):
                self.pos = next_slash + 1
                escaped = True
                self.compact()
            else:
                self.pos = next_quote + 1
                self.compact()
                return True

    def skip_rest_of_array(self) -> bool:
        """Advance from inside an already-opened `[` past the matching `]` without storing values."""
        return self._skip_after_open(depth=1, opener="[")

    def skip_value(self) -> bool:
        ch = self.skip_ws()
        if ch is None:
            return False
        if ch == '"':
            return self.skip_string()
        if ch in ("{", "["):
            self.pos += 1
            self.compact()
            return self._skip_after_open(depth=1, opener=ch)
        try:
            self.decode_value()
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    def _skip_after_open(self, depth: int, opener: str) -> bool:
        del opener
        while depth > 0:
            ch = self.peek()
            if ch is None:
                return False
            if ch == '"':
                if not self.skip_string():
                    return False
                continue
            if ch in ("{", "["):
                depth += 1
                self.pos += 1
                self.compact()
            elif ch in ("}", "]"):
                depth -= 1
                self.pos += 1
                self.compact()
            else:
                # Scan chunk safely to the next quote or structural bracket/brace.
                buf_len = len(self.buf)
                idx = self.pos
                while idx < buf_len and self.buf[idx] not in '"{}[]':
                    idx += 1
                self.pos = idx
                self.compact()
                if self.pos >= len(self.buf) and not self.feed():
                    return False
        return True


def _stream_root_array(cursor: _JsonStreamCursor, nrows: int) -> list[Any] | None:
    cursor.consume_char()  # consume '['
    records: list[Any] = []
    while len(records) < nrows:
        ch = cursor.skip_ws_and_commas()
        if ch is None or ch == "]":
            break
        try:
            records.append(cursor.decode_value())
        except json.JSONDecodeError as err:
            tail = cursor.buf[cursor.pos :].strip()
            if tail and not tail.startswith("]"):
                raise ValueError(f"Malformed JSON dataset: {err}") from err
            return records if records else None
    return records


def _stream_root_object(cursor: _JsonStreamCursor, nrows: int) -> list[dict[str, Any]] | dict[str, list[Any]] | None:
    cursor.consume_char()  # consume '{'
    record_keys: list[str] = []
    record_rows: list[Any] | None = None
    columns_data: dict[str, list[Any]] = {}
    has_scalar_keys = False
    has_non_columnar_array = False

    while True:
        ch = cursor.skip_ws_and_commas()
        if ch is None or ch == "}":
            break
        if ch != '"':
            break
        try:
            col_name = cursor.decode_value()
        except (json.JSONDecodeError, ValueError):
            break
        if not isinstance(col_name, str):
            break
        if cursor.skip_ws() != ":":
            break
        cursor.consume_char()

        val_ch = cursor.skip_ws()
        if val_ch is None:
            break

        if val_ch != "[":
            has_scalar_keys = True
            if not cursor.skip_value():
                break
            continue

        # Entering `[` value under key `col_name`
        cursor.consume_char()
        first_elem_ch = cursor.skip_ws()
        if first_elem_ch is None:
            break

        if first_elem_ch == "]":
            # Empty list `[]`
            cursor.consume_char()
            if not has_scalar_keys and not record_keys and not has_non_columnar_array:
                columns_data[col_name] = []
            continue

        if first_elem_ch == "{":
            record_keys.append(col_name)
            if len(record_keys) > 1:
                keys = sorted(record_keys)
                raise ValueError(
                    f"Ambiguous JSON structure: multiple top-level record lists found ({', '.join(keys)}). "
                    "Extract the target list before ingestion."
                )
            rows: list[Any] = []
            truncated = False
            while len(rows) < nrows:
                elem_ch = cursor.skip_ws_and_commas()
                if elem_ch is None or elem_ch == "]":
                    break
                try:
                    rows.append(cursor.decode_value())
                except json.JSONDecodeError as err:
                    tail = cursor.buf[cursor.pos :].strip()
                    if tail and not tail.startswith("]"):
                        if rows:
                            truncated = True
                            break
                        raise ValueError(f"Malformed JSON dataset: {err}") from err
                    truncated = True
                    break
            record_rows = rows
            if truncated:
                break
            # Check remaining array elements to detect ambiguous second record-array keys.
            if not cursor.skip_rest_of_array():
                break
            continue

        # Scalar-leading array candidate (columnar JSON)
        if has_scalar_keys or record_keys or has_non_columnar_array:
            if not cursor.skip_rest_of_array():
                break
            continue

        col_vals: list[Any] = []
        valid_col = True
        while len(col_vals) < nrows:
            elem_ch = cursor.skip_ws_and_commas()
            if elem_ch is None or elem_ch == "]":
                break
            try:
                val = cursor.decode_value()
            except json.JSONDecodeError:
                valid_col = False
                break
            if isinstance(val, (dict, list)):
                valid_col = False
                break
            col_vals.append(val)

        if valid_col and col_vals:
            columns_data[col_name] = col_vals
            if not cursor.skip_rest_of_array():
                break
        else:
            has_non_columnar_array = True
            columns_data.clear()
            if not cursor.skip_rest_of_array():
                break

    if len(record_keys) > 1:
        keys = sorted(record_keys)
        raise ValueError(
            f"Ambiguous JSON structure: multiple top-level record lists found ({', '.join(keys)}). "
            "Extract the target list before ingestion."
        )
    if record_rows is not None:
        return record_rows
    if (
        columns_data
        and not has_scalar_keys
        and not has_non_columnar_array
        and len({len(v) for v in columns_data.values()}) == 1
        and all(len(v) > 0 for v in columns_data.values())
    ):
        return columns_data
    return None


def _stream_json_from_buffer(
    buffer: io.BytesIO | io.IOBase | Any,
    nrows: int,
) -> list[dict[str, Any]] | dict[str, list[Any]] | None:
    """Stream up to ``nrows`` JSON records/columns from a buffer without full-payload materialization."""
    buffer.seek(0)
    enc = _detect_bom_encoding(buffer)
    cursor = _JsonStreamCursor(buffer, enc)

    first_ch = cursor.skip_ws()
    if first_ch == "\ufeff":
        cursor.consume_char()
        first_ch = cursor.skip_ws()
    if not first_ch:
        return None
    if first_ch == "[":
        return _stream_root_array(cursor, nrows)
    if first_ch == "{":
        return _stream_root_object(cursor, nrows)
    return None


def _stream_json_array(text: str, nrows: int) -> list[dict[str, Any]] | dict[str, list[Any]] | None:
    """Stream up to ``nrows`` JSON records/columns from an already-decoded JSON string."""
    if not text or not text.lstrip():
        return None
    try:
        return _stream_json_from_buffer(io.BytesIO(text.encode("utf-8")), nrows)
    except ValueError as err:
        if str(err).startswith("Ambiguous JSON structure"):
            raise
        return None
