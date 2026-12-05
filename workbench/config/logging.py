"""Structured local observability for Caliper (stdlib-only, zero external deps).

Configures the ``caliper`` logger hierarchy via:
- ``CALIPER_LOG_LEVEL``: ``DEBUG`` | ``INFO`` | ``WARNING`` (default) | ``ERROR``
- ``CALIPER_LOG_FORMAT``: ``json`` (default, single-line JSON) | ``text``
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_LOGGER_NAME = "caliper"
_configured = False

_ENTRY_POINT: contextvars.ContextVar[str] = contextvars.ContextVar("caliper_entry_point", default="unknown")
_RUN_ID: contextvars.ContextVar[str] = contextvars.ContextVar("caliper_run_id", default="-")

_SENSITIVE_KEY_TOKENS = {
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "signature",
    "digest",
    "auth",
    "authorization",
    "credential",
    "credentials",
    "cookie",
    "ssn",
    "email",
    "phone",
    "pii",
    "payload",
    "raw_text",
    "cells",
}
_SENSITIVE_SUBSTRINGS = ("secret", "token", "password", "passwd", "signature", "credential")
_RESERVED_LOG_KEYS = {"ts", "level", "logger", "event", "entry_point", "run_id", "fields"}


def bind_run_context(entry_point: str, run_id: str | None = None) -> str:
    """Bind the active entry point and run ID into contextvars and return the run ID."""
    ep = (entry_point or "unknown").strip() or "unknown"
    rid = (run_id or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
    _ENTRY_POINT.set(ep)
    _RUN_ID.set(rid)
    return rid


def get_run_context() -> tuple[str, str]:
    """Return the active ``(entry_point, run_id)`` pair from contextvars."""
    return _ENTRY_POINT.get(), _RUN_ID.get()


@contextmanager
def run_context(entry_point: str, run_id: str | None = None) -> Iterator[str]:
    """Temporarily bind ``(entry_point, run_id)`` and restore previous contextvars on exit."""
    ep = (entry_point or "unknown").strip() or "unknown"
    rid = (run_id or uuid.uuid4().hex[:12]).strip() or uuid.uuid4().hex[:12]
    ep_token = _ENTRY_POINT.set(ep)
    rid_token = _RUN_ID.set(rid)
    try:
        yield rid
    finally:
        _RUN_ID.reset(rid_token)
        _ENTRY_POINT.reset(ep_token)


def _is_sensitive_key(key: str, val: Any = None) -> bool:
    lower = key.lower()
    if any(sub in lower for sub in _SENSITIVE_SUBSTRINGS):
        return True
    tokens = [tok for tok in re.split(r"[_\-.]+", lower) if tok]
    if "hmac" in tokens and not isinstance(val, bool):
        return True
    return any(tok in _SENSITIVE_KEY_TOKENS for tok in tokens)


def _sanitize_scalar(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, str):
        return val[:200] if len(val) > 200 else val
    return None


def _sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Allowlist scalar values and bounded scalar lists; redact sensitive keys."""
    clean: dict[str, Any] = {}
    for raw_key, val in fields.items():
        key = str(raw_key)
        if key in _RESERVED_LOG_KEYS:
            continue
        if _is_sensitive_key(key, val):
            clean[key] = "[REDACTED]"
            continue
        if val is None or isinstance(val, (bool, int, float, str)):
            clean[key] = _sanitize_scalar(val)
        elif isinstance(val, (list, tuple)):
            sanitized_items = []
            for item in val[:50]:
                if item is None or isinstance(item, (bool, int, float, str)):
                    sanitized_items.append(_sanitize_scalar(item))
            clean[key] = sanitized_items
    return clean


class _JsonFormatter(logging.Formatter):
    """Emit single-line JSON log records including contextvars and allowlisted fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry_point, run_id = get_run_context()
        event = getattr(record, "caliper_event", None)
        fields = getattr(record, "caliper_fields", None)
        payload: dict[str, Any] = {
            "ts": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "level": record.levelname,
            "logger": record.name,
            "event": str(event or "log"),
            "entry_point": entry_point,
            "run_id": run_id,
        }
        if isinstance(fields, dict):
            payload["fields"] = _sanitize_fields(fields)
        if event is None:
            msg = record.getMessage()
            if msg:
                payload["message"] = msg[:500]
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class _TextFormatter(logging.Formatter):
    """Emit concise structured text log lines."""

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%H:%M:%S")
        entry_point, run_id = get_run_context()
        event = getattr(record, "caliper_event", None)
        fields = getattr(record, "caliper_fields", None)
        ctx = f"[{entry_point}:{run_id}]"
        if event:
            safe_fields = _sanitize_fields(fields) if isinstance(fields, dict) else {}
            suffix = (
                f" {json.dumps(safe_fields, separators=(',', ':'), ensure_ascii=False, allow_nan=False)}"
                if safe_fields
                else ""
            )
            return f"{ts} {record.levelname} {record.name} {ctx} {event}{suffix}"
        return f"{ts} {record.levelname} {record.name} {ctx}: {record.getMessage()}"


def _resolve_log_level() -> int:
    level_name = os.environ.get("CALIPER_LOG_LEVEL", "WARNING").upper()
    level = getattr(logging, level_name, logging.WARNING)
    return level if isinstance(level, int) else logging.WARNING


def _configure() -> None:
    global _configured
    if _configured:
        return
    level = _resolve_log_level()
    fmt_mode = os.environ.get("CALIPER_LOG_FORMAT", "json").strip().lower()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_TextFormatter() if fmt_mode == "text" else _JsonFormatter())

    root_logger = logging.getLogger(_LOGGER_NAME)
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    root_logger.addHandler(handler)
    root_logger.propagate = False
    _configured = True


def get_logger(module: str) -> logging.Logger:
    """Return the project logger namespaced per module, e.g. ``caliper.ML``."""
    _configure()
    return logging.getLogger(f"{_LOGGER_NAME}.{module}")


def _coerce_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    resolved = getattr(logging, str(level).upper(), logging.INFO)
    return resolved if isinstance(resolved, int) else logging.INFO


def log_event(logger: logging.Logger, level: int | str, event: str, **fields: Any) -> None:
    """Emit a structured event with sanitized scalar fields."""
    _configure()
    numeric_level = _coerce_level(level)
    safe_fields = _sanitize_fields(fields)
    logger.log(
        numeric_level,
        event,
        extra={"caliper_event": event, "caliper_fields": safe_fields},
    )


@contextmanager
def timed_operation(
    logger: logging.Logger,
    event: str,
    level: int = logging.INFO,
    **fields: Any,
) -> Iterator[dict[str, Any]]:
    """Measure an operation and emit ``<event>_completed`` or ``<event>_failed`` with ``duration_ms``."""
    op_fields: dict[str, Any] = dict(fields)
    start = time.perf_counter()
    try:
        yield op_fields
    except Exception as exc:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        op_fields.setdefault("error_type", type(exc).__name__)
        with contextlib.suppress(Exception):
            log_event(logger, logging.ERROR, f"{event}_failed", duration_ms=duration_ms, **op_fields)
        raise
    else:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        with contextlib.suppress(Exception):
            log_event(logger, level, f"{event}_completed", duration_ms=duration_ms, **op_fields)
