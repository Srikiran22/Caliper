"""Internal package-attribute lookup helpers preserving monkeypatch compatibility."""

from __future__ import annotations

import sys
from typing import Any

from utils import limits


def _paths_attr(name: str, fallback: Any) -> Any:
    """Resolve an attribute on ``utils.paths`` when patched, falling back to ``fallback``."""
    pkg = sys.modules.get("utils.paths")
    return getattr(pkg, name, fallback) if pkg is not None else fallback


def _limit_attr(name: str, original: Any) -> Any:
    """Resolve a limit constant patched on either ``utils.paths`` or ``utils.limits``."""
    pkg = sys.modules.get("utils.paths")
    if pkg is not None and hasattr(pkg, name):
        val = getattr(pkg, name)
        if val is not original:
            return val
    return getattr(limits, name, original)
