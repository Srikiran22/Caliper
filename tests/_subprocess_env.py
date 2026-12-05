"""Helpers for subprocess tests so fresh checkouts resolve `src/` and root imports."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def build_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict with `src/` and repo root prepended to PYTHONPATH."""
    env = os.environ.copy()
    parts = [str(SRC_DIR), str(REPO_ROOT)]
    existing = env.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env
