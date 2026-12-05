"""Pytest configuration ensuring subprocesses inherit `src/` and repo root on PYTHONPATH."""

from __future__ import annotations

import os

from tests._subprocess_env import build_subprocess_env

os.environ["PYTHONPATH"] = build_subprocess_env()["PYTHONPATH"]
