#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

ruff check .
mypy workbench pages app.py scripts src/caliper
"$PYTHON" scripts/verify_pipeline.py --check-only
pytest -q --cov=workbench --cov=src/caliper --cov-fail-under=80
"$PYTHON" examples/hero_demo.py
"$PYTHON" -m caliper audit --help
