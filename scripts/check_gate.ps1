$ErrorActionPreference = "Stop"

$Python = if ($env:PYTHON) { $env:PYTHON } else { ".\.venv\Scripts\python.exe" }

& $Python -m ruff check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m ruff format --check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m mypy workbench pages app.py scripts src/caliper benchmarks
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python scripts/verify_pipeline.py --check-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m mkdocs build --strict --site-dir build/site
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m pytest -q --cov=workbench --cov=src/caliper --cov-fail-under=80
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python examples/hero_demo.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python -m caliper audit --help
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
