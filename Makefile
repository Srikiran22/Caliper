PYTHON ?= python

.PHONY: help install install-lock lint typecheck test verify docs demo benchmark run lock gate

help:
	@echo "Targets: install, install-lock, lint, typecheck, test, verify, docs, demo, benchmark, run, lock, gate"

install:
	$(PYTHON) -m pip install -e ".[all,dev]"

install-lock:
	$(PYTHON) -m pip install -r requirements-lock.txt

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy workbench pages app.py scripts src/caliper benchmarks

test:
	pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80

gate:
	ruff check .
	ruff format --check .
	mypy workbench pages app.py scripts src/caliper benchmarks
	$(PYTHON) scripts/verify_pipeline.py --check-only
	$(PYTHON) -m mkdocs build --strict --site-dir build/site
	pytest -q --cov=workbench --cov=src/caliper --cov-fail-under=80
	$(PYTHON) examples/hero_demo.py
	caliper audit --help

docs:
	$(PYTHON) -m mkdocs build --strict --site-dir build/site

verify:
	$(PYTHON) scripts/verify_pipeline.py --check-only

demo:
	$(PYTHON) scripts/generate_demo_data.py --verify-drift

benchmark:
	$(PYTHON) scripts/benchmark.py --suite all

run:
	$(PYTHON) -m streamlit run app.py

lock:
	uv pip compile --python-version 3.11 --extra all pyproject.toml -o requirements-lock.txt
