PYTHON ?= python

.PHONY: help install install-lock lint typecheck test verify demo benchmark run lock gate

help:
	@echo "Targets: install, install-lock, lint, typecheck, test, verify, demo, benchmark, run, lock"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e ".[dev]"

install-lock:
	$(PYTHON) -m pip install -r requirements-lock.txt

lint:
	ruff check .

typecheck:
	mypy utils pages app.py scripts src/caliper

test:
	pytest --cov=utils --cov=src/caliper --cov-report=term-missing --cov-fail-under=80

gate:
	ruff check .
	mypy utils pages app.py scripts src/caliper
	$(PYTHON) scripts/verify_pipeline.py --check-only
	pytest -q --cov=utils --cov=src/caliper --cov-fail-under=80
	$(PYTHON) examples/hero_demo.py
	caliper audit --help

verify:
	$(PYTHON) scripts/verify_pipeline.py --check-only

demo:
	$(PYTHON) scripts/generate_demo_data.py --verify-drift

benchmark:
	$(PYTHON) scripts/benchmark.py --suite all

run:
	$(PYTHON) -m streamlit run app.py

lock:
	uv pip compile --upgrade --python-version 3.11 requirements.txt -o requirements-lock.txt
