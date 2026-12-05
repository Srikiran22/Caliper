# Release Guide

Checklist for tagging and releasing a new version of Caliper safely.

## 1. Pre-release synchronization

1. Bump version metadata consistently across:
   - `pyproject.toml` (`[project].version`)
   - `CITATION.cff` (`version` and `date-released`)
   - `CHANGELOG.md` (promote `[Unreleased]` items under a dated `## [<version>]` section)
2. Keep `requirements.txt` and `requirements-lock.txt` synchronized with `pyproject.toml`:
   ```bash
   make lock
   ```
3. Regenerate benchmark evidence from a clean working tree (`git_dirty = False`) if benchmarked algorithms changed:
   ```bash
   python benchmarks/run.py --tier full --update-docs
   ```

## 2. Full verification gates

Run every release gate on the release candidate commit:

```bash
ruff check .
mypy workbench pages app.py scripts src/caliper benchmarks
python scripts/verify_pipeline.py --check-only
pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
mkdocs build --strict
```

## 3. Wheel & non-editable smoke verification

Build the distribution wheel cleanly and confirm **only** `caliper/` (plus `.dist-info`, `py.typed`, and `schemas/*.json`) is included—never `workbench/`, `pages/`, or `app.py`:

```bash
uv build --wheel --sdist
python -m zipfile -l dist/caliper-*.whl
```

Install the built wheel into a clean temporary virtual environment and verify CLI entry points and examples run without editable checkout paths:

```bash
python -m venv /tmp/caliper-release-test
/tmp/caliper-release-test/bin/pip install dist/caliper-*.whl
/tmp/caliper-release-test/bin/caliper --version
/tmp/caliper-release-test/bin/caliper audit --help
```

## 4. Tagging

Once all GitHub Actions jobs (`lint-and-types`, `docs`, `tests`, `docker-build`) pass on `main`:

```bash
git tag -s "v<version>" -m "Release Caliper <version>"
git push origin "v<version>"
```
