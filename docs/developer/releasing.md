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
4. **Public PyPI distribution name notice:** Check distribution name availability before first public upload to `pypi.org`. The bare name `caliper` is already claimed on production `pypi.org` by an unrelated benchmarking project (`vsoch/caliper`), whereas `caliper-ml`, `caliper-gate`, `caliper-tabular`, and `ml-caliper` are unclaimed on both `pypi.org` and `test.pypi.org`. Keep `[project].name` synchronized with the target PyPI Trusted Publisher registration before pushing a production release tag.

## 2. Full verification gates

Run every release gate on the release candidate commit:

```bash
ruff check .
ruff format --check .
mypy workbench pages app.py scripts src/caliper benchmarks
python scripts/verify_pipeline.py --check-only
pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
mkdocs build --strict
python examples/hero_demo.py
python examples/temporal_evaluation_walkthrough.py
python examples/drift_and_bundle_workflow.py
python examples/independent_eval/run_independent_eval.py
```

## 3. Wheel, sdist & clean non-editable smoke verification

`MANIFEST.in` scopes the sdist strictly to `src/caliper/**` and top-level metadata files (excluding `Datasets/`, `Models/`, `Reports/`, `benchmarks/`, `workbench/`, `pages/`, and `.env*`). Build both artifacts cleanly and confirm **only** `caliper/` and `.dist-info/` are inside the wheel:

```bash
uv build --wheel --sdist
twine check --strict dist/*
python -m zipfile -l dist/caliper-*.whl
```

Install both wheel and sdist into clean non-editable virtual environments and verify CLI entry points, `caliper.__version__`, zero workbench/UI leakage, and examples:

```bash
python -m venv /tmp/caliper-release-test
/tmp/caliper-release-test/bin/pip install "dist/caliper-*.whl[security]"
/tmp/caliper-release-test/bin/caliper --version
/tmp/caliper-release-test/bin/python -I -c "import importlib.util, caliper; assert importlib.util.find_spec('workbench') is None; print(caliper.__version__)"
/tmp/caliper-release-test/bin/caliper audit --help
```

## 4. Trusted Publishing (TestPyPI & PyPI) and Versioned Docs

`.github/workflows/release.yml` uses **OIDC Trusted Publishing** (`pypa/gh-action-pypi-publish` + `actions/attest-build-provenance`, zero long-lived API tokens) with separate `testpypi` and `pypi` GitHub environments:

1. **One-time repository configuration (required once by maintainer):**
   - On `test.pypi.org` and `pypi.org`, add a GitHub Trusted Publisher for owner `Srikiran22`, repository `Caliper`, workflow `release.yml`, and environment `testpypi` / `pypi`.
   - Create `testpypi` and `pypi` environments in GitHub Repository Settings (optionally require reviewer approval on `pypi`).
   - Enable GitHub Pages from branch `gh-pages` (`/`) in Settings -> Pages so `.github/workflows/docs.yml` (`mike`) publishes versioned documentation to `https://srikiran22.github.io/Caliper/`.
2. **TestPyPI trial publish:** Trigger `.github/workflows/release.yml` via `workflow_dispatch` with `publish_target=testpypi` (or push an explicit pre-release tag such as `v3.0.0-rc1`) to run build, attestation, TestPyPI upload, and clean `pip install --index-url https://test.pypi.org/simple/` verification.
3. **Production release tag (only after explicit authorization):** Once all CI checks (`lint-and-types`, `docs`, `tests`, `cross-platform`, `docker-build`) pass on `main`:

```bash
git tag -s "v<version>" -m "Release Caliper <version>"
git push origin "v<version>"
```
