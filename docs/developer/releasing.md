# Release Guide

## 1. Pre-release sync

1. Update version in `pyproject.toml` (`[project].version`), `CITATION.cff` (`version`, `date-released`), and `CHANGELOG.md` (`## [<version>]`).
2. Sync lockfiles (`make lock` updates `requirements-lock.txt`; keep `requirements.txt` aligned with `pyproject.toml`).
3. Regenerate benchmark evidence from a clean tree if benchmarked behavior changed:
   ```bash
   python benchmarks/run.py --tier full --update-docs
   ```
4. **PyPI naming check:** `caliper` is already claimed on `pypi.org` by `vsoch/caliper`; unclaimed candidates include `caliper-ml`, `caliper-gate`, `caliper-tabular`, and `ml-caliper`. Match `[project].name` to your Trusted Publisher before tagging a production release.

## 2. Verification gates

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

## 3. Build & clean-venv smoke test

`MANIFEST.in` restricts sdist/wheel contents to `src/caliper/**` and root metadata (excluding `workbench/`, `pages/`, `benchmarks/`, `Datasets/`, `Models/`, `Reports/`, `.env*`):

```bash
python -m build --wheel --sdist
twine check --strict dist/*
python -m zipfile -l dist/caliper-*.whl

python -m venv /tmp/caliper-release-test
WHL=$(ls dist/caliper-*.whl)
/tmp/caliper-release-test/bin/pip install "${WHL}[security]"
/tmp/caliper-release-test/bin/caliper --version
/tmp/caliper-release-test/bin/python -I -c "import importlib.util, caliper; assert importlib.util.find_spec('workbench') is None; print(caliper.__version__)"
/tmp/caliper-release-test/bin/caliper audit --help
```

## 4. Publish & docs deployment

`.github/workflows/release.yml` publishes via OIDC Trusted Publishing (`testpypi` and `pypi` GitHub environments with `actions/attest-build-provenance`); `.github/workflows/docs.yml` publishes versioned docs via `mike` to `gh-pages`.

1. Configure Trusted Publishers on `test.pypi.org` and `pypi.org` for `Srikiran22/Caliper` (`release.yml`), create matching GitHub environments, and enable Pages from `gh-pages`.
2. Smoke-publish to TestPyPI via `workflow_dispatch` (`publish_target=testpypi`) or pre-release tag (`v3.0.0-rc1`).
3. After CI passes on `main`, sign and push the release tag:
   ```bash
   git tag -s "v<version>" -m "Release Caliper <version>"
   git push origin "v<version>"
   ```
