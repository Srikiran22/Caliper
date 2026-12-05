## Summary

<!-- Describe what changed and why. Link any related issue. -->

## Checks

Run locally before requesting review:

- [ ] `ruff check .`
- [ ] `mypy workbench pages app.py scripts src/caliper benchmarks`
- [ ] `pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80`
- [ ] `python scripts/verify_pipeline.py --check-only`

## Documentation and risk impact

- [ ] Updated affected documentation (`README.md`, `docs/`, `CHANGELOG.md`) or confirmed no doc changes are needed
- [ ] Added an ADR in `docs/decisions/` if this change introduces an architectural trade-off
- [ ] Confirmed no secrets, sample credentials, or generated data (`Datasets/`, `Models/`, `Reports/`) are staged
