# Caliper Documentation

Start here to install Caliper, configure split policies, integrate `caliper` into CI, or inspect the architecture.

## Getting Started

- [5-Minute Quickstart](QUICKSTART.md): install the CLI, catch leakage on real data, and verify a signed release bundle.
- [Setup and Local Execution](SETUP.md): virtual environments, optional extras, Docker, and troubleshooting.
- [End-to-End CI Release Gate Example](../examples/ci_release_gate/README.md): one runnable group-aware pipeline from `caliper audit` to `caliper release check`.

## Validation & Release Gate Reference

- [Checks Catalog & Failure Modes](CHECKS.md): what each check inspects, minimum evidence rules, actionable failure fields, and false-positive triggers.
- [Policy Reference (`caliper.toml`)](POLICY.md): `[audit]`, `[features]`, `[evaluation]`, `[drift]`, and `[release]` settings.
- [CI/CD Integration Guide](CI.md): GitHub Actions workflow templates, exit codes (`0/1/2/3/4`), and local gate scripts.
- [Domain Glossary](GLOSSARY.md): canonical definitions for Caliper split, drift, and release-gate concepts.

## Security, Benchmarks & Internals

- [Security Model Summary](SECURITY_MODEL.md) and [Security Policy](../SECURITY.md): Ed25519 release bundles vs. local HMAC, TOCTOU defenses, and pickle provenance caveats.
- [Benchmarks & Fault-Detection Evidence](BENCHMARKS.md): multi-dataset fault recall, separated IID/grouped negative controls, drift effect-size sweep, and documented misses.
- [System Architecture](ARCHITECTURE.md): separation between the standalone `src/caliper/` SDK/CLI and the optional root Streamlit workbench.
- [Statistical and ML Methodology](METHODOLOGY.md): KS + BH-FDR, normalized Wasserstein, TVD, VIF, cross-fitted calibration, and worst-slice CIs.
- [Python SDK API Reference](reference/python-api.md): supported public headless Python API in `src/caliper/`.
- [CLI Reference](reference/cli.md): supported `caliper` and `caliper-ui` commands, flags, defaults, and exit codes.
- [Internal Workbench API (`utils/`)](workbench/internal-api.md): internal workbench services and SDK compatibility shims (not part of the public SDK; see [API index](API.md)).
- [Testing Strategy](TESTING.md): offline unit tests, `AppTest` smoke suites, and coverage gates.
- [Architecture Decision Records](decisions/README.md): `ADR-001` through `ADR-009`.
