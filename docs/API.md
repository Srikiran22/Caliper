# API Documentation Index

Caliper's API documentation has been split to keep supported SDK/CLI contracts strictly separate from internal workbench application modules:

- **[Python SDK API Reference](reference/python-api.md):** Supported public Python API in `src/caliper/` (`caliper.__all__` and `caliper.io`).
- **[CLI Reference](reference/cli.md):** Supported CLI commands (`caliper` subcommands and `caliper-ui`), flags, defaults, and exit codes.
- **[Internal Workbench API (`utils/`)](workbench/internal-api.md):** Internal modules backing the optional source-checkout Streamlit workbench (`app.py`, `pages/`, `utils/`), clearly classified into workbench services vs. SDK forwarding shims.
