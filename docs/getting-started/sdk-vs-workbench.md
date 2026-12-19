# SDK vs. Workbench

Caliper separates the headless validation engine from its optional browser UI ([ADR-007](../decisions/0007-sdk-and-thin-ui-boundary.md), [ADR-008](../decisions/0008-lean-headless-packaging-and-extras.md), [ADR-010](../decisions/0010-workbench-application-layer.md)).

| Dimension | Headless SDK & CLI (`src/caliper/`) | Optional Streamlit Workbench (`app.py`, `pages/`, `workbench/`) |
|---|---|---|
| **Packaged in wheel / sdist** | Yes (`caliper`, schemas, `py.typed`) | No (runs from checkout or `CALIPER_APP_PATH`) |
| **Public API guarantee** | Supported (`caliper.*`, `caliper` CLI) | Internal application layer only |
| **UI dependencies** | None | `streamlit`, `plotly`, `statsmodels`, `reportlab`, `matplotlib` |
| **Signing model** | Offline **Ed25519** bundles + pinned keyring | Single-host **HMAC-SHA256** sidecars in `Models/` |
| **Primary use** | CI/CD release gates, automation, production verification | Interactive EDA, cleaning, training, and PDF reports |

Dependencies flow **Workbench -> SDK only**: `src/caliper/` never imports `workbench`, `pages`, `app`, or UI packages.

## When to Use Which

- **Use the headless SDK / CLI** in automated pipelines, notebooks, scheduled drift monitors, and production model loaders.
- **Use the Streamlit Workbench** when exploring a new dataset interactively, prototyping preprocessing/features, or exporting executive PDF audit reports.

Next steps: [Installation](installation.md) · [Quickstart](quickstart.md) · [Internal Workbench API](../workbench/internal-api.md).
