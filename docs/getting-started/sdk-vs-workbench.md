# SDK vs. Workbench

Caliper maintains a hard architectural and packaging boundary between its headless validation engine and its optional interactive UI ([ADR-007](../decisions/0007-sdk-and-thin-ui-boundary.md), [ADR-008](../decisions/0008-lean-headless-packaging-and-extras.md), [ADR-010](../decisions/0010-workbench-application-layer.md)).

| Dimension | Headless SDK & CLI (`src/caliper/`) | Optional Streamlit Workbench (`app.py`, `pages/`, `workbench/`) |
|---|---|---|
| **Packaged in wheel / sdist** | Yes (`caliper` package + JSON schemas + `py.typed`) | No (runs from source checkout or `CALIPER_APP_PATH`) |
| **Supported external API** | Yes (`caliper.*`, `caliper.io.*`, `caliper` CLI) | Internal application layer only |
| **Runtime UI dependencies** | Zero (`streamlit`, `plotly`, `reportlab`, `matplotlib` forbidden) | `streamlit`, `plotly`, `statsmodels`, `reportlab`, `matplotlib` |
| **Model integrity model** | Asymmetric **Ed25519** release bundles + pinned keyring (`caliper package` / `verify`) | Symmetric single-host **HMAC-SHA256** sidecars in `Models/` |
| **Target use case** | Reproducible CI/CD gates, automation, offline production verification | Interactive data exploration, cleaning, prototyping, and PDF reporting |

## Dependency direction

- `src/caliper/` never imports `workbench`, `pages`, `app`, or UI packages.
- Non-UI `workbench/` subpackages (`config`, `ml`, `security`, `data`) stay decoupled from Streamlit/Plotly so headless tests verify them in isolation.
- Internal workbench APIs are documented separately in [Internal Workbench API](../workbench/internal-api.md) and are excluded from the public SDK contract.

If you run `caliper-ui` from outside the repository root, point `CALIPER_APP_PATH` to a checkout's `app.py` (or pass `--help` to inspect the contract).
