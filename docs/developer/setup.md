# Setup and Local Execution

## 1. Prerequisites

CI verifies Python `3.11`, `3.12`, and `3.13` on `ubuntu-latest` and Python `3.12` on `ubuntu-latest`/`windows-latest` (`.github/workflows/ci.yml`). Docker Engine / Compose v2 are optional.

## 2. Environment setup

```bash
git clone https://github.com/Srikiran22/Caliper.git
cd Caliper
python -m venv .venv
```

Activate: `source .venv/bin/activate` (POSIX), `.\.venv\Scripts\Activate.ps1` (PowerShell), or `.\.venv\Scripts\activate.bat` (CMD).

`pyproject.toml` is canonical; `requirements.txt` mirrors `[all]` for Docker (`tests/test_deployment_config.py` checks parity), and `requirements-lock.txt` is generated via `make lock` (`uv pip compile --python-version 3.11 --extra all pyproject.toml -o requirements-lock.txt`) for pinned local installs:

```bash
pip install ".[security]"          # Headless SDK/CLI + Ed25519 only
pip install -e ".[all,dev,docs]"   # Full contributor + UI + MkDocs setup
# Or exact pinned lockfile: pip install -r requirements-lock.txt
```

> `pip install .` packages only `src/caliper/`. Launch the Streamlit workbench (`app.py`, `pages/`, `workbench/`) from a source checkout or set `CALIPER_APP_PATH`.

## 3. Running Workbench or Docker

```bash
streamlit run app.py        # Windows shortcut: scripts\start.bat
docker compose up --build   # Runs non-root appuser on 127.0.0.1:8501
```

Open `http://127.0.0.1:8501` and click **Load sample datasets** (or run `python scripts/generate_demo_data.py`). Optional env vars:
- Configured in `.env.example`: `CALIPER_LOG_LEVEL` (`WARNING`), `CALIPER_LOG_FORMAT` (`json` | `text`), `CALIPER_SIGNING_KEY_PATH` (exported standalone inference scripts only).
- Runtime overrides: `CALIPER_APP_PATH` (for `caliper-ui` outside a checkout), `CALIPER_SIGNING_PRIVATE_KEY_PATH` / `CALIPER_SIGNING_PRIVATE_KEY` (for external Ed25519 signing in `caliper package`).

## 4. Verification gates

Run `make gate` (`scripts/check_gate.sh` on POSIX, `scripts/check_gate.ps1` on PowerShell), or individual targets (`make lint`, `make typecheck`, `make verify`, `make docs`, `make test`). See [Troubleshooting](../how-to/troubleshooting.md).
