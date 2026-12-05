# Setup and Local Execution

## 1. Prerequisites

Caliper runs CI verification on Python `3.11`, `3.12`, and `3.13` on Linux (`ubuntu-latest`). Local Windows 10/11 execution is exercised during development (POSIX/Windows path validation, reserved device-name checks, LF fixture normalization, and CLI runs); Windows and macOS support remain best-effort until dedicated non-Linux runners are added to GitHub Actions. Newer Python releases (such as `3.14+` or `3.15`) run locally when upstream wheels exist, while the CI-verified target matrix is Python `3.11`–`3.13`. Docker Engine and Docker Compose v2 are optional for containerized runs.

## 2. Local installation

### 2.1 Virtual environment

```bash
git clone https://github.com/Srikiran22/Caliper.git
cd Caliper
python -m venv .venv
```

Activate:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt
.\.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

In Windows PowerShell, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` if script execution is restricted.

### 2.2 Install dependencies & lockfile roles

`pyproject.toml` is the canonical source of dependency declarations across the project:

- **`pyproject.toml` (canonical source):** Used directly by CI (`pip install -e ".[all,dev]"`) and wheel/sdist installs (`pip install .` for core headless CLI, or `pip install ".[security]"` for Ed25519 signing/verification). Metadata currently targets `3.0.0`.
- **`requirements.txt` (Docker export):** Synchronized strictly with `pyproject.toml` core + `[all]` extras (`tests/test_deployment_config.py` enforces parity) and consumed by `Dockerfile` for cached dependency layers.
- **`requirements-lock.txt` (pinned workstation lockfile):** Generated directly from `pyproject.toml` using `make lock` (`uv pip compile --python-version 3.11 --extra all pyproject.toml -o requirements-lock.txt`) for reproducible workstation installs via `pip install -r requirements-lock.txt` (`make install-lock`). Not consumed by CI or Docker directly.

```bash
# Headless SDK and CLI only (with Ed25519 support)
pip install ".[security]"

# Full contributor environment (SDK + Workbench + extras + dev tools + MkDocs)
python -m pip install --upgrade pip
pip install -e ".[all,dev,docs]"

# Or install the pinned workstation lockfile:
pip install -r requirements-lock.txt
```

> **Distribution boundary:** Installing `caliper` (including `pip install "caliper[ui]"`) installs only the headless `src/caliper/` SDK and CLI (plus UI runtime packages when `[ui]` is requested). The optional Streamlit workbench (`app.py`, `pages/`, `workbench/`) runs from a source checkout or when `CALIPER_APP_PATH` points to `app.py`.

## 3. Running the Workbench & Docker Compose

### Local Workbench launch

```bash
streamlit run app.py
# Or on Windows: scripts\start.bat
```

Open `http://127.0.0.1:8501` and click **Load sample datasets** on the home page to seed `Datasets/`, or run `python scripts/generate_demo_data.py`.

### Docker Compose launch

```bash
docker compose up --build
```

Docker Compose builds the two-stage `Dockerfile` (`python:3.11-slim`, non-root `appuser`), binds `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and checks `/_stcore/health` with `scripts/healthcheck.py`.

### Environment variables

Copy `.env.example` if you want custom defaults:

- `CALIPER_LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING` (default), or `ERROR`
- `CALIPER_LOG_FORMAT`: `json` (default) or `text`
- `CALIPER_SIGNING_KEY_PATH`: optional path override for `Models/.model_signing_key` in standalone inference scripts
- `CALIPER_APP_PATH`: explicit `app.py` path used by `caliper-ui` outside repository checkouts

## 4. Local verification gates

```bash
ruff check .
mypy workbench pages app.py scripts src/caliper benchmarks
python scripts/verify_pipeline.py --check-only
pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
mkdocs build --strict
```

Or run `make gate` (`scripts/check_gate.sh` on POSIX, `scripts/check_gate.ps1` on Windows PowerShell). See [Troubleshooting](../how-to/troubleshooting.md) for common error fixes.
