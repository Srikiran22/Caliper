# Setup and local execution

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

- **`pyproject.toml` (canonical source):** Used directly by CI (`pip install -e ".[all,dev]"`) and wheel/sdist installs (`pip install .` for core headless CLI, or `pip install ".[security]"` for Ed25519 signing/verification). Metadata currently targets `3.0.0` (with unreleased repository updates tracked under `[Unreleased]` in `CHANGELOG.md`).
- **`requirements.txt` (Docker export):** Synchronized strictly with `pyproject.toml` core + `[all]` extras (`tests/test_deployment_config.py` enforces parity) and consumed by `Dockerfile` for cached dependency layers.
- **`requirements-lock.txt` (pinned workstation lockfile):** Generated directly from `pyproject.toml` using one canonical command (`make lock`: `uv pip compile --python-version 3.11 --extra all pyproject.toml -o requirements-lock.txt`) for reproducible workstation installs via `pip install -r requirements-lock.txt` (`make install-lock`). Not consumed by CI or Docker directly.

```bash
# Headless SDK and CLI only (with Ed25519 support)
pip install ".[security]"

# Full contributor environment (SDK + Streamlit UI + data/report/security extras + dev tools)
python -m pip install --upgrade pip
pip install -e ".[all,dev]"

# Or install the pinned workstation lockfile:
pip install -r requirements-lock.txt
```

> **Distribution boundary:** Installing `caliper` (including `pip install "caliper[ui]"`) installs only the headless `src/caliper/` SDK and CLI (plus Streamlit/Plotly/statsmodels runtime packages when `[ui]` is requested). The optional Streamlit workbench (`app.py`, `pages/`, `workbench/`) lives at the repository root and runs from a source checkout (or when `CALIPER_APP_PATH` points to `app.py`). Run `caliper-ui --help` to inspect the launcher contract.

## 3. Running Caliper

### Local launch

```bash
streamlit run app.py
```

On Windows, `scripts/start.bat` activates `.venv` (or `venv`) if present and runs `python -m streamlit run app.py`.

Open `http://127.0.0.1:8501` and click Load sample datasets on the home page to write synthetic datasets into `Datasets/`, or generate drifted demo CSVs via `python scripts/generate_demo_data.py`.

### Docker Compose launch

```bash
docker compose up --build
```

Docker Compose builds the two-stage `Dockerfile` (`python:3.11-slim`, non-root `appuser`), binds `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and checks `/_stcore/health` with `scripts/healthcheck.py`.

### Environment configuration

Copy [`.env.example`](../.env.example) if you want custom defaults for local logging or CLI signing keys:

- `CALIPER_LOG_LEVEL`: `DEBUG`, `INFO`, `WARNING` (default), or `ERROR`
- `CALIPER_LOG_FORMAT`: `json` (default) or `text`
- `CALIPER_SIGNING_KEY_PATH`: optional path override for `Models/.model_signing_key` in standalone inference scripts

```bash
CALIPER_LOG_LEVEL=INFO streamlit run app.py
```

## 4. Verification

```bash
# Static layout, dependency, and HMAC tamper checks
python scripts/verify_pipeline.py --check-only

# Full static checks and unit tests
python scripts/verify_pipeline.py

# Lint, typecheck, and pytest with 80% coverage gate (or run `make gate`)
ruff check .
mypy workbench pages app.py scripts src/caliper benchmarks
pytest --cov=workbench --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
```

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `'python' is not recognized` | Python is not on `PATH` | Install Python 3.11+ and add it to `PATH`, or invoke the `.venv` Python binary directly. |
| `ValueError` on model load (`Untrusted model file` / `Cryptographic signature verification failed`) | `.joblib` lacks `.joblib.sig`, was modified on disk, or was signed under a different `Models/.model_signing_key` | Retrain and save in Model Training to create a matching `.joblib` and `.joblib.sig` pair. |
| Standalone script fails signature check | Signing key is missing from the model directory or `Models/` | Pass `--key-path /path/to/.model_signing_key` or set `CALIPER_SIGNING_KEY_PATH`. |
| Port `8501` in use | Another Streamlit process is listening | Run `streamlit run app.py --server.port 8502`. |
