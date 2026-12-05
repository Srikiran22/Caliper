# Setup and local execution

## 1. Prerequisites

Caliper targets Windows 10/11, macOS 13+, or Linux on Python 3.11 or newer (CI tests run on 3.11, 3.12, and 3.13). Docker Engine and Docker Compose v2 are optional for containerized runs.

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

### 2.2 Install dependencies

`pyproject.toml` is the canonical source of dependency declarations.

- **Headless SDK and CLI only:** `pip install .` (or `pip install ".[security]"` to enable Ed25519 `keygen`, `package`, `verify`, and `release check`).
- **Full contributor environment (SDK + Streamlit UI + data/report/security extras + dev tools):**

```bash
python -m pip install --upgrade pip
pip install -e ".[all,dev]"
```

If deploying via exported `requirements.txt` (generated from `pyproject.toml`) or pinned lock versions:

```bash
pip install -r requirements-lock.txt
```

> **Distribution boundary:** Installing `caliper` (including `caliper[ui]`) installs the `src/caliper` SDK and CLI package. The optional Streamlit workbench (`app.py`, `pages/`, `utils/`) lives at the repository root and runs from a source checkout (or when `CALIPER_APP_PATH` points to `app.py`).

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
mypy utils pages app.py scripts src/caliper benchmarks
pytest --cov=utils --cov=src/caliper --cov-report=term-missing --cov-fail-under=80
```

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `'python' is not recognized` | Python is not on `PATH` | Install Python 3.11+ and add it to `PATH`, or invoke the `.venv` Python binary directly. |
| `ValueError` on model load (`Untrusted model file` / `Cryptographic signature verification failed`) | `.joblib` lacks `.joblib.sig`, was modified on disk, or was signed under a different `Models/.model_signing_key` | Retrain and save in Model Training to create a matching `.joblib` and `.joblib.sig` pair. |
| Standalone script fails signature check | Signing key is missing from the model directory or `Models/` | Pass `--key-path /path/to/.model_signing_key` or set `CALIPER_SIGNING_KEY_PATH`. |
| Port `8501` in use | Another Streamlit process is listening | Run `streamlit run app.py --server.port 8502`. |
