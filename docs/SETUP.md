# Caliper — Setup & Local Execution Guide

## 1. Prerequisites

- **OS:** Windows 10/11, macOS 13+, or Linux
- **Python:** Python `>=3.11` (`3.11` and `3.12` tested in CI)
- **Docker (Optional):** Docker Engine and Docker Compose v2

## 2. Local Installation

### 2.1 Virtual Environment

```bash
git clone https://github.com/Srikiran22/caliper.git
cd caliper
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

*(In Windows PowerShell, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` if script execution is restricted.)*

### 2.2 Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For exact locked transitive versions:

```bash
pip install -r requirements-lock.txt
```

## 3. Running Caliper

### Local Launch

```bash
streamlit run app.py
```

On Windows, `scripts/start.bat` activates `.venv` (or `venv`) if present and launches `python -m streamlit run app.py`.

Open `http://127.0.0.1:8501` and click **Load sample datasets** on the home page to populate synthetic datasets into `Datasets/`, or generate drifted demo CSVs via `python scripts/generate_demo_data.py`.

### Docker Compose Launch

```bash
docker compose up --build
```

Docker Compose builds the two-stage `Dockerfile` (`python:3.11-slim`, non-root `appuser`), binds `127.0.0.1:8501:8501`, mounts `./Datasets`, `./Models`, and `./Reports`, and probes `/_stcore/health` with `scripts/healthcheck.py`.

### Diagnostic Logging

Set `CALIPER_LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, `ERROR`; default `WARNING`) to control stderr logs emitted by `utils/logsys.py`:

```bash
CALIPER_LOG_LEVEL=INFO streamlit run app.py
```

## 4. Verification

```bash
# Static layout, dependency, and HMAC tamper checks
python scripts/verify_pipeline.py --check-only

# Full static checks + test suite
python scripts/verify_pipeline.py

# Lint, typecheck, and pytest with coverage
ruff check .
mypy utils
pytest --cov=utils --cov-report=term-missing
```

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `'python' is not recognized` | Python missing from `PATH` | Install Python 3.11+ and add to `PATH`, or call `.venv` Python directly. |
| `ValueError` on model load (`Untrusted model file` / `Cryptographic signature verification failed`) | `.joblib` lacks `.joblib.sig`, was altered on disk, or was signed under another `Models/.model_signing_key` | Retrain and save in **Model Studio** to regenerate a matching `.joblib` + `.joblib.sig` pair. |
| Standalone script fails signature check | Signing key not adjacent to model or in `Models/` | Pass `--key-path /path/to/.model_signing_key` or set `CALIPER_SIGNING_KEY_PATH`. |
| Port `8501` in use | Another Streamlit process is bound | Run `streamlit run app.py --server.port 8502`. |
