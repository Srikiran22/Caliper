# Stage 1: Build dependencies
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /install

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml LICENSE README.md CHANGELOG.md CITATION.cff SECURITY.md MANIFEST.in ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "setuptools>=77.0.0" && \
    pip install --no-cache-dir --prefix=/install/deps -r requirements.txt && \
    pip install --no-cache-dir --prefix=/install/deps --no-deps --no-build-isolation .

# Stage 2: Production runtime
FROM python:3.11-slim AS runner

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app:/app/src:/app/deps/lib/python3.11/site-packages" \
    PATH="/app/deps/bin:$PATH"

WORKDIR /app

COPY --from=builder /install/deps /app/deps

RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/Datasets /app/Models /app/Reports /app/Reports/templates && \
    chown -R appuser:appuser /app

COPY --chown=appuser:appuser . /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python scripts/healthcheck.py || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
