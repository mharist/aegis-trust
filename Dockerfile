# ==========================================
# 1. BUILDER STAGE
# ==========================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    libomp-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /build/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==========================================
# 2. RUNTIME STAGE (NON-ROOT)
# ==========================================
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    PORT=8000 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libomp-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system aegis \
    && useradd --system --gid aegis --create-home aegis

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=aegis:aegis ./src /app/src
COPY --chown=aegis:aegis ./scripts /app/scripts
COPY --chown=aegis:aegis ./assets /app/assets

USER aegis

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

EXPOSE ${PORT}

CMD ["sh", "-c", "python scripts/download_assets.py && uvicorn src.main:app --host 0.0.0.0 --port ${PORT}"]
