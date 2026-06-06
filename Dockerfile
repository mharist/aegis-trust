# ==========================================
# 1. BASE RUNTIME ENVIRONMENT
# ==========================================
# Use a lightweight, official Debian-slim Python 3.12 runtime
FROM python:3.12-slim

# PYTHONUNBUFFERED=1: Forces stdout/stderr to stream directly to logs
# PYTHONDONTWRITEBYTECODE=1: Prevents Python from writing .pyc files
# OMP_NUM_THREADS=1: Controls OpenMP parallelization for containerised CPU environments
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    PORT=8000

# Set the working execution directory inside the container
WORKDIR /app

# ==========================================
# 2. SYSTEM DEPENDENCIES & COMPILERS
# ==========================================
# FAISS and XGBoost depend on shared scientific computing libraries (libomp / libopenblas)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libomp-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# 3. DEPENDENCY INSTALLATION (CACHED LAYER)
# ==========================================
# Copy requirements first to leverage Docker's layer caching mechanism
COPY requirements.txt /app/requirements.txt

# Upgrade pip and install packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==========================================
# 4. APPLICATION ASSEMBLY
# ==========================================
# Copy application code and pre-trained ML model assets
COPY ./src /app/src
COPY ./assets /app/assets
COPY app.py /app/app.py

# ==========================================
# 5. LIVENESS CHECK
# ==========================================
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

# Expose the designated network communication port
EXPOSE ${PORT}

# ==========================================
# 6. CONTAINER EXECUTION ENTRYPOINT
# ==========================================
# Run Uvicorn pointing to the modular main app instance
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT}"]